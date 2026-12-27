"""Cross-segment reuse, including exact on/off control pairs."""

import json
import math
import re
import pytest
from compiler_profiles import segment_config
from rvv_support import require_backend
import intentdsl as I
from examples.attention.online import (
    grouped_attention, natural_attention_fold, online_attention, online_grouped_causal,
)
from examples.attention.statistics import _weights, attention_entropy, attention_power, attention_statistics
from test_segmented_programs import specialize, PROGRAMS


def configuration(target, width, bounded, joined):
    node = "block" if target == "bangc" else "cpu"
    family = f"levels/execution/{node}::"
    return {
        "nodes": {
            node: {
                "decisions": {
                    family + "ordered-owners": {
                        "candidate": "owners-32" if node == "block" else "grain-256"
                    }
                },
                "optimizations": {
                    family + "bound-projected-segments": bounded,
                    family + "join-projected-moments": joined,
                },
            }
        },
        "exits": {target: {"options": {"segment_width": width}}},
    }


def guarded_updates(program):
    # The accumulator and result, rather than any unrelated scalar select,
    # are the two operands of the post-product guard.
    return len(re.findall(
        rb'(%\w+) = "block.tile_dot"\(%\w+, %\w+, (%\w+)\).*\n'
        rb'\s+%\w+ = "block.tile_broadcast".*\n\s+%\w+ = arith.select %\w+, \1, \2 ',
        program,
    ))


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("b,hk,cache,full,band", [
    (2, 8, 50, True, 64), (2, 8, 40, False, 32), (4, 8, 50, False, 64),
    (4, 32, 50, False, 16), (1, 32, 80, False, 32), (2, 8, 0, False, 0),
    (2, 8, 9, False, 0),
])
def test_projected_prefix_cache_working_set(target, b, hk, cache, full, band):
    from examples import online_grouped_causal

    q, kv = (b, 32, 4096, 128), (b, hk, 4096, 128)
    program = online_grouped_causal if hk < 32 else online_attention
    cc, ir = specialize(target, program, [q, kv, kv, q, None])

    def lower(**policies):
        cfg = segment_config(target, "128x128", **policies)
        cfg["exits"][target]["options"]["l2_cache_bytes"] = cache << 20
        with cc.derive(cfg) as c:
            stage = c.compile(ir, exit=target, through="block@segments", text=True)
            artifact = json.loads(c.compile_runtime(ir, exit=target)[0])
        return stage, artifact["source"]

    # 128 rows of both query and output on 132 SMs occupy 8.25 MiB.
    # K and V take 2 MiB per *physical* group, independent of fanout.
    stage, source = lower(**{"segment-cache-order": True})
    assert (b"block.segment_outer_fast" in stage) == full
    assert (b"block.segment_longest_first" in stage) == full
    _, control = lower(**{"segment-cache-order": False, "segment-outer-fast": full,
                          "segment-longest-first": full})
    assert source == control
    stage, _ = lower(**{"segment-cache-band": True})
    assert (b"block.segment_outer_fast" in stage) == (band == b * 32)
    if 0 < band < b * 32:
        assert f"block.segment_outer_width = {band} : i64".encode() in stage
    else:
        assert b"block.segment_outer_width" not in stage


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("reason", ["pitch", "underfilled", "noncausal", "unbounded", "source"])
def test_cache_sweep_requires_a_dense_parallel_prefix(target, reason):
    from examples import online_grouped_causal

    n = 256 if reason == "underfilled" else 1024
    q, kv = (2, 32, n, 128), (2, 8, n, 128)
    source = grouped_attention if reason == "noncausal" else online_grouped_causal
    cc, ir = specialize(target, source, [q, kv, kv, q, None])
    if reason == "source":
        ir = ir.replace(b"kir.structured,", b"kir.structured, kir.strict_numerics,")
    cfg = segment_config(target, "128x128", **{
        "segment-cache-order": True, "segment-cache-band": True,
        "bound-segments": reason != "unbounded",
    })
    opts = cfg["exits"][target]["options"]
    opts["l2_cache_bytes"] = 50 << 20
    if reason == "pitch":
        args = cc.configuration["exits"][target]["options"]["arguments"]
        args[1]["strides"] = [8*n*144, n*144, 144, 1]
        opts["arguments"] = args
    with cc.derive(cfg) as c:
        stage = c.compile(ir, exit=target, through="block@segments", text=True)
    assert b"block.segment_outer" not in stage
    assert b"block.segment_longest_first" not in stage


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("shared", [True, False])
def test_cache_band_leaves_independent_groups_and_query_tail_intact(target, shared):
    from examples import online_grouped_causal
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("the full 128x128 panel needs SM90 resources")
    require_backend(target)
    program = online_grouped_causal if shared else online_attention
    seed = torch.Generator().manual_seed(117)
    q = torch.randn((2, 32, 513, 128), generator=seed, dtype=torch.float16).cuda()
    k, v = [torch.randn((2, 8 if shared else 32, 3072, 128), generator=seed, dtype=q.dtype).cuda()
            for _ in range(2)]
    v[..., 512, 0] = torch.arange(v.shape[1], device=k.device, dtype=v.dtype) + 50

    def execute(**policies):
        fixed = policies.pop("fixed_views", False)
        cfg = segment_config(target, "128x128", **policies)
        if target == "cutile":
            cfg["exits"][target]["options"]["fixed_segment_views"] = fixed
        return I.jit(program, backend=target, configuration=cfg)(q, k, v, .125)

    ref = execute(**{"segment-cache-order": False})
    for options in ({"segment-cache-order": True}, {"segment-cache-band": True},
                    {"segment-cache-band": True, "segment-longest-first": True},
                    {"segment-cache-band": True, "segment-late-mass": True},
                    {"segment-cache-band": True, "segment-late-mass": True, "fixed_views": True}):
        torch.testing.assert_close(execute(**options), ref, rtol=0., atol=0.)


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("mode", ["direct", "late", "guard", "split", "wide", "ahead", "peaks"])
def test_late_row_mass_keeps_the_unrounded_source_and_accumulator_budget(target, mode):
    q = (1, 4, 1024, 64)
    stats = mode == "peaks"
    cc, ir = specialize(target, attention_power if stats else online_attention,
                        [q] * 4 + [q[:-1]] * stats + [None])
    cfg = segment_config(target, "64x128" if mode == "wide" else "64x64", **{
        "segment-late-mass": mode != "direct", "segment-score-lookahead": mode == "ahead",
        "split-segment-product": mode == "split", "fold-segment-validity": mode != "guard",
    })
    with cc.derive(cfg) as c:
        stage = c.compile(ir, exit=target, through="block@segments", text=True)
        source = json.loads(c.compile_runtime(ir, exit=target)[0])["source"]
    assert (b"block.segment_late_mass" in stage) == (mode == "late")
    if mode in ("late", "direct"):
        dot, total, narrow = (("tl.dot", "tl.sum", "tl.cast") if target == "triton"
                              else ("ct.mma", "ct.sum", "ct.astype"))
        mass = source.index(total + "(")
        pv = source.index(dot + "(", source.index(dot + "(") + 1)
        assert (pv < mass) == (mode == "late")
        operand = re.match(r"\w+\.sum\((v\d+),", source[mass:])[1]
        assert f"{narrow}({operand}," in source
        assert f"{operand} = " + ("tl" if target == "triton" else "ct") + ".exp2(" in source


@pytest.mark.parametrize("pitch,fixed", [(128, True), (144, True), (129, False), (0, False)])
def test_fixed_segment_views_use_the_real_pitch_and_reduce_power_of_two_indices(pitch, fixed):
    from examples import online_grouped_causal

    q, kv = (2, 32, 4096, 128), (2, 8, 4096, 128)
    cc, ir = specialize("cutile", online_grouped_causal, [q, kv, kv, q, None])
    args = cc.configuration["exits"]["cutile"]["options"]["arguments"]
    args[1]["strides"] = [8*4096*pitch, 4096*pitch, pitch, 1]
    cfg = segment_config("cutile", "128x128")
    cfg["exits"]["cutile"]["options"].update(arguments=args, fixed_segment_views=True)
    with cc.derive(cfg) as c:
        source = json.loads(c.compile_runtime(ir, exit="cutile")[0])["source"]
    assert ("static_stride_dims" in source) == fixed
    assert ("static_shape_dims" in source) == fixed
    if fixed:
        assert "//" not in source and ">>" in source


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("bounded", [False, True])
def test_physical_row_order_needs_independent_prefixes(target, bounded):
    from examples import online_grouped_causal

    q, kv = (2, 6, 257, 64), (2, 2, 193, 64)
    for program in (online_grouped_causal, grouped_attention):
        cc, ir = specialize(target, program, [q, kv, kv, q, None])
        cfg = segment_config(target, "64x64", **{
            "segment-outer-fast": True, "segment-longest-first": True, "bound-segments": bounded,
        })
        with cc.derive(cfg) as c:
            stage = c.compile(ir, exit=target, through="block@segments", text=True)
            artifact = json.loads(c.compile_runtime(ir, exit=target)[0])
        active = bounded and program is online_grouped_causal
        assert (b"block.segment_outer_fast" in stage) == active
        assert (b"block.segment_longest_first" in stage) == active
        assert artifact["grid"] == [2 * 6 * 5, 1, 1]


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("grouped", [False, True])
def test_physical_row_order_preserves_member_sequence(target, grouped):
    from examples import online_grouped_causal
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    require_backend(target)
    seed = torch.Generator().manual_seed(390)
    program = online_grouped_causal if grouped else online_attention
    heads = 2 if grouped else 6
    q = torch.randn((2, 6, 257, 64), generator=seed, dtype=torch.float16).cuda()
    k, v = [torch.randn((2, heads, 193, 64), generator=seed, dtype=q.dtype).cuda() for _ in range(2)]
    # Expose a misplaced group or an overwritten tail even when two rows
    # have similar averages. Every key contributes to the final query tile.
    v[..., -1, 0] = torch.arange(heads, device=v.device, dtype=v.dtype) + 20
    reference = None
    for fast in (False, True):
        for longest in (False, True):
            cfg = segment_config(target, "64x64", **{
                "segment-outer-fast": fast, "segment-longest-first": longest,
            })
            result = I.jit(program, backend=target, configuration=cfg)(q, k, v, -0.125)
            if reference is None:
                reference = result.clone()
            else:
                torch.testing.assert_close(result, reference, rtol=0., atol=0.)


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("queries,keys,expect", [(192, 192, True), (129, 192, True),
                                                  (129, 128, False), (192, 193, False)])
def test_next_score_requires_a_complete_boundary_panel(target, queries, keys, expect):
    q, kv = (1, 2, queries, 64), (1, 2, keys, 64)
    cc, ir = specialize(target, online_attention, [q, kv, kv, q, None])
    with cc.derive(segment_config(target, "64x64", **{"segment-score-lookahead": True})) as c:
        stage = c.compile(ir, exit=target, through="block@segments", text=True)
    assert (b"block.segment_score_lookahead" in stage) == expect
    if expect:
        before, rest = stage.split(b"scf.for ", 1)
        body, after = rest.split(b"scf.yield ", 1)
        assert before.count(b'"block.tile_dot"') == after.count(b'"block.tile_dot"') == 1
        assert body.count(b'"block.tile_dot"') == 2
        assert body.index(b"transpose_rhs = true") < body.index(b"transpose_rhs = false")


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("grouped", [False, True])
def test_next_score_keeps_the_diagonal_and_carry_order(target, grouped):
    from examples import online_grouped_causal
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    require_backend(target)
    seed = torch.Generator().manual_seed(8413)
    program = online_grouped_causal if grouped else online_attention
    q = torch.randn((2, 8, 257, 64), generator=seed, dtype=torch.float16).cuda()
    k, v = [torch.randn((2, 2 if grouped else 8, 320, 64), generator=seed, dtype=q.dtype).cuda()
            for _ in range(2)]
    def execute(active):
        cfg = segment_config(target, "64x64", **{"segment-score-lookahead": active})
        return I.jit(program, backend=target, configuration=cfg)(q, k, v, .125)
    torch.testing.assert_close(execute(True), execute(False), rtol=0., atol=0.)


@pytest.mark.parametrize("sm,width", [(90, 64), (90, 128), (120, 64)])
def test_rotated_scores_do_not_duplicate_cutile_worker_pressure(sm, width):
    q, kv = (2, 8, 257, width), (2, 8, 512, width)
    cc, ir = specialize("cutile", online_attention, [q, kv, kv, q, None])

    def launch(ahead):
        cfg = segment_config("cutile", f"{width}x{width}", **{"segment-score-lookahead": ahead})
        cfg["exits"]["cutile"]["options"].update(sm=sm, calibration=f"sm{sm}")
        with cc.derive(cfg) as c:
            stage = c.compile(ir, exit="cutile", through="block@segments", text=True)
            assert (b"block.segment_score_lookahead" in stage) == ahead
            data = json.loads(c.compile_runtime(ir, exit="cutile")[0])
        return data["rows"]

    assert launch(False) == launch(True)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_default_fold_accumulates_into_the_scaled_carry(target):
    dims = (4, 32, 4096, 128)
    cc, ir = specialize(target, online_attention, [dims] * 4 + [None])
    with cc.derive(segment_config(target)) as c:
        state, report = c.compile(ir, exit=target, through="block@segments", text=True, explain=True)
        assert b"block.joint_moment" in state and b"block.prefix_split" in state
        candidate, = [e["details"] for e in report["events"]
                      if e["action"] == "candidate" and e["details"]["selected"]]
        assert candidate["candidate"] == "128x128"
        terms = candidate["terms"]
        assert terms["peak_live"]["value"] == max(
            terms[k]["value"] for k in ("score_live", "normalize_live", "accumulate_live")
        ) == 49536
        assert terms["operand_panels"]["value"] == 3 * 128 * 128 * 2
        assert guarded_updates(state) == 0
        assert state.count(b"arith.divf ") == 1
        assert b"tensor<128xf32>" in next(line for line in state.splitlines() if b"arith.divf" in line)
        data, _ = c.compile_runtime(ir, exit=target)
        src = json.loads(data)["source"].encode()
        if target == "triton":
            assert json.loads(data)["rows"][0]["native"] == {"num_warps": 8, "num_stages": 3}
            assert src.count(b"tl.make_tensor_descriptor(") == 4
            assert src.count(b".load([") == 5 and src.count(b".store([") == 1
            assert b"tl.load(" not in src and b"tl.store(" not in src
        if target == "cutile":
            assert b"ct.load(" in src and b"allow_tma=True" in src and b"ct.store(" in src
            assert all(s not in src for s in (b"ct.gather(", b"ct.scatter(", b"while "))
            assert b"in range(" in src
    regular = cc.compile(ir, exit=target)
    assert b"allow_tma=True" not in regular and b"make_tensor_descriptor" not in regular


@pytest.mark.parametrize("rows,width,boundary", [(64, 128, True), (128, 64, False), (64, 64, True)])
@pytest.mark.parametrize("members", [127, 257, 4096])
def test_full_prefix_and_mixed_tiles_cover_all_members(rows, width, boundary, members):
    q, kv = (1, 4, 257, 128), (1, 4, members, 128)
    cc, ir = specialize("cutile", online_attention, [q, kv, kv, q, None])
    cfg = {
        "nodes": {
            "block": {
                "decisions": {"levels/execution/block::segment-partition": {"candidate": f"{rows}x{width}"}}
            }
        }
    }
    with cc.derive(cfg) as selected:
        stage = selected.compile(ir, exit="cutile", through="block@segments", text=True)
        split = members > width
        peeled = boundary and members >= q[-2]
        assert stage.count(b"scf.for ") == 2 * int(split) - int(peeled)
        assert stage.count(b'"block.tile_dot"') == 2 + 2 * split
        if split:
            prefix, diagonal = stage.split(b"scf.yield", 1)
            assert b"arith.cmpi sle" not in prefix and b"arith.cmpi sle" in diagonal
            assert guarded_updates(prefix) == 0
            assert guarded_updates(diagonal) == int(not boundary)
        src = selected.compile(ir, exit="cutile")
        assert b"ct.gather(" not in src and b"ct.scatter(" not in src


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("capacity", [dict(registers=32768), dict(dynamic_shared_per_block=65536)])
def test_single_resident_tile_still_requires_physical_capacity(target, capacity):
    dims = (2, 8, 1024, 128)
    cc, ir = specialize(target, online_attention, [dims] * 4 + [None])
    cfg = segment_config(target, "128x128")
    cfg["exits"][target]["options"].update(capacity)
    with cc.derive(cfg) as c, pytest.raises(I.CompilationError, match="unavailable candidate"):
        c.compile(ir, exit=target, through="block@segments")


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize("overlap", [False, True])
def test_traversal_and_downstream_pipeline_are_independent(target, bounded, overlap):
    dims = (1, 4, 4093, 128)
    cc, ir = specialize(target, online_attention, [dims] * 4 + [None])
    cfg = segment_config(target, "128x128", **{"bound-segments": bounded, "segment-pipeline": overlap})
    with cc.derive(cfg) as c:
        state = c.compile(ir, exit=target, through="block@segments", text=True)
        data, _ = c.compile_runtime(ir, exit=target)
    artifact = json.loads(data)
    assert (b"block.prefix_bound" in state) == bounded
    assert state.count(b'"block.tile_dot"') == (4 if bounded else 2)
    assert guarded_updates(state) == int(not bounded)
    assert artifact["grid"] == [128, 1, 1]
    if target == "triton":
        assert artifact["source"].count("tl.make_tensor_descriptor(") == 4
        assert artifact["rows"][0]["native"] == {"num_warps": 8, "num_stages": 3 if overlap else 1}
    else:
        latency = (2 if bounded else 4) if overlap else 1
        assert artifact["source"].count(f"latency={latency},allow_tma=True") == 2


@pytest.mark.parametrize("kernel,extra", [(online_attention, 0), (online_grouped_causal, 0),
                                          (attention_statistics, 3)])
@pytest.mark.parametrize("sm", [90, 120])
def test_simultaneous_rectangles_only_change_the_aligned_prefix(kernel, extra, sm):
    from compiler_profiles import profile, specialize as bind
    q = (2, 8, 4096, 128)
    kv = (2, 2, 4096, 128) if kernel is online_grouped_causal else q
    cc, ir = bind("cutile", kernel, [q, kv, kv, q] + [q[:-1]] * extra + [None])
    if extra:
        ir = I.canonical_ir(kernel, by_members=True)
    if kernel is online_grouped_causal:
        ir = I.canonical_ir(kernel, dimensions={"Element": "bf16"})

    def emit(enabled, transfers=True):
        cfg = profile("cutile", sm)
        cfg["nodes"] = segment_config("cutile", "64x64",
                                      **{"segment-transfers": transfers})["nodes"]
        cfg["exits"]["cutile"]["options"]["parallel_panel_reads"] = enabled
        with cc.derive(cfg) as compiler:
            return json.loads(compiler.compile(ir, exit="cutile"))

    base, changed = emit(False), emit(True)
    for key in ("grid", "rows", "abi"):
        assert base[key] == changed[key]
    def first_pair(source):
        return source.split(" in range(", 1)[1].split("ct.mma(", 1)[0].count("ct.load(")
    assert first_pair(base["source"]) == 1
    assert first_pair(changed["source"]) == (2 if sm == 90 else 1)
    assert changed["source"].count("latency=2,allow_tma=True") == (2 if sm == 90 else 0)
    assert emit(True, False)["source"] == emit(False, False)["source"]


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_segment_guards_and_division_need_separate_proofs(target):
    dims = (1, 2, 513, 64)
    cc, ir = specialize(target, online_attention, [dims] * 4 + [None])
    def lower(root, **policies):
        with cc.derive(segment_config(target, "64x64", **policies)) as c:
            return c.compile(root, exit=target, through="block@segments", text=True)
    def quotient(program):
        return next(line for line in program.splitlines() if b"arith.divf " in line)
    regular = lower(ir)
    assert guarded_updates(regular) == 0 and b"tensor<64xf32>" in quotient(regular)
    guarded = lower(ir, **{"fold-segment-validity": False})
    assert guarded_updates(guarded) == 2 and b"tensor<64xf32>" in quotient(guarded)
    for exact in (
        lower(ir, **{"segment-reciprocal": False}),
        lower(ir.replace(b"<arcp>", b"<none>")),
        lower(ir.replace(b"preserve-sign", b"ieee")),
    ):
        assert b"tensor<64x64xf32>" in quotient(exact)
    for mode in (b"kir.strict_numerics", b'kir.normalization = "source"'):
        strict = lower(ir.replace(b"kir.structured,", b"kir.structured, " + mode + b","))
        assert b"block.joint_moment" not in strict and b"block.tile_dot" not in strict


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("kernel,count", [(attention_entropy, 1), (attention_power, 1), (attention_statistics, 3)])
def test_peak_based_statistics_keep_nonfinite_row_guard(target, kernel, count):
    shape = (1, 2, 513, 64)
    cc, ir = specialize(target, kernel, [shape] * 4 + [shape[:-1]] * count + [None])
    with cc.derive(segment_config(target, "64x64")) as c:
        state = c.compile(ir, exit=target, through="block@segments", text=True)
        assert b"block.joint_moment" in state
        assert guarded_updates(state) == 2
        src = json.loads(c.compile(ir, exit=target))["source"]
    if target == "triton":
        assert src.count("tl.make_tensor_descriptor(") == 4
        assert src.count("tl.store(") == count


@pytest.mark.parametrize("pitch", [129, 1 << 39, 0])
def test_descriptor_layout_rejection_is_local_to_one_operand(pitch):
    q, kv = (2, 8, 257, 128), (2, 2, 513, 128)
    cc, ir = specialize("triton", grouped_attention, [q, kv, kv, q, None])
    args = cc.configuration["exits"]["triton"]["options"]["arguments"]
    args[1]["strides"][-2] = pitch
    cfg = segment_config("triton", "64x64")
    cfg["exits"]["triton"]["options"]["arguments"] = args
    with cc.derive(cfg) as c:
        src = json.loads(c.compile(ir, exit="triton"))["source"]
    assert src.count("tl.make_tensor_descriptor(") == 3
    assert "tl.load(v1+" in src
    assert src.count("tl.dot(") == 2


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_split_payload_preserves_the_weight_and_transfer_count(target):
    q, k, v, out = (1, 4, 257, 64), (1, 4, 193, 64), (1, 4, 193, 128), (1, 4, 257, 128)
    cc, ir = specialize(target, online_attention, [q, k, v, out, None])
    def forms(split):
        with cc.derive(segment_config(target, "64x64", **{"split-segment-product": split})) as c:
            return (c.compile(ir, exit=target, through="block@segments", text=True),
                    json.loads(c.compile(ir, exit=target))["source"])
    full, original = forms(False)
    split, source = forms(True)
    assert full.count(b'"block.tile_dot"') == 4 and split.count(b'"block.tile_dot"') == 6
    assert split.count(b'"block.tile_half"') == 8 and split.count(b'"block.tile_cat"') == 2
    assert split.count(b"arith.truncf ") == full.count(b"arith.truncf ")
    assert source.count(".load(") == original.count(".load(") == 5
    assert source.count("tl.split(" if target == "triton" else "ct.extract(") == 8
    assert source.count("tl.join(" if target == "triton" else "ct.cat(") == 2


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("tile,keys,split,bounded", [
    ("128x128", 257, False, True),
    ("128x128", 257, True, True),
    ("128x64", 193, False, True),
    ("128x64", 193, True, True),
    ("64x64", 257, False, False),
])
def test_gpu_segment_product_numerics(target, tile, keys, split, bounded):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    require_backend(target)
    if tile == "128x128" and torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("full row and member tiles require the staged operand profile")
    seed = torch.Generator().manual_seed(863)
    q, k, v = [
        torch.randn((1, 2, n, 128), dtype=torch.float16, generator=seed).cuda()
        for n in (257, keys, keys)
    ]
    policy = segment_config(target, tile, **{
        "bound-segments": bounded, "split-segment-product": split,
    })
    # The execution profile, including TMA eligibility, comes from these views.
    kernel = I.jit(online_attention, backend=target, configuration={"nodes": policy["nodes"]})
    scale = 128 ** -0.5
    visible = torch.arange(257, device=q.device)[:, None] >= torch.arange(keys, device=q.device)
    scores = (q.double() @ k.double().mT) * scale
    out = kernel(q, k, v, scale)
    expected = scores.masked_fill(~visible, -math.inf).softmax(-1) @ v.double()
    torch.testing.assert_close(out, expected.half(), atol=0.002, rtol=0.002)
    if tile.endswith("x64"):
        # A second segment can be entirely invisible to just part of the
        # row block. Its dot may evaluate 0 * NaN or 0 * Inf internally.
        v[..., 64:, 0] = math.nan
        v[..., 64:, 1] = math.inf
        poisoned = kernel(q, k, v, scale)
        torch.testing.assert_close(poisoned[..., :64, :], out[..., :64, :], atol=0, rtol=0)
        assert poisoned[..., 64:, 0].isnan().all()
        assert not poisoned[..., 64:, 1].isfinite().any()


@pytest.mark.parametrize("target,width", [("mojo", 128), ("rvv", 16), ("bangc", 64)])
@pytest.mark.parametrize("bounded,joined", [(False, False), (True, False), (True, True)])
def test_projected_products_share_one_score_panel(target, width, bounded, joined):
    dims = (1, 8, 1024, 64)
    cc, source = specialize(target, online_attention, [dims] * 4 + [None])
    stage = "dsa@supplied" if target == "bangc" else "cpu@vectorized"
    with cc.derive(configuration(target, width, bounded, joined)) as selected:
        ir = selected.compile(source, exit=target, through=stage, text=True)
        if target == "bangc":
            assert ir.count(b'"dsa.panel_contract"') == 2
            assert b'"dsa.transpose_panel"' in ir
            assert b"__bang_conv(" in selected.compile(ir, exit=target, after=stage)
        elif target == "rvv" and bounded and joined:
            assert b"cpu.score_panel = array<i64: 16, 16>" in ir
            assert ir.count(b'"cpu.panel_matmul"') == 2
            assert ir.count(b"accumulate = true") == 1
            assert b"arith.minsi" in ir and b"vector.reduction" not in ir
            native = selected.compile(ir, exit=target, after=stage)
            assert b"__riscv_vfmacc_vf_f32m2(" in native
        else:
            assert b"cpu.segment_panel" in ir
            rows = 2 if target == "rvv" else 1
            assert f"cpu.query_rows = {rows} ".encode() in ir
            assert ir.count(b"vector.reduction <add>") == rows
            assert ir.count(b'"cpu.buffer_store"') == ir.count(b'"cpu.buffer_load"') == 2 * rows
            # Each group loads rows queries, one K and one V.
            assert ir.count(b"vector.transfer_read") == 8 * (rows + 2)
            assert ir.count(b"vector.transfer_write") == 8 * rows
            assert ir.count(b"vector.fma") == rows * 16
            if target == "rvv":
                native = selected.compile(ir, exit=target, after=stage)
                assert b"__riscv_vfredusum" in native and b"__builtin_elementwise_fma" in native


@pytest.mark.parametrize("dtype", ["f16", "bf16"])
def test_prefix_group_is_orthogonal_to_causal_clipping(dtype):
    q, kv = (2, 32, 4096, 128), (2, 8, 4096, 128)
    cc, _ = specialize("mojo", online_grouped_causal, [q, kv, kv, q, None])
    source = I.canonical_ir(online_grouped_causal, dimensions={"Element": dtype})
    opts = dict(l1_cache_bytes=49152, vector_bits=512, segment_width=16)
    with cc.derive({"exits": {"mojo": {"options": opts}}}) as c:
        ir = c.compile(source, exit="mojo", through="cpu@vectorized", text=True)
        assert b"shared.product_prefix_groups = array<i64: 1, 4>" in ir
        assert b"cpu.score_panel = array<i64: 16, 16>" in ir
        assert b"arith.minsi" in ir and b"arith.divsi" in ir
        assert ir.count(b"cpu.register_panel") == 2
        # The two reductions belong to the row maximum and normalizer.
        # Neither contraction horizontally reduces the feature dimension.
        assert ir.count(b"vector.fma") == 12
        assert ir.count(b"vector.reduction <maxnumf>") == 1
        assert ir.count(b"vector.reduction <add>") == 1
        assert re.search(rb"math.exp2 .*: vector<16xf32>", ir)
        assert b"vector.shuffle" in ir
        assert b"shared.product_reciprocal" in ir
        buffers = re.findall(rb"memref.alloca\(\) : memref<(\d+)xf32>", ir)
        # Peak, mass and the incoming row factors are the only row scalars.
        assert len(buffers) == 7 and buffers.count(b"16") == 3
        assert sum(map(int, buffers)) * 4 < 49152
    with cc.derive({"exits": {"mojo": {"options": dict(opts, l1_cache_bytes=4096)}}}) as c:
        ir = c.compile(source, exit="mojo", through="cpu@vectorized", text=True)
        assert b"cpu.score_panel" not in ir
    with cc.derive({"exits": {"mojo": {"options": opts}}}) as c:
        precise = source.replace(b"fastmath = #arith.fastmath<arcp>", b"fastmath = #arith.fastmath<none>")
        assert precise != source
        ir = c.compile(precise, exit="mojo", through="cpu@vectorized", text=True)
        assert b"shared.product_reciprocal" not in ir
        assert re.search(rb"arith.divf .*: vector<16xf32>", ir)


def test_natural_and_rounded_weights_have_distinct_lowerings():
    q = (8, 128, 32)
    cc, src = specialize("rvv", natural_attention_fold, [q] * 4 + [None])
    opts = dict(vector_bits=128, max_lmul_eighths=32, l1_cache_bytes=32768)
    with cc.derive({"exits": {"rvv": {"options": opts}}}) as c:
        ir = c.compile(src, exit="rvv", through="cpu@vectorized", text=True)
        assert b"cpu.score_panel = array<i64: 16, 16>" in ir
        assert b"math.exp " in ir and b"arith.truncf" not in ir
        native = json.loads(c.compile(src, exit="rvv"))["source"]
        assert native.count("__riscv_vfmacc_vf_f32m4(") == 8
        assert native.count("__riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(") == 4
        # The rows already carry state. Dropping the live-in or using the
        # destination itself as a scale vector changes the computation.
        scaled = next(line for line in ir.splitlines()
                      if b'"cpu.panel_matmul"' in line and b"accumulate = true" in line)
        operands = scaled.split(b'"cpu.panel_matmul"(')[1].split(b")", 1)[0].split(b", ")
        assert len(operands) == 4
        for replacement in (scaled.replace(b"accumulate = true", b"accumulate = false"),
                            scaled.replace(operands[3] + b")", operands[2] + b")")
                            .replace(b"memref<16xf32>) ->", b"memref<512xf32>) ->")):
            assert replacement != scaled
            with pytest.raises(I.CompilationError, match="row scale"):
                c.compile(ir.replace(scaled, replacement), exit="rvv", after="cpu@vectorized")
        terminal = c.compile(src, exit="rvv", through="rvv@realized", text=True)
        live = next(line for line in terminal.splitlines()
                    if b'"rvv_host.task_panel_matmul"' in line and b"accumulate = true" in line)
        assert len(live.split(b'"rvv_host.task_panel_matmul"(')[1].split(b")", 1)[0].split(b", ")) == 4
    with cc.derive({"exits": {"rvv": {"options": dict(opts, panel_products=False)}}}) as c:
        plain = c.compile(src, exit="rvv", through="cpu@vectorized", text=True)
        assert b"cpu.score_panel = array<i64: 16, 16>" in plain
        assert b"cpu.register_panel" not in plain


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_prefix_group_result_and_future_inactive_blocks(dtype):
    require_backend("mojo")
    torch = pytest.importorskip("torch")
    gen = torch.Generator().manual_seed(86)
    q, k, v = [
        torch.randn(shape, generator=gen).to(getattr(torch, dtype))
        for shape in ((2, 4, 128, 32), (2, 2, 128, 32), (2, 2, 128, 64))
    ]
    scale = 32 ** -0.5
    kernels = I.jit(online_grouped_causal, backend="mojo")
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.double(), k.repeat_interleave(2, 1).double(), v.repeat_interleave(2, 1).double(),
        is_causal=True, scale=scale)
    actual = kernels(q, k, v, scale)
    torch.testing.assert_close(actual, expected.to(q.dtype), atol=.02, rtol=.02)
    v[:, :, 64:, 0] = math.nan
    poisoned = kernels(q, k, v, scale)
    torch.testing.assert_close(poisoned[:, :, :64], actual[:, :, :64], atol=0, rtol=0)
    assert poisoned[:, :, 64:, 0].isnan().all()


@pytest.mark.parametrize("rows,members", [(65, 65), (257, 129), (127, 192)])
def test_short_row_and_member_panels_keep_both_contractions(rows, members):
    q = (1, 2, rows, 64)
    k = (1, 2, members, 64)
    cc, source = specialize("bangc", online_attention, [q, k, k, q, None])
    with cc.derive(configuration("bangc", 64, True, True)) as chosen:
        ir = chosen.compile(source, exit="bangc", through="dsa@supplied", text=True)
        assert ir.count(b'"dsa.panel_contract"') == 2
        assert b"arith.minsi" in ir
        chosen.compile(ir, exit="bangc", after="dsa@supplied")


@pytest.mark.parametrize("attribute,strict", [(b"preserve-sign", b"ieee"), (b"<afn>", b"<nsz>")])
def test_panel_does_not_grant_an_exponent_permission(attribute, strict):
    dims = (1, 8, 1024, 64)
    cc, source = specialize("mojo", online_attention, [dims] * 4 + [None])
    assert attribute in source
    with cc.derive(configuration("mojo", 128, True, True)) as selected:
        program = selected.compile(
            source.replace(attribute, strict), exit="mojo", through="cpu@formed", text=True
        )
        assert b"shared.product_segments" not in program


@pytest.mark.parametrize("bounded,joined", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("length", [192, 193])
def test_multiple_score_panels_numerically(bounded, joined, length):
    require_backend("mojo")
    torch = pytest.importorskip("torch")
    seed = torch.Generator().manual_seed(851)
    q, k, v = (torch.randn((1, 2, length, 64), dtype=torch.float16, generator=seed) for _ in range(3))
    kernel = I.jit(
        online_attention, backend="mojo", configuration=configuration("mojo", 64, bounded, joined)
    )
    out = kernel.run(q, k, v, 0.125)
    scores = (q.double() @ k.double().mT) * 0.125
    mask = torch.ones(length, length, dtype=torch.bool).tril()
    expected = (scores.masked_fill(~mask, -math.inf).softmax(-1) @ v.double()).half()
    torch.testing.assert_close(out, expected, atol=0.002, rtol=0.002)
    v[:, :, 128:, :3] = math.nan
    again = kernel.run(q, k, v, 0.125)
    torch.testing.assert_close(again[..., :128, :], out[..., :128, :], atol=0, rtol=0)
    assert again[..., 128:, :3].isnan().all()


@I.fn
def summarize(k, v, positions, q, rows, scale):
    m, ok, w, centered, payload = _weights(k, v, positions, q, rows, scale)
    pair = w * w
    fourth = pair * pair
    # One unpublished dependency, a translated fourth moment, an odd
    # degree, and an unrelated field deliberately left on its local basis.
    return I.record(
        ok=ok,
        m=m,
        z=I.sum(w, axis=1),
        y=payload,
        p=I.sum(fourth, axis=1),
        x=I.sum(centered * fourth, axis=1),
        odd=I.sum(w * fourth * I.cast(positions[None, :] < rows[:, None], I.f32), axis=1),
        other=I.sum(I.cast(w > 0.0, I.f32), axis=1),
    )


@I.fn
def combine(a, b):
    m = I.select(a.ok, a.m, b.m)
    m = I.select(b.ok, I.max_num(m, b.m), m)
    da = I.select(a.ok, a.m, m) - m
    db = I.select(b.ok, b.m, m) - m
    u = I.select(a.ok, I.exp2(da, approximate=True, flush_to_zero=True), 0.0)
    v = I.select(b.ok, I.exp2(db, approximate=True, flush_to_zero=True), 0.0)
    l, r = (u * u) * (u * u), v * v * v * v
    return I.record(
        ok=I.or_(a.ok, b.ok),
        m=m,
        z=u * a.z + v * b.z,
        y=u[:, None] * a.y + v[:, None] * b.y,
        p=l * a.p + r * b.p,
        x=(a.p * da + a.x) * l + (b.x + db * b.p) * r,
        odd=l * (u * a.odd) + (r * v) * b.odd,
        other=a.other + b.other,
    )


@I.kernel
def held_out(
    q: I.In[I.f16, ("B", "H", "Q", "D")],
    k: I.In[I.f16, ("B", "H", "K", "D")],
    v: I.In[I.f16, ("B", "H", "K", "V")],
    y: I.Out[I.f16, ("B", "H", "Q", "V")],
    x: I.Out[I.f32, ("B", "H", "Q")],
    z: I.Out[I.f32, ("B", "H", "Q")],
    counts: I.Out[I.f32, ("B", "H", "Q")],
    scale: I.f32,
):
    rows = I.indices(I.domain(0, q.dim(2)))
    js = I.indices(I.domain(0, k.dim(2)))
    for b in I.parallel(q.dim(0)):
        for h in I.parallel(q.dim(1)):
            blank = I.zeros((q.dim(2),), dtype=I.f32)
            initial = I.record(
                ok=I.full((q.dim(2),), False, dtype=I.bool),
                m=blank,
                z=blank,
                y=I.zeros((q.dim(2), v.dim(3)), dtype=I.f32),
                p=blank,
                x=blank,
                odd=blank,
                other=blank,
            )
            result = I.region_fold(
                (k[b, h, :, :], v[b, h, :, :], js),
                axis=0,
                normalized=True,
                identity=initial,
                summarize=summarize,
                combine=combine,
                operands=(q[b, h, :, :], rows, scale),
            )
            y[b, h, :, :] = I.cast(result.y / result.z[:, None], I.f16)
            x[b, h, :] = result.x
            z[b, h, :] = result.odd
            counts[b, h, :] = result.other


@pytest.mark.parametrize("target", ["triton", "cutile", "mojo", "rvv", "bangc"])
def test_new_summary_does_not_change_the_compiler(target):
    cc, ir = specialize(target, held_out, PROGRAMS["statistics"][1])
    if target in ("triton", "cutile"):
        state = cc.compile(ir, exit=target, through="block@segments", text=True)
        assert b"block.rebased_reductions = 4" in state
        assert b"block.translated_reductions = 1" in state
        assert state.count(b'"block.tile_dot"') == 2
    else:
        stage = "block@panels" if target == "bangc" else "cpu@panels"
        state = cc.compile(ir, exit=target, through=stage, text=True)
        import re

        assert re.search(rb'"kir.tensor_contract"\([^,()]+, [^,()]+, [^,()]+\)', state)


@pytest.mark.parametrize("target", ["mojo", "triton", "cutile"])
def test_mixed_summary_preserves_local_and_translated_values(target):
    torch = pytest.importorskip("torch")
    if target != "mojo" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    require_backend(target)
    device = "cpu" if target == "mojo" else "cuda"
    n = 133
    q = torch.zeros((1, 1, n, 64), device=device, dtype=torch.float16)
    q[..., 0] = 1.0
    k = torch.zeros_like(q)
    k[..., :64, 0] = 100.0
    k[..., 64:128, 0] = -100.0
    k[..., 128:, 0] = 101.0
    # In the second panel the local weights are 1 but all merged weights
    # underflow. A nonlinear count must still see the local weights.
    cfg = {"exits": {target: {"options": {"segment_width": 64}}}}
    y, x, fifth, count = I.jit(held_out, backend=target, configuration=cfg)(q, k, q, 1.0)
    scores = k[0, 0, :, 0].double().expand(n, n)
    mask = torch.ones_like(scores, dtype=torch.bool).tril()
    center = (scores - scores.masked_fill(~mask, -math.inf).amax(1, keepdim=True)).masked_fill(~mask, 0)
    weights = torch.where(mask, center.exp(), 0.0)
    torch.testing.assert_close(count.flatten(), mask.sum(1).float(), rtol=0, atol=0)
    torch.testing.assert_close(y, q, atol=0.002, rtol=0.002)
    torch.testing.assert_close(
        fifth.flatten(), (weights**5).tril(-1).sum(1).float(), atol=0.0003, rtol=0.0003
    )
    expected = (weights**4 * center * math.log2(math.e)).sum(1).float()
    torch.testing.assert_close(x.flatten(), expected, atol=0.0003, rtol=0.0003)


@pytest.mark.parametrize("joined", [True, False])
def test_statistic_panel_consumes_each_product_once(joined):
    from examples import attention_statistics

    torch = pytest.importorskip("torch")
    dims = (1, 2, 192, 64)
    cc, ir = specialize("mojo", attention_statistics, [dims] * 4 + [dims[:-1]] * 3 + [None])
    cfg = configuration("mojo", 64, True, joined)
    machine = {"vector_bits": 512, "vector_registers": 32, "workers": 8, "calibration": "x86"}
    with cc.derive({**cfg, "exits": {"mojo": {"options": {**machine, "segment_width": 64}}}}) as selected:
        code = selected.compile(ir, exit="mojo", through="cpu@vectorized", text=True)
        assert b"cpu.query_rows = 4 " in code
        assert code.count(b"vector.transfer_read") == 6 * 4
        assert code.count(b'"cpu.buffer_store"') == 8
        assert code.count(b"memref.store") == 4 * 3
    require_backend("mojo")
    rng = torch.Generator().manual_seed(331)
    q, k, v = [torch.randn(dims, dtype=torch.float16, generator=rng) for _ in range(3)]
    q[..., 0] = 4
    k[..., :64, 0] -= 4
    k[..., 64:128, 0] += 6
    y, h, pair, triple = I.jit(attention_statistics, backend="mojo", configuration=cfg)(q, k, v, 0.125)
    scores = (q.double() @ k.double().mT) * 0.125
    prob = scores.masked_fill(torch.ones(192, 192, dtype=torch.bool).triu(1), -math.inf).softmax(-1)
    torch.testing.assert_close(y, (prob @ v.double()).half(), atol=0.002, rtol=0.002)
    for got, want in zip(
        (h, pair, triple), (-torch.special.xlogy(prob, prob), prob**2, prob**3), strict=True
    ):
        torch.testing.assert_close(got, want.sum(-1).float(), atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("owner,rows", [("grain-256", 16), ("shared-256x4-axis1", 64)])
@pytest.mark.parametrize("length", [2048, 4096, 8192])
def test_member_work_preserves_the_owner_schedule_when_switching_register_products(owner, rows, length):
    from test_segmented_programs import specialize
    q, kv = (2, 32, 16, 128), (2, 8, length, 128)
    cc, src = specialize("mojo", grouped_attention, [q, kv, kv, q, None])
    formed = []
    for wide in (False, True):
        opts = dict(vector_bits=512, vector_registers=32, workers=8, calibration="x86",
                    l1_cache_bytes=49152, l2_cache_bytes=2097152,
                    segment_width=128, wide_register_panels=wide, panel_brgemm=False)
        cfg = {"nodes": {"cpu": {"decisions": {
            "levels/execution/cpu::ordered-owners": {"candidate": owner}}}},
            "exits": {"mojo": {"options": opts}}}
        with cc.derive(cfg) as driver:
            formed.append(driver.compile(src, exit="mojo", through="cpu@formed", text=True))
            data = json.loads(driver.compile(src, exit="mojo"))
        sweep, = data["member_sweeps"]
        assert sweep["owners"] == 1024 and sweep["query_rows"] == rows
        assert sweep["members"] == length and sweep["panel_width"] == 128
        tiles = [(96, 3), (32, 2)] if wide else [(128, 2)]
        assert sweep["register_products"] == [[rows, n, 128, 8, p, 16] for n, p in tiles] * 2
    assert formed[0] == formed[1]


@pytest.mark.parametrize("group,rows,length", [(1, 16, 2048), (3, 13, 259), (4, 16, 4096)])
def test_private_grouped_product_uses_the_projected_member_plane(group, rows, length):
    from examples import grouped_attention
    from test_segmented_programs import specialize

    q = (2, 3 * group, rows, 128)
    kv = (2, 3, length, 128)
    cc, _ = specialize("bangc", grouped_attention, [q, kv, kv, q, None])
    src = I.canonical_ir(grouped_attention, dimensions={
        "B": 2, "HQ": q[1], "HK": kv[1], "Q": rows, "K": length, "D": 128, "V": 128,
    })
    ir = cc.compile(src, exit="bangc", through="dsa@supplied", text=True)
    assert ir.count(b'"dsa.panel_contract"') == 2
    assert ir.count(b'"dsa.panel_reduce"') == 2
    if group > 1:
        divisor = f", %c{group}_i64 : i64".encode()
        assert sum(divisor in line for line in ir.splitlines() if b"arith.divsi" in line) >= 2
    code = cc.compile(ir, exit="bangc", after="dsa@supplied")
    assert b"__bang_conv(" in code


@pytest.mark.parametrize("owners", ["grain-256", "shared-256x4-axis1"])
def test_shared_keys_follow_the_head_quotient(owners):
    from examples import grouped_attention

    require_backend("mojo")
    torch = pytest.importorskip("torch")
    rng = torch.Generator().manual_seed(981)
    q = torch.randn((2, 8, 16, 64), dtype=torch.float16, generator=rng)
    k, v = [torch.randn((2, 2, 193, 64), dtype=torch.float16, generator=rng) for _ in range(2)]
    cfg = configuration("mojo", 64, False, False)
    cfg["nodes"]["cpu"]["decisions"]["levels/execution/cpu::ordered-owners"]["candidate"] = owners
    y = I.jit(grouped_attention, backend="mojo", configuration=cfg)(q, k, v, 0.125)
    scores = (q.double() @ k.repeat_interleave(4, dim=1).double().mT) * 0.125
    expected = scores.softmax(-1) @ v.repeat_interleave(4, dim=1).double()
    torch.testing.assert_close(y, expected.half(), atol=0.002, rtol=0.002)


@pytest.mark.parametrize("tile,keys", [("64x128", 257), ("128x64", 257), ("64x128", 193)])
def test_cutile_boundary_matches_causal_oracle(tile, keys):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    require_backend("cutile")
    gen = torch.Generator().manual_seed(726)
    # Exercise both geometries within the smaller SM120 per-block budget.
    depth = 64 if tile == "128x64" else 128
    q, k, v = [
        torch.randn((1, 2, n, depth), generator=gen, dtype=torch.float16).cuda() for n in (257, keys, keys)
    ]
    scale = depth**-0.5
    cfg = {
        "nodes": {
            "block": {"decisions": {"levels/execution/block::segment-partition": {"candidate": tile}}}
        }
    }
    kernel = I.jit(online_attention, backend="cutile", configuration=cfg)
    scores = q.double() @ k.double().mT * scale
    causal = torch.arange(257, device=q.device)[:, None] >= torch.arange(keys, device=q.device)
    expected = scores.masked_fill(~causal, -math.inf).softmax(-1) @ v.double()
    actual = kernel(q, k, v, scale)
    torch.testing.assert_close(actual, expected.half(), atol=0.002, rtol=0.002)


@pytest.mark.parametrize("program,fields", [
    (attention_entropy, 1), (attention_power, 1), (attention_statistics, 3),
])
@pytest.mark.parametrize("sm,tile,narrow", [
    (90, "64x128", True), (90, "128x64", False), (120, "64x128", False),
])
def test_native_row_group_depends_on_live_fields_and_geometry(program, fields, sm, tile, narrow):
    from compiler_profiles import profile, specialize as bind

    shape = (2, 8, 2048, 128)
    cc, _ = bind("cutile", program, [shape] * 4 + [shape[:-1]] * fields + [None])
    ir = I.canonical_ir(program, by_members=True)
    plans = []
    for joint in (False, True):
        cfg = profile("cutile", sm)
        cfg["nodes"] = segment_config("cutile", tile, **{"joint-moment": joint})["nodes"]
        with cc.derive(cfg) as compiler:
            data = json.loads(compiler.compile(ir, exit="cutile"))
        rows = [r["native"] for r in data["rows"]]
        assert len(rows) == len({tuple(sorted(row.items())) for row in rows})
        workers = [(row.get("num_worker_warps"), row["occupancy"]) for row in rows]
        assert ((4, 1) in workers) == narrow
        if narrow:
            assert workers[:2] == [(8, 1), (4, 1)]
        plans.append(rows)
    assert plans[0] == plans[1]


@pytest.mark.parametrize(
    "tile,depth,wide", [("64x128", 128, True), ("128x64", 128, True), ("32x32", 64, False)]
)
def test_cutile_worker_budget_depends_on_panel_shape_not_joint_switch(tile, depth, wide):
    import json

    shape = (4, 32, 4096, depth)
    cc, ir = specialize("cutile", online_attention, [shape] * 4 + [None])
    base = "levels/execution/block::"
    configs = []
    for joint in (False, True):
        cfg = {
            "nodes": {
                "block": {
                    "optimizations": {base + "joint-moment": joint},
                    "decisions": {base + "segment-partition": {"candidate": tile}},
                }
            }
        }
        with cc.derive(cfg) as chosen:
            code, _ = chosen.compile_runtime(ir, exit="cutile")
            launches = [row["native"] for row in json.loads(code)["rows"]]
            assert [r["occupancy"] for r in launches] == [1, 2, 4]
            assert all((r.get("num_worker_warps") == 8) == wide for r in launches)
            configs.append(launches)
    assert configs[0] == configs[1]


@pytest.mark.parametrize("kv_heads,cache,override,active", [
    (8, 50, {}, True), (8, 40, {}, False), (32, 100, {}, False),
    (8, 50, {"segment-late-mass": False}, False),
    (8, 50, {"segment-outer-fast": False}, False),
    (8, 50, {"segment-transfers": False}, False),
    (8, 50, {"segment-pipeline": True}, False),
    (8, 50, {"joint-moment": True}, False),
    (8, 50, {"bound-segments": True}, False),
])
def test_descriptor_fanout_requires_the_whole_member_working_set(kv_heads, cache, override, active):
    q, kv = (2, 32, 4096, 128), (2, kv_heads, 4096, 128)
    cc, src = specialize("triton", online_grouped_causal, [q, kv, kv, q, None])
    cfg = segment_config("triton", "128x128", **override)
    cfg["exits"]["triton"]["options"].update(l2_cache_bytes=cache << 20, host_descriptors=True)
    with cc.derive(cfg) as driver:
        stage = driver.compile(src, exit="triton", through="block@segments", text=True)
        for tag in (b"block.segment_outer_fast", b"block.segment_longest_first",
                    b"block.segment_late_mass"):
            assert (tag in stage) == active
        artifact = json.loads(driver.compile_runtime(src, exit="triton")[0])
        assert artifact["grid"] == [2048, 1, 1]
        if active:
            assert len(artifact["host_descriptors"]) == 4
            source = artifact["source"]
            assert source.index("tl.dot(", source.index("tl.dot(") + 1) < source.index("tl.sum(")
