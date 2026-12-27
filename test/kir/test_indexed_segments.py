"""Indirect member panels, grouped owners and split publication."""
import json
import math
import os
import shutil
from dataclasses import replace

import intentdsl as I
import pytest
from examples import paged_online_decode, paged_online_partials, splitk_paged_online_decode
from rvv_support import require_backend
from test_segmented_programs import specialize


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("group,entries", [(4, 8192), (3, 206)])
def test_indirect_segments(target, group, entries):
    heads = 8 * group
    shapes = [(16, heads, 128), (8192, 16, 8, 128), (8192, 16, 8, 128),
              (17,), (entries,), (16,), (129,), (16, heads, 8), (16, heads, 8, 128), None]
    cc, ir = specialize(target, paged_online_partials, shapes)
    formed = cc.compile(ir, exit=target, through="block@formed", text=True)
    assert b"block.group_rows" in formed and b"block.joint_moment" in formed
    artifact = json.loads(cc.compile_runtime(ir, exit=target)[0])
    assert artifact["grid"] == [16 * 8 * 8, 1, 1]
    source = artifact["source"]
    # Long indirect sweeps have a complete prefix and a masked residue.
    # A small table is an estimate for scheduling, never a loop bound.
    peeled = entries == 8192
    if target == "triton":
        assert source.count("tl.dot(") == 2 * (1 + peeled)
        assert source.count("tl.load(v4+") == 1 + peeled
        loads = [line for line in source.splitlines() if "tl.load(v4+" in line]
        assert ["mask=" in line for line in loads] == ([False, True] if peeled else [True])
    else:
        # Each version traverses the member stream once and reuses the
        # gathered index across both products.
        assert "static_stride_dims=" in source
        fast, wide = source.split("    else:")
        assert " in range(" in fast and "while " in wide
        paths = [fast, *wide.split("while ")[1:]]
        assert len(paths) == 2 + peeled
        for i, path in enumerate(paths):
            assert path.count("ct.mma(") == 2 and path.count("ct.gather(v4,") == 1
            table, = [line for line in path.splitlines() if "ct.gather(v4," in line]
            assert ("mask=" in table) == (not peeled or i == 2)


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("span", [8, 16, 32, 64])
def test_index_runs_use_one_lookup_per_covered_slot_only_on_complete_panels(target, span):
    from compiler_profiles import segment_config

    kv = (8192, span, 8, 128)
    shapes = [(16, 32, 128), kv, kv, (17,), (8192,), (16,), (129,),
              (16, 32, 8), (16, 32, 8, 128), None]
    cc, ir = specialize(target, paged_online_partials, shapes)
    cfg = segment_config(target, "16x32")
    cfg["exits"][target]["options"]["indexed_full_tiles"] = True
    with cc.derive(cfg) as c:
        stage = c.compile(ir, exit=target, through="block@segments", text=True)
    reads = [line for line in stage.splitlines() if b'"block.tile_read"(%arg4,' in line]
    assert len(reads) == 2
    # A partial run must not be collapsed. Both products reuse the same
    # IDs, and the residue always checks its own per-member predicate.
    count = 32 // span if span <= 32 else 32
    assert f"-> tensor<{count}xi32>".encode() in reads[0]
    assert b"tensor<32xi1>) -> tensor<32xi32>" in reads[1]


@pytest.mark.parametrize("members,enabled,issued", [
    (32, True, True), (64, True, True), (128, True, False), (64, False, False),
])
def test_indirect_lookahead_respects_panel_liveness(members, enabled, issued):
    from compiler_profiles import segment_config

    kv = (8192, 16, 8, 128)
    cc, ir = specialize("cutile", paged_online_partials, [
        (16, 32, 128), kv, kv, (17,), (8192,), (16,), (129,),
        (16, 32, 8), (16, 32, 8, 128), None])
    cfg = segment_config("cutile", f"16x{members}")
    cfg["exits"]["cutile"]["options"].update(
        parallel_panel_reads=enabled, indexed_full_tiles=True, registers=65536)
    with cc.derive(cfg) as c:
        src = json.loads(c.compile_runtime(ir, exit="cutile")[0])["source"]
    reads = [line for line in src.splitlines() if "ct.gather(" in line]
    tables = [line for line in reads if "ct.gather(v4," in line]
    payloads = [line for line in reads if "ct.gather(v1," in line or "ct.gather(v2," in line]
    assert tables and payloads and all("latency=" not in line for line in tables)
    assert any("mask=" in line for line in payloads)
    assert all(("latency=6" in line) == (issued and "mask=" not in line) for line in payloads)


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("sm", [90, 120])
def test_sharing_the_index_table_only_affects_estimated_traffic(target, sm):
    from compiler_profiles import profile, specialize as specialize_profile

    # The same 128 slices are read by eight independent head groups.
    # Neither 8192 entries per slice nor 1024 distinct slices is correct.
    kv = (8192, 16, 8, 128)
    shapes = [(16, 32, 128), kv, kv, (17,), (8192,), (16,), (129,),
              (16, 32, 8), (16, 32, 8, 128), None]
    cc, ir = specialize_profile(target, paged_online_partials, shapes)
    with cc.derive(profile(target, sm)) as c:
        source, info = c.compile(ir, exit=target, explain=True)
        choice, = (e["details"] for e in info["events"] if e["action"] == "candidate"
                   and e["family"].endswith("segment-partition") and e["details"]["selected"])
        terms = choice["terms"]
        assert terms["estimated_partitions"]["value"] == 128
        assert terms["visited_members"]["value"] == 1024
        assert 512 << 20 < terms["bytes"]["value"] < 530 << 20
        assert terms["panel_bandwidth"]["value"] > 1000
        kernel = json.loads(source)
        if target == "triton":
            warps = {r["native"]["num_warps"] for r in kernel["rows"]}
            assert {2, 4, 8} <= warps
        # A start unrelated to the adjacent cuts cannot justify sharing.
        changed = replace(paged_online_partials, source=paged_online_partials.source.replace(
            b"start + pos //", b"origin + pos //"))
        _, info = c.compile(I.canonical_ir(changed), exit=target, explain=True)
        choices = [e["details"] for e in info["events"] if e["action"] == "candidate"
                   and e["family"].endswith("segment-partition")]
        assert choices and all("estimated_partitions" not in r["terms"] for r in choices)


def test_power_of_two_member_offsets_narrow_only_the_bounded_coordinates():
    from compiler_profiles import profile, specialize as specialize_profile

    kv = (8192, 16, 8, 128)
    shapes = [(16, 32, 128), kv, kv, (17,), (8192,), (16,), (129,),
              (16, 32, 8), (16, 32, 8, 128), None]
    cc, ir = specialize_profile("cutile", paged_online_partials, shapes)
    with cc.derive(profile("cutile")) as c:
        stage = c.compile(ir, exit="cutile", through="cutile@callable", text=True)
        addresses = [line for line in stage.splitlines() if b'"ct_src.tile_address"' in line]
        panels = [line for line in addresses if b"(%arg1," in line or b"(%arg2," in line]
        indices = [line for line in addresses if b"(%arg4," in line]
        # The counted and wide loops and the tail use bounded intra-page indices.
        # The table lookup adds an input offset, for which no such proof exists.
        assert len(panels) == 6 and all(b"index_bits = 32" in line for line in panels)
        assert len(indices) == 3 and all(b"index_bits = 64" in line for line in indices)
        forged = stage.replace(indices[0], indices[0].replace(b"index_bits = 64", b"index_bits = 32"))
        with pytest.raises(I.CompilationError):
            c.compile(forged, exit="cutile", after="cutile@callable")


def indexed_config(counted, fixed):
    return {"exits": {"cutile": {"options": {
        "indexed_range_i32": counted, "fixed_indexed_views": fixed,
    }}}}


@pytest.mark.parametrize("counted", [False, True])
@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("span", [13, 16])
def test_guarded_index_and_physical_view_choices_are_independent(counted, fixed, span):
    shapes = [(2, 6, 64), (14, span, 2, 64), (14, span, 2, 32),
              (3,), (16,), (2,), (7,), (2, 6, 3), (2, 6, 3, 32), None]
    cc, ir = specialize("cutile", paged_online_partials, shapes)
    with cc.derive(indexed_config(counted, fixed)) as c:
        data = json.loads(c.compile_runtime(ir, exit="cutile")[0])
        formed = c.compile(ir, exit="cutile", through="block@formed", text=True)
    source = data["source"]
    assert ("static_stride_dims=" in source) == fixed
    assert "check_bounds=False" not in source
    assert "while " in source and (" in range(" in source) == counted
    assert source.count("ct.mma(") == (4 if counted else 2)
    if counted:
        tile = int(formed.split(b"block.token_span = ")[1].split()[0])
        assert f",ct.int32),{tile}):" in source
        assert str(2**31 - 1 - tile) in source
        assert "else:" in source and "ct.int64" in source
    body = source.partition("while ")[2]
    assert ("//" not in body) == (fixed and span == 16)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_indirect_segments_require_last_member_proof(target):
    shapes = [(2, 6, 64), (14, 16, 2, 64), (14, 16, 2, 32),
              (3,), (16,), (2,), (7,), (2, 6, 3), (2, 6, 3, 32), None]
    kernel = paged_online_partials
    cc, ir = specialize(target, kernel, shapes)
    # An endpoint one member earlier can leave a whole segment empty.
    shorter = replace(kernel, source=kernel.source.replace(b"count - 1", b"count - 2"))
    variants = [I.canonical_ir(shorter),
                ir.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")]
    for source in variants:
        assert source != ir
        code = cc.compile(source, exit=target, through="block@formed", text=True)
        assert b"block.group_rows" not in code


def tensors(torch, device, group=3, depth=64, width=32):
    rng = torch.Generator().manual_seed(9359)
    def rand(*shape):
        return torch.randn(shape, dtype=torch.float16, generator=rng).to(device)

    def ints(seq):
        return torch.tensor(seq, dtype=torch.int32, device=device)

    q = rand(2, group * 2, depth)
    k, v = rand(14, 16, 2, depth), rand(14, 16, 2, width)
    offsets, lengths = ints([0, 12, 16]), ints([183, 45])
    ids = ints([6, 2, 7, 1, 8, 5, 3, 9, 0, 6, 1, 13, 4, 1, 12, 11])
    cuts = ints([0, 10, 10, 12, 13, 16, 16])
    # Repeated page indices are legal. Neither a padded member nor an
    # empty split may observe a missing or nonfinite value.
    for panel in (k, v):
        panel[13, 7:] = float("nan")
        panel[12, 13:] = float("inf")
        panel[11] = float("nan")
    return q, k, v, offsets, ids, lengths, cuts, depth ** -.5


def reference(torch, args):
    q, k, v, offsets, ids, lengths, _, scale = args
    expected = []
    for b in range(q.size(0)):
        idx = ids[offsets[b]:offsets[b + 1]].long()
        views = [z[idx].flatten(0, 1)[:lengths[b]].double().transpose(0, 1) for z in (k, v)]
        query = q[b].double().unflatten(0, (k.size(2), -1))
        weights = (query @ views[0].mT * scale).softmax(-1)
        expected.append((weights @ views[1]).flatten(0, 1))
    return torch.stack(expected).half()


@pytest.mark.parametrize("storage", ["f32", "bf16"])
@pytest.mark.parametrize("backend", ["mojo", "rvv"])
def test_log_first_scatter_keeps_reciprocal_and_base_conversion(storage, backend):
    shapes = [(8, 32, 128), (2048, 32, 8, 128), (2048, 32, 8, 128),
              (9,), (1024,), (8,), (33,), (8, 32, 4), (8, 32, 4, 128), None]
    cc, _ = specialize(backend, paged_online_partials, shapes)
    source = I.canonical_ir(paged_online_partials, dimensions={"Partial": storage})
    ir = cc.compile(source, exit=backend, through="cpu@panels", text=True)
    assert ir.count(b'"cpu.panel_matmul"') == 2
    assert ir.count(b"kir.disjoint_write") == 2
    assert b'opcode = "log"' in ir and b'opcode = "log2"' not in ir
    assert ir.count(b"arith.divf") == 1
    assert (b"f32 to bf16" in ir) == (storage == "bf16")


@pytest.mark.parametrize("old,new", [
    (b"1.0 / mass", b"2.0 / mass"),
    (b"I.log(mass) * I.LOG2E", b"I.log(mass) * 2.0"),
    (b"I.log(mass)", b"I.log(state.maximum)"),
    (b"state.accumulator * inv[:, None]", b"state.accumulator + inv[:, None]"),
])
def test_unproved_indexed_publication_stays_in_source_form(old, new):
    shapes = [(2, 6, 64), (14, 16, 2, 64), (14, 16, 2, 32),
              (3,), (16,), (2,), (7,), (2, 6, 3), (2, 6, 3, 32), None]
    cc, source = specialize("mojo", paged_online_partials, shapes)
    assert b"cpu.segment_terms" in cc.compile(source, exit="mojo", through="cpu@panels", text=True)
    assert old in paged_online_partials.source
    altered = replace(paged_online_partials, source=paged_online_partials.source.replace(old, new))
    ir = cc.compile(I.canonical_ir(altered), exit="mojo", through="cpu@panels", text=True)
    assert b"cpu.segment_terms" not in ir


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("joint", [True, False])
def test_host_indexed_logs_empty_splits_and_duplicate_pages(joint):
    torch = pytest.importorskip("torch")
    args = tensors(torch, "cpu")
    q, k, v, offsets, ids, lengths, cuts, scale = args
    cfg = {"nodes": {"cpu": {"optimizations": {
        "levels/execution/cpu::join-projected-moments": joint}}},
        "exits": {"mojo": {"options": {"segment_width": 32}}}}
    for dtype in [torch.float32, torch.bfloat16]:
        logs = torch.full((2, 6, 3), torch.nan)
        out = torch.full((2, 6, 3, 32), torch.nan, dtype=dtype)
        call = I.jit(paged_online_partials, backend="mojo", configuration=cfg)
        call.prepare(*args, outputs=(logs, out)).execute()
        for batch in range(2):
            for part in range(3):
                start, end = cuts[batch*3 + part:batch*3 + part + 2].tolist()
                count = max(0, int(lengths[batch]) - (start - int(offsets[batch])) * 16)
                slots = ids[start:end].long()
                if not len(slots) or not count:
                    assert torch.isneginf(logs[batch, :, part]).all()
                    assert torch.count_nonzero(out[batch, :, part]) == 0
                    continue
                key, value = [x[slots].flatten(0, 1)[:count].double().transpose(0, 1)
                              for x in (k, v)]
                logits = (q[batch].double().view(2, 3, 64) @ key.mT) * scale
                expected = (logits.softmax(-1) @ value).flatten(0, 1)
                mass = logits.logsumexp(-1).flatten() / math.log(2.)
                torch.testing.assert_close(logs[batch, :, part].double(), mass, atol=2e-5, rtol=2e-5)
                tol = .008 if dtype == torch.bfloat16 else .001
                torch.testing.assert_close(out[batch, :, part].double(), expected, atol=tol, rtol=tol)


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("length", [0, 1, 31, 32, 33, 183])
def test_full_indexed_tiles_end_at_the_runtime_cut(target, length):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    require_backend(target)
    from compiler_profiles import segment_config

    args = list(tensors(torch, "cuda"))
    args[5][0] = length
    # The unused capacity overestimates the run. No legal read may use
    # these table entries or include a poisoned lane after the real end.
    args[4] = torch.cat((args[4], args[4].new_full((1024,), 11)))
    baseline = None
    for peel in (False, True):
        cfg = segment_config(target, "16x32")
        options = cfg["exits"][target]["options"]
        options["indexed_full_tiles"] = peel
        if target == "cutile":
            options["indexed_range_i32"] = False
        kernel = I.jit(paged_online_partials, backend=target, configuration=cfg, tuning=False)
        logs = torch.full((2, 6, 3), torch.nan, device="cuda")
        part = torch.full((2, 6, 3, 32), torch.nan, device="cuda")
        call = kernel.prepare(*args, outputs=(logs, part))
        dot = "tl.dot(" if target == "triton" else "ct.mma("
        assert call.artifact.data["source"].count(dot) == (4 if peel else 2)
        call.execute()
        assert not logs.isnan().any() and part.isfinite().all()
        assert logs[0, :, 1].isneginf().all() and not part[0, :, 1].count_nonzero()
        if baseline is None:
            baseline = logs, part
        else:
            for x, y in zip((logs, part), baseline, strict=True):
                torch.testing.assert_close(x, y, rtol=0, atol=0)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_indirect_segments_on_device(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    require_backend(target)
    args = tensors(torch, "cuda")
    expected = reference(torch, args)
    logs = torch.empty((2, 6, 3), device="cuda")
    partial = torch.empty((2, 6, 3, 32), device="cuda")
    I.jit(paged_online_partials, backend=target)(*args, outputs=(logs, partial))
    for b, s in ((0, 1), (1, 2)):
        assert torch.isneginf(logs[b, :, s]).all()
        assert (partial[b, :, s] == 0.).all()
    actual = I.jit(paged_online_decode, backend=target).run(*args)
    torch.testing.assert_close(actual, expected, rtol=.002, atol=.002)
    low = I.jit(splitk_paged_online_decode, backend=target).run(*args)
    torch.testing.assert_close(low, expected.bfloat16(), rtol=.01, atol=.005)


@pytest.mark.parametrize("target", ["mojo", "triton", "cutile"])
def test_entirely_empty_sequence_next_to_a_short_last_page(target):
    torch = pytest.importorskip("torch")
    if target == "mojo":
        if not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
            pytest.skip("requires Mojo")
        device = "cpu"
    else:
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA")
        require_backend(target)
        device = "cuda"
    args = tensors(torch, device)
    args[5][0] = 0
    expected = reference(torch, args)
    assert expected[0].count_nonzero() == 0 and expected[1].isfinite().all()
    for fn in (paged_online_decode, splitk_paged_online_decode):
        out = I.jit(fn, backend=target).run(*args)
        assert out[0].count_nonzero() == 0
        torch.testing.assert_close(out[1], expected[1].to(out.dtype), rtol=.01, atol=.005)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_publication_precision_preserves_the_grouped_segment(target):
    dims = [(16, 32, 128), (8192, 16, 8, 128), (8192, 16, 8, 128),
            (17,), (8192,), (16,), (129,), (16, 32, 8), (16, 32, 8, 128), None]
    cc, _ = specialize(target, paged_online_partials, dims)
    with cc:
        for storage in ("f32", "bf16"):
            ir = I.canonical_ir(paged_online_partials, dimensions={"Partial": storage})
            stage = cc.compile(ir, exit=target, through="block@segments", text=True)
            assert b"block.group_rows" in stage and b"block.joint_moment" in stage
            assert f"x{storage},".encode() in stage
            code = json.loads(cc.compile_runtime(ir, exit=target)[0])
            assert code["grid"] == [16 * 8 * 8, 1, 1]
            assert (".mma(" if target == "cutile" else ".dot(") in code["source"]


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_two_distinct_rounding_points_at_split_publication(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    require_backend(target)
    # The BF16 average of the narrowed vectors is exactly halfway between
    # representable outputs. A final cast alone rounds in the other direction.
    q = torch.zeros(1, 4, 64, device="cuda", dtype=torch.float16)
    k = torch.zeros(2, 16, 1, 64, device="cuda", dtype=q.dtype)
    v = torch.empty_like(k)
    v[0].fill_(1. + 3. / 1024)
    v[1].fill_(1. + 7. / 1024)
    pages, table, lengths, cuts = [
        torch.tensor(a, dtype=torch.int32, device="cuda")
        for a in ([0, 2], [1, 0], [32], [0, 1, 2])
    ]
    args = (q, k, v, pages, table, lengths, cuts, .125)
    logs = torch.empty((1, 4, 2), dtype=torch.float32, device="cuda")
    partial = torch.empty((1, 4, 2, 64), dtype=torch.bfloat16, device="cuda")
    I.jit(paged_online_partials, backend=target)(*args, outputs=(logs, partial))
    vectors = v.flip(0)[:, 0, 0].float().expand_as(partial)
    torch.testing.assert_close(logs, torch.full_like(logs, 4), rtol=0, atol=0)
    torch.testing.assert_close(partial, vectors.bfloat16(), rtol=0, atol=0)
    expected = vectors.bfloat16().float().mean(-2).bfloat16()
    direct = vectors.mean(-2).half()
    assert (expected != direct.bfloat16()).all()
    low = I.jit(splitk_paged_online_decode, backend=target).run(*args)
    wide = I.jit(paged_online_decode, backend=target).run(*args)
    torch.testing.assert_close(low, expected, rtol=0, atol=0)
    torch.testing.assert_close(wide, direct, rtol=0, atol=0)


@pytest.mark.parametrize("counted,fixed", [(False, True), (True, False), (True, True)])
@pytest.mark.parametrize("width", [32, 128])
def test_forced_counted_sequence_on_device(counted, fixed, width):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    require_backend("cutile")
    args = tensors(torch, "cuda", width=width)
    kernel = I.jit(paged_online_decode, backend="cutile", configuration=indexed_config(counted, fixed))
    call = kernel.prepare(*args)
    ids = []
    for index, rows in enumerate(call.launch_rows()):
        # The 32-column merge has just one legal row and no occupancy hint.
        if index == 1 and width == 32:
            row, = rows
            assert not row["native"]
        else:
            row, = [r for r in rows if r["native"].get("occupancy") == 2]
        ids.append(row["id"])
    assert len(ids) == 2
    selected = call.bind_rows(ids)
    selected.compile()
    selected.enqueue()
    selected.enqueue()
    torch.testing.assert_close(selected.result(), reference(torch, args), rtol=.002, atol=.002)
    for index, step in enumerate(selected.tuning_report()["steps"]):
        assert step["runtime_identity"]["row_selection"] == "forced"
        assert step["winner_row_id"] == ids[index]
        if index == 0 or width == 128:
            assert step["runtime_identity"]["native"]["occupancy"] == 2
        assert not any(row["samples"] for row in step["trials_us"])
