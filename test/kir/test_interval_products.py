"""Independent payload rows keep the original partition, stride and tail."""

import json
import math
import pytest

import intentdsl as I
from examples.attention.context import context_partials
from examples.attention.decode import grouped_partials
from test_segmented_programs import specialize


def inputs(keys=8192, *, rows=64, payload=512, side=64, batch=8, span=512):
    parts = math.ceil(keys / span)
    return [(batch, rows, payload), (batch, rows, side), (batch, keys, payload),
            (batch, keys, side), (batch, rows, parts), (batch, rows, parts, payload), None]


def config(enable):
    return {"nodes": {"block": {"optimizations": {
        "levels/execution/block::expose-contiguous-intervals": enable,
    }}}}


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("sm", [90, 120])
@pytest.mark.parametrize("keys", [4096, 8192])
def test_partitioned_dot_ranges_follow_the_actual_visible_members(target, sm, keys):
    cc, ir = specialize(target, context_partials, inputs(keys))
    cfg = config(True)
    cfg["exits"] = {target: {"options": {"sm": sm, "calibration": f"sm{sm}"}}}
    with cc.derive(cfg) as c:
        stage = c.compile(ir, exit=target, through="block@formed", text=True)
        result, report = c.compile(ir, exit=target, explain=True)
    assert b"axes = array<i64: 0, 2, 1>" in stage
    groups = [e["details"] for e in report["events"] if e["action"] == "candidate"]
    chosen, = [g for g in groups if g["selected"] and g["candidate"].startswith("pair-")]
    terms = chosen["terms"]
    assert terms["partition_members"]["value"] == 512
    assert terms["sweep_bytes_per_owner"]["value"] <= 2 * 512 * (512 + 64) * 2
    src = json.loads(result)["source"]
    assert src.count(".dot(" if target == "triton" else ".mma(") >= 3


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("sm,budget", [(90, 232448), (120, 101376)])
@pytest.mark.parametrize("span", [64, 128, 512])
def test_score_reuse_must_fit_the_cross_pass_matrix_operand(target, sm, budget, span):
    cc, _ = specialize(target, context_partials, inputs(span=span))
    ir = I.canonical_ir(context_partials, span=span)
    cfg = config(True)
    cfg["nodes"]["block"]["decisions"] = {
        "levels/execution/block::ordered-owners": {"candidate": "pair-16x32"}}
    cfg["exits"] = {target: {"options": dict(
        sm=sm, calibration=f"sm{sm}", sm_count=132 if sm == 90 else 170, registers=65536,
        dynamic_shared_per_block=budget, allow_tma=True, index_bits=32, host_descriptor_abi=True)}}
    with cc.derive(cfg) as c:
        stage, trace = c.compile(ir, exit=target, through="block@normalized",
                                 text=True, explain=True)
        chosen, = [e["details"] for e in trace["events"]
                   if e["action"] == "candidate" and e["details"]["selected"]]
        # The second payload is used in the score only. The first is
        # also the RHS of the weighted update after the peak reduction.
        retained = (span + 32) * 512 * 2 <= budget
        assert (b"block.retain_dense_scores" in stage) == retained
        assert ("retained_score_words" in chosen["terms"]) == retained
        assert chosen["terms"]["sweep_bytes_per_owner"]["value"] == (
            (1 if retained else 2) * span * (512 + 64) * 2)
        if not retained:
            stale = stage.replace(b"block.owner_tile =", b"block.retain_dense_scores, block.owner_tile =")
            assert stale != stage
            with pytest.raises(I.CompilationError, match="retained reduction operands"):
                c.compile(stale, exit=target, after="block@normalized")


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("pitch,legal", [(512, True), (640, True), (511, False)])
def test_shared_payload_axis_uses_physical_stride_order(target, pitch, legal):
    cc, ir = specialize(target, context_partials, inputs())
    args = cc.configuration["exits"][target]["options"]["arguments"]
    # Logs use [batch, head, split]. Store the payload in physical
    # [batch, split, head, feature] order, possibly padded between heads.
    args[5]["strides"] = [16 * 64 * pitch, pitch, 64 * pitch, 1]
    cfg = {"exits": {target: {"options": {"arguments": args}}}}
    with cc.derive(cfg) as c:
        formed = c.compile(ir, exit=target, through="block@formed", text=True)
        assert (b"axes = array<i64: 0, 2, 1>" in formed) == legal
        if legal:
            code = json.loads(c.compile(ir, exit=target))["source"]
            assert (".dot(" if target == "triton" else ".mma(") in code


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("reason", ["alias", "overlap", "unbound", "tail", "switch"])
def test_partial_interval_or_unsafe_output_does_not_replay_the_full_grid(target, reason):
    cc, ir = specialize(target, context_partials, inputs(8191 if reason == "tail" else 8192))
    args = cc.configuration["exits"][target]["options"]["arguments"]
    if reason == "alias":
        args[4]["alias_group"] = args[2]["alias_group"]
    elif reason == "overlap":
        args[4]["strides"][0] = 1
    elif reason == "unbound":
        args[5]["alias_group"] = -1
    cfg = config(reason != "switch")
    cfg["exits"] = {target: {"options": {"arguments": args}}}
    with cc.derive(cfg) as c:
        stage = c.compile(ir, exit=target, through="block@formed", text=True)
    if reason in ("alias", "overlap", "unbound"):
        assert b"axes = array<i64: 0, 2, 1>" not in stage
    elif reason == "tail":
        assert b"arith.minsi" in stage or b"arith.maxsi" in stage
    else:
        assert b"to %c512 step %c1" in stage


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("length,payload,side,permuted", [
    (1024, 64, 16, False), (955, 64, 16, False),
    (1024, 512, 64, False), (1024, 512, 64, True),
])
def test_separate_offsets_and_both_payloads_on_device(target, length, payload, side, permuted):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile" if target == "cutile" else "triton")
    shapes = inputs(length, rows=32, payload=payload, side=side, batch=2)
    q, qr, k, kr = [torch.ones(s, device="cuda", dtype=torch.float16) for s in shapes[:4]]
    k[:, :512] = -0.5
    k[:, 512:] = 0.25
    kr[:, :512] = 0.25
    kr[:, 512:] = 0.5
    logs = torch.full(shapes[4], torch.nan, device="cuda")
    y = torch.full(shapes[5], torch.nan, dtype=k.dtype, device="cuda")
    if permuted:
        y = y.transpose(1, 2).contiguous().transpose(1, 2)
    scale = 0.125
    kernel = I.jit(context_partials, backend=target)
    kernel.prepare(q, qr, k, kr, scale, outputs=(logs, y)).execute()
    for i, start in enumerate((0, 512)):
        expected = k[:, start:start + 1, :].expand_as(y[:, :, i, :])
        peak = (k[:, start].float().sum(-1) + kr[:, start].float().sum(-1)) * scale
        oracle = peak / math.log(2) + math.log2(min(512, length - start))
        torch.testing.assert_close(logs[:, :, i], oracle[:, None].expand_as(logs[:, :, i]),
                                   rtol=0, atol=1e-5)
        torch.testing.assert_close(y[:, :, i, :], expected, rtol=0, atol=0)


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("tokens,full", [(1024, True), (1000, False)])
def test_direct_clipped_owner_uses_the_physical_member_bound(target, tokens, full):
    shapes = [(8, 32, 1, 128), (8, 8, tokens, 128), (8, 8, tokens, 128),
              (8, 32, 4), (8, 32, 4, 128), None]
    cc, ir = specialize(target, grouped_partials, shapes)
    with cc.derive({"exits": {target: {"options": {"sm": 90, "calibration": "sm90",
                    "sm_count": 132, "dynamic_shared_per_block": 232448,
                    "allow_tma": True, "host_descriptors": True}}}}) as c:
        realized = c.compile(ir, exit=target, through="block@realized", text=True)
    assert b"block.uniform_tokens" in realized
    assert (b"block.full_panels" in realized) == full


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("sm", [90, 120])
def test_retained_interval_cost_matches_the_published_planes(target, sm):
    q, kv = (8, 32, 1, 128), (8, 8, 8192, 128)
    cc, ir = specialize(target, grouped_partials,
                        [q, kv, kv, (8, 32, 32), (8, 32, 32, 128), None])
    options = dict(sm=sm, calibration=f"sm{sm}", sm_count=132 if sm == 90 else 170,
                   registers=65536, dynamic_shared_per_block=232448 if sm == 90 else 101376,
                   allow_tma=True, index_bits=32, host_descriptor_abi=True)
    with cc.derive({"exits": {target: {"options": options}}}) as c:
        program, trace = c.compile(ir, exit=target, explain=True)
    rows = [e["details"] for e in trace["events"] if e["action"] == "candidate"
            and e["details"]["candidate"].startswith("pair-4x")]
    expected = 2 * math.prod(kv) * 2
    assert rows and "pre_stage" not in json.loads(program)
    for r in rows:
        assert r["terms"]["shared_panel_read_bytes"]["value"] == expected
        assert r["terms"]["retained_score_words"]["value"] == 16 * 256
    assert [r["candidate"] for r in rows if r["selected"]] == ["pair-4x128"]


@pytest.mark.parametrize("sm,limit,asynchronous", [
    (90, 232448, True), (120, 101376, False), (90, 98304, False)
])
def test_unrolled_rectangles_require_room_for_all_promoted_inputs(sm, limit, asynchronous):
    q, kv = (8, 32, 1, 128), (8, 8, 1024, 128)
    cc, ir = specialize("cutile", grouped_partials,
                        [q, kv, kv, (8, 32, 4), (8, 32, 4, 128), None])
    options = dict(sm=sm, calibration=f"sm{sm}", sm_count=132, registers=65536,
                   dynamic_shared_per_block=limit, allow_tma=True, index_bits=32)
    with cc.derive({"exits": {"cutile": {"options": options}}}) as c:
        source = json.loads(c.compile(ir, exit="cutile"))["source"]
    assert "value_bounds" not in source and "ct.mma(" in source
    loads = [line for line in source.splitlines() if "ct.load(" in line]
    assert loads and all(f"allow_tma={asynchronous}" in line for line in loads)


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("tokens,span", [(8192, 256), (2048, 128), (2045, 128), (8192, 4096)])
def test_shifted_panel_length_controls_score_residency(target, tokens, span):
    parts = math.ceil(tokens / span)
    q = (8, 32, 1, 128)
    kv = (8, 8, tokens, 128)
    cc, _ = specialize(target, grouped_partials,
                       [q, kv, kv, (8, 32, parts), (8, 32, parts, 128), None])
    src = I.canonical_ir(grouped_partials, span=span)
    options = dict(sm=90, calibration="sm90", sm_count=132, registers=65536,
                   dynamic_shared_per_block=232448, index_bits=32, allow_tma=True,
                   l2_cache_bytes=50 << 20, host_descriptor_abi=True)
    with cc.derive({"exits": {target: {"options": options}}}) as c:
        normalized = c.compile(src, exit=target, through="block@normalized", text=True)
        package = json.loads(c.compile(src, exit=target))
    retained = tokens % span == 0 and span <= 256
    assert (b"block.retain_dense_scores" in normalized) == retained
    if retained:
        # Only the literal peak and weighted sum remain. Every member
        # panel issues one score product and one value product.
        assert "pre_stage" not in package
        code = package["source"]
        width = int(normalized.split(b"block.token_span = ")[1].split()[0])
        assert code.count(".dot(" if target == "triton" else ".mma(") == 2 * span // width
    else:
        assert b"block.retain_dense_scores" not in normalized
