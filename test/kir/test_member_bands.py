"""Causal interval proofs, edge masks and independently disabled traversal."""

import json

import intentdsl as I
import pytest
from examples.attention import online_window_attention
from test_interval_folds import profile
from test_segmented_programs import specialize


def setup_band(target, width, *, sm=90):
    dims = [(2, 32, 4096, 128), (2, 8, 4096, 128), (2, 8, 4096, 128),
            (2, 32, 4096, 128), None]
    cc, _ = specialize(target, online_window_attention, dims)
    cfg = profile(target, sm)
    cfg["exits"][target]["options"]["segment_width"] = 128 if sm == 90 else 64
    return cc.derive(cfg), I.canonical_ir(online_window_attention, window=width)


BOUND = "levels/execution/block::bound-segments"


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("width", [31, 257, 1024])
def test_exact_edge_and_interior_segments(target, width):
    cc, ir = setup_band(target, width)
    opts = dict(exit=target, through="block@segments", text=True)
    with cc:
        stage = cc.compile(ir, **opts)
        source = json.loads(cc.compile_runtime(ir, exit=target)[0])["source"]
        with cc.derive({"nodes": {"block": {"optimizations": {BOUND: False}}}}) as plain:
            control = plain.compile(ir, **opts)
    for code in (stage, control):
        assert b"block.joint_moment" in code
        assert b"block.owner_tile = 128" in code and b"block.token_span = 128" in code
    assert f"block.member_band = {width} ".encode() in stage
    assert b"block.member_band" not in control and b"block.prefix_bound" not in control
    assert (b"block.prefix_split" in stage) == (width >= 128)
    assert stage.count(b"block.runtime_range") == (2 if width >= 128 else 1)
    assert source.count(".dot(" if target == "triton" else ".mma(") >= 2
    if target == "cutile":
        assert "ct.gather(" not in source and "ct.scatter(" not in source
        assert "ct.load(" in source and "ct.store(" in source


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_one_owner_spanning_multiple_member_tiles_retains_both_masked_loops(target):
    cc, ir = setup_band(target, 1024, sm=120)
    with cc:
        stage = cc.compile(ir, exit=target, through="block@segments", text=True)
    assert b"block.owner_tile = 128" in stage and b"block.token_span = 64" in stage
    assert b"block.prefix_split" in stage and stage.count(b"block.runtime_range") == 3


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_inclusive_integer_lower_end_adds_one_member(target):
    cc, ir = setup_band(target, 255)
    before, marker, after = ir.partition(b'"kir.region_fold"')
    widened = after.replace(b'opcode = "gt"', b'opcode = "ge"', 1)
    assert marker and widened != after
    with cc:
        stage = cc.compile(before + marker + widened, exit=target, through="block@segments", text=True)
    assert b"block.member_band = 256 " in stage


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("reason", ["union", "wrong_offset", "nonidentity", "strict"])
def test_lower_bound_requires_both_a_coordinate_and_a_record_proof(target, reason):
    cc, ir = setup_band(target, 257)
    before, marker, after = ir.partition(b'"kir.region_fold"')
    if reason == "union":
        changed = after.replace(b'opcode = "bit_and"', b'opcode = "bit_or"', 1)
    elif reason == "wrong_offset":
        changed = after.replace(b'opcode = "sub"', b'opcode = "add"', 1)
    elif reason == "nonidentity":
        # Keep exactly the same mask, but publish a nonzero center when empty.
        changed = after.replace(b'value = 0.0 : f32', b'value = 1.0 : f32', 1)
    else:
        changed = after
    assert changed != after or reason == "strict"
    cfg = {"exits": {target: {"options": {"fpmath_mode": "strict"}}}} if reason == "strict" else {}
    with cc, cc.derive(cfg) as c:
        stage = c.compile(before + marker + changed, exit=target, through="block@segments", text=True)
    assert b"block.member_band" not in stage
    if reason == "nonidentity":
        assert b"block.tile_program" in stage and b"block.prefix_bound" not in stage


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("window,keys", [(1, 197), (63, 531), (129, 531), (256, 517), (1024, 517)])
def test_mixed_edges_and_rows_past_the_key_domain(target, window, keys):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile" if target == "cutile" else "triton")
    rng = torch.Generator().manual_seed(248)
    rows = 517

    def panel(h, n, d):
        return (torch.randn(2, h, n, d, generator=rng) / 4).to("cuda", torch.float16)

    q, k, v = panel(4, rows, 64), panel(2, keys, 64), panel(2, keys, 32)
    scores = q.double() @ k.double().repeat_interleave(2, 1).mT * .125
    age = torch.arange(rows, device=q.device)[:, None] - torch.arange(keys, device=q.device)
    score = scores.masked_fill((age < 0) | (age >= window), -torch.inf)
    expected = score.softmax(-1).nan_to_num() @ v.double().repeat_interleave(2, 1)
    for bounded in ((False, True) if window == 129 else (True,)):
        cfg = {"nodes": {"block": {"optimizations": {BOUND: bounded}}}}
        y = torch.full((2, 4, rows, 32), torch.nan, dtype=q.dtype, device=q.device)
        I.jit(online_window_attention, backend=target, configuration=cfg).prepare(
            q, k, v, .125, window, outputs=(y,),
        ).execute()
        torch.testing.assert_close(y, expected.half(), atol=.001, rtol=.003)
