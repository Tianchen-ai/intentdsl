"""One strided row sweep per segmented matrix worker."""

import json
import re
from math import ceil

import intentdsl as I
import pytest

from compiler_profiles import profile, specialize
from examples.linalg.ops import _expert_projection, ragged_gemm


def compile_case(target, sm, routed, *, workers=True, damage=False, count=8192, cols=14336):
    groups, depth = 8, 4096
    if routed:
        shapes = [(count // 2, depth), (groups + 1,), (count,), (groups, cols, depth),
                  (count // 2, 2, cols)]
        cc, _ = specialize(target, _expert_projection, shapes)
        ir = I.canonical_ir(_expert_projection, dimensions=dict(
            T=count // 2, K=depth, E=groups, E1=groups + 1, R=count, Choices=2, N=cols
        ))
    else:
        cc, ir = specialize(target, ragged_gemm,
                            [(count, depth), (groups + 1,), (groups, depth, cols), (count, cols)])
    cfg = profile(target, sm)
    cfg["nodes"] = {"block": {"optimizations": {
        "levels/execution/block::segment-row-workers": workers
    }}}
    with cc.derive(cfg) as c:
        stage = c.compile(ir, exit=target, through=target + "@callable", text=True)
        if damage:
            bad = re.sub(rb"block.row_workers = [0-9]+ : i64", b"block.row_workers = 1 : i64", stage)
            assert bad != stage
            with pytest.raises(I.CompilationError, match="segmented matrix worker stride"):
                c.compile(bad, exit=target, after=target + "@callable")
        package, report = c.compile(ir, exit=target, explain=True)
    selected, = [e["details"] for e in report["events"]
                 if e["action"] == "candidate" and e["details"]["selected"]]
    return stage, json.loads(package), selected


@pytest.mark.parametrize("target", ["cutile", "triton"])
@pytest.mark.parametrize("sm", [90, 120])
@pytest.mark.parametrize("routed", [True, False])
def test_row_workers_and_bounds_have_matched_launches(target, sm, routed):
    stage, native, selected = compile_case(target, sm, routed, damage=True)
    control, old, _ = compile_case(target, sm, routed, workers=False)
    assert b"block.row_sweep" in stage and b"block.row_sweep" not in control
    x, y, z = old["grid"]
    assert native["grid"] == [ceil(x / z), y, z]
    assert native["rows"] == old["rows"]
    assert "static_range(" not in native["source"]
    if routed:
        costs = selected["terms"]
        assert costs["launched_tiles"]["value"] == ceil(x / z) * y * z
        assert costs["active_tile_upper_bound"]["value"] == x * y * z


@pytest.mark.parametrize("target", ["cutile", "triton"])
@pytest.mark.parametrize("count,cols", [(256, 128), (8192, 4096)])
def test_short_sweeps_keep_all_existing_parallelism(target, count, cols):
    stage, native, _ = compile_case(target, 120, False, count=count, cols=cols)
    assert b"block.row_workers" not in stage


@pytest.mark.parametrize("target,routed,tile,count,grid_rows", [
    (target, routed, "64x128x64", 4096, 16)
    for target in ("cutile", "triton") for routed in (True, False)
] + [
    # At 32 column tiles the eight-worker sweep cannot fill two waves
    # on SM120. Keep all row tiles in that case, then test a full sweep.
    ("triton", True, "128x128x32", 4096, 32),
    ("triton", True, "128x128x32", 8192, 16),
])
def test_empty_skewed_and_incomplete_segments(target, routed, tile, count, grid_rows):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if tile == "128x128x32" and torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires SM120 register-fed indexed panels")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    rng = torch.Generator().manual_seed(196)

    def sample(*shape):
        return (torch.randint(-2, 3, shape, generator=rng) / 8).to("cuda", torch.float16)

    depth, cols = 64, 4096
    edges = (0, 0, 19, count - 3, count)
    ends = torch.tensor(edges, dtype=torch.int32, device="cuda")
    x = sample(count // 2 if routed else count, depth)
    weights = sample(4, cols, depth)
    out = x.new_full((count // 2, 2, cols) if routed else (count, cols), -99)
    ref = out.reshape(count, cols).clone()
    order = torch.randperm(count, generator=rng).to("cuda", torch.int32)
    order[13] = -1
    order[-1] = count + 1
    for group, (lo, hi) in enumerate(zip(edges, edges[1:])):
        rows = order[lo:hi].long() if routed else torch.arange(lo, hi, device="cuda")
        rows = rows[(rows >= 0) & (rows < count)]
        if rows.numel():
            source = x[rows // 2 if routed else rows]
            ref[rows] = (source.double() @ weights[group].double().mT).half()
    config = {"nodes": {"block": {"decisions": {
        "levels/execution/block::contraction": {"candidate": tile}
    }}}}
    fn = I.jit(_expert_projection if routed else ragged_gemm, backend=target, configuration=config)
    if routed:
        call = fn.prepare(x, ends, order, weights, outputs=(out,))
    else:
        call = fn.prepare(x, ends, weights.transpose(1, 2).contiguous(), outputs=(out,))
    assert list(call.artifact.data["grid"]) == [grid_rows, 32, 4]
    call.execute()
    torch.testing.assert_close(out, ref.reshape_as(out), rtol=0, atol=0)
