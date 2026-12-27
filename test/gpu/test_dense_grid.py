"""A dense launch may change panel visitation, never coverage or arithmetic."""

import json

import intentdsl as I
import pytest

from compiler_profiles import profile, specialize
from examples.linalg.ops import gemm


def controls(group):
    return {"nodes": {"block": {"optimizations": {
        "levels/execution/block::group-matrix-rows": group
    }}}}


def lower(target, sm, group, *, m=8192, n=11008, k=4096, l2=None):
    cc, ir = specialize(target, gemm, [(m, k), (k, n), (m, n)])
    cfg = profile(target, sm)
    cfg["exits"][target]["options"]["l2_cache_bytes"] = (
        (50 if sm == 90 else 96) << 20 if l2 is None else l2
    )
    cfg.update(controls(group))
    with cc.derive(cfg) as c:
        return json.loads(c.compile_runtime(ir, exit=target)[0])


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("sm", [90, 120])
def test_permuting_the_grid_keeps_the_same_panel_contract(target, sm):
    new, old = (lower(target, sm, x) for x in (True, False))
    assert new["grid"] == old["grid"]
    assert new["rows"] == old["rows"]
    assert ">>" in new["source"] and ">>" not in old["source"]
    for inst in ("ct.load(", "ct.store(", "ct.mma(", "tl.dot(", "tl.make_tensor_descriptor("):
        assert new["source"].count(inst) == old["source"].count(inst)


@pytest.mark.parametrize("options", [dict(l2=0), dict(l2=1<<30), dict(m=128), dict(m=128*17)])
def test_small_or_indivisible_grids_stay_unchanged(options):
    for target in ("triton", "cutile"):
        assert lower(target, 90, True, **options)["source"] == lower(target, 90, False, **options)["source"]


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_partial_row_tile_uses_the_same_group_for_reads_and_publication(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    m, n, k = 4095, 8704, 4096
    x = (torch.arange(m, device="cuda") % 7 - 3).half()
    y = (torch.arange(n, device="cuda") % 5 - 2).half()
    a = x[:, None].expand(m, k).contiguous()
    b = y[None, :].expand(k, n).contiguous()
    expected = (x[:, None] * y[None, :]) * k
    for group in (False, True):
        output = torch.full_like(expected, torch.nan)
        call = I.jit(gemm, backend=target, configuration=controls(group)).prepare(a, b, outputs=(output,))
        call.execute()
        torch.testing.assert_close(output, expected, atol=0, rtol=0)
