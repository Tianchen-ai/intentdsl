"""Complete leading owner groups have uniform trailing coordinates."""

import json

import intentdsl as I
import pytest

from compiler_profiles import profile, specialize
from examples.linalg.ops import lower_triangular_solve


def lower(kernel, *, sm=90, count=4096, **hints):
    shapes = [(count, 16, 16), (count, 16)]
    dims = dict(B=count, N=16, Element="f32")
    cc, _ = specialize("cutile", kernel, shapes)
    cfg = profile("cutile", sm)
    cfg.setdefault("nodes", {}).setdefault("block", {})["optimizations"] = {
        "levels/execution/block::group-reads": False
    }
    cfg["exits"]["cutile"]["options"].update(hints)
    ir = I.canonical_ir(kernel, dimensions=dims)
    with cc.derive(cfg) as c:
        return json.loads(c.compile_runtime(ir, exit="cutile")[0])["source"]


@pytest.mark.parametrize("sm", [90, 120])
def test_complete_owner_loads_at_scalar_trailing_coordinates(sm):
    source = lower(lower_triangular_solve, sm=sm)
    assert source.count("ct.load(") == 4 and source.count("ct.store(") == 1
    assert "ct.gather(" not in source and "ct.scatter(" not in source
    assert "ct.truediv(" in source and "ct.RoundingMode.RN" in source
    assert "ct.gather(" in lower(lower_triangular_solve, sm=sm, contiguous_owner_rows=False)
    assert "ct.gather(" in lower(lower_triangular_solve, sm=sm, count=4095)


@pytest.mark.parametrize("count", [4096, 4095])
def test_in_place_triangular_order_matches_the_unpacked_control(count):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile")
    matrix = torch.randn((count, 16, 16), device="cuda") * .125
    matrix.diagonal(dim1=1, dim2=2).fill_(2)
    x = torch.randn((count, 16), device="cuda")
    expected = x.clone()
    for r in range(16):
        for c in range(r):
            expected[:, r] = expected[:, r] - matrix[:, r, c] * expected[:, c]
        expected[:, r] = expected[:, r] / matrix[:, r, r]
    for enabled in (False, True):
        y = x.clone()
        cfg = {"exits": {"cutile": {"options": {"contiguous_owner_rows": enabled}}}}
        cfg["nodes"] = {"block": {"optimizations": {
            "levels/execution/block::group-reads": False
        }}}
        I.jit(lower_triangular_solve, backend="cutile", configuration=cfg)(matrix, y)
        torch.testing.assert_close(y, expected, rtol=0, atol=0)
