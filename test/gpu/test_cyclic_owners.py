"""Normalize modular offsets once per complete, aligned strip of owners."""
import json

import pytest
import intentdsl as I
from compiler_profiles import specialize
from examples.indexing.relations import roll_forward


@I.kernel
def adjacent_rows(x: I.In[I.f32, ("M", "N")], out: I.Out[I.f32, ("M", "N")]):
    for i in I.parallel(x.dim(0)):
        for j in I.parallel(x.dim(1)):
            out[i, j] = x[i, (j - 1024) % x.dim(1)] + x[i, j]


@I.kernel
def truncated_period(x: I.In[I.f16, ("N",)], out: I.Out[I.f16, ("N",)]):
    for i in I.parallel(x.dim(0)):
        out[i] = x[(i + 1024) % 5009]


def plan(target, shape, fn=roll_forward, **constants):
    cc, _ = specialize(target, fn, [shape, shape])
    src = I.canonical_ir(fn, **constants)
    ir = cc.compile(src, exit=target, through="block@realized", text=True)
    return json.loads(cc.compile(ir, exit=target, after="block@realized"))


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("size", [65536, 262144])
@pytest.mark.parametrize("shift", [4096, -4096, 262144 + 4096, -262144 - 4096])
def test_whole_translated_strips_use_scalar_tile_indices(target, size, shift):
    pkg = plan(target, (size,), shift=shift)
    lanes = pkg["rows"][0]["rows"]
    assert 4096 % lanes == 0 and lanes == (512 if size == 65536 else 2048)
    source = pkg["source"]
    if target == "cutile":
        assert "ct.load(" in source and "ct.store(" in source and "ct.gather(" not in source
    else:
        assert "tl.load(" in source and "tl.where(" not in source


@pytest.mark.parametrize("fn,length,params", [
    (roll_forward, 65536, dict(shift=513)),
    (roll_forward, 65533, dict(shift=4096)),
    (truncated_period, 65536, {}),
])
def test_wrap_inside_a_tile_needs_lane_coordinates(fn, length, params):
    pkg = plan("cutile", (length,), fn, **params)
    assert "ct.gather(" in pkg["source"]


def test_non_power_of_two_row_period_preserves_outer_indices():
    result = plan("cutile", (32, 3072), adjacent_rows)
    assert result["rows"][0]["rows"] == 1024
    assert result["source"].count("ct.load(") == 2


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_device_row_boundaries_and_both_shift_directions(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    fn = I.jit(roll_forward, backend=target)
    for n, shift in [(262144, 4096), (65536, -4096), (65536, -68608),
                     (65533, 4096), (65536, -513)]:
        x = torch.randn(n, device="cuda", dtype=torch.float16)
        torch.testing.assert_close(fn(x, shift), torch.roll(x, -shift), atol=0, rtol=0)
    x = (torch.arange(32 * 3072, device="cuda") % 99991).float().reshape(32, 3072)
    out = I.jit(adjacent_rows, backend=target)(x)
    torch.testing.assert_close(out, x.roll(1024, 1) + x, atol=0, rtol=0)
