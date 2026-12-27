"""Complete group folds keep row boundaries and maxNum exceptional values."""
import pytest
import intentdsl as I
from examples.reductions.ops import _row_peak, _row_sum


@I.kernel
def center_peak(x: I.In[I.f16, ("M", "N")], y: I.Out[I.f16, ("M", "N")]):
    a = I.cast(x[..., :], I.f32)
    peak = _row_peak(a)
    y[..., :] = I.cast(a - peak[..., None], I.f16)


@I.kernel
def center_sum(x: I.In[I.f16, ("M", "N")], y: I.Out[I.f16, ("M", "N")]):
    a = I.cast(x[..., :], I.f32)
    mass = _row_sum(a)
    y[..., :] = I.cast(a - mass[..., None], I.f16)


def compile_group(fn, rows, width):
    opts = dict(calibration="mlu370", clusters=4, cores=4, isa=372,
                nram_bytes=786432, sram_bytes=4194304, wram_bytes=1048576,
                arguments=[dict(shape=[rows, width], strides=[width, 1], alias_group=i)
                           for i in range(2)])
    with I.Compiler(configuration={"exits": {"bangc": {"options": opts}}}) as c:
        return c.compile(I.canonical_ir(fn), exit="bangc")


def test_complete_sum_collects_one_lane_per_row():
    src = compile_group(center_sum, 512, 1024)
    assert b"group_sum(" in src
    assert b"__bang_reduce_sum(scratch, scratch, members * 32)" in src
    assert b"32 * sizeof(float), members - 1" in src


@pytest.mark.parametrize("width", [1024, 4096, 8192])
def test_device_complete_groups(width):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    if not torch.mlu.is_available():
        pytest.skip("requires MLU")
    x = torch.full((512, width), -0.0, dtype=torch.float16)
    # The sum of each row is exact and different from its neighbours.
    x[:, -1] = torch.arange(512, dtype=x.dtype)
    x[0, -1] = torch.nan
    x[1, -1] = torch.nan
    x[1, 7] = 0.0
    x[2, 0] = -torch.inf
    x[3, 0] = torch.inf
    x[4] = torch.nan
    x[5, 31] = torch.inf
    x[5, 32] = -torch.inf
    # Exercise both signs of half subnormals as actual maxima, and NaNs
    # before, after and between competing extrema.
    x[6].fill_(-2.0**-14)
    x[6, 64] = 2.0**-24
    x[7].fill_(-2.0**-14)
    x[7, -1] = -2.0**-24
    x[8, 0] = x[8, 65] = torch.nan
    x[8, 33] = 32.0
    x[9].fill_(-0.)
    x[10].fill_(-0.)
    x[10, -1] = 0.
    device = x.to("mlu")
    summed = I.jit(center_sum, backend="bangc")(device).cpu()
    expected = (x.float() - x.float().sum(-1, keepdim=True)).half()
    torch.testing.assert_close(summed, expected, rtol=0, atol=0, equal_nan=True)
    peak = I.jit(center_peak, backend="bangc")(device).cpu()
    valid = torch.where(x.isnan(), -torch.inf, x.float())
    expected = (x.float() - valid.amax(-1, keepdim=True)).half()
    torch.testing.assert_close(peak, expected, rtol=0, atol=0, equal_nan=True)
    # -0 - (-0) = +0, but -0 - (+0) = -0.
    assert not peak[0, 0].signbit()
    assert peak[1, 0].signbit()
    assert not peak[9, 0].signbit()
    assert peak[10, 0].signbit()
