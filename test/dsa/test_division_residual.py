"""Exact intermediates for the BANG C row-divisor certificate."""

import json

import numpy as np
import pytest

import intentdsl as I
from compiler_profiles import specialize


@I.kernel
def divide_rows(x: I.In[I.f32, ("M", "N")], den: I.In[I.f32, ("M",)],
                out: I.Out[I.f32, ("M", "N")]):
    for i in I.parallel(x.dim(0)):
        out[i, :] = x[i, :] / den[i]


def test_scalar_divisor_split_needs_no_fused_rounding():
    # Include a pair for which multiplying two 13-bit tails rounded
    # before addition changes the residual. Exercise carry into 2.0 too.
    rng = np.random.default_rng(741)
    ab = rng.integers(0x3f800000, 0x40000000, (2, 65536), dtype=np.uint32)
    ab[:, 0] = [0x3fb6c8b0, 0x3fe0b3a9]
    ab[1, 1:5] = [0x3ffff800, 0x3fffffff, 0x3f800800, 0x3f800801]
    a, b = ab.view(np.float32)
    a[::3] = -a[::3]
    y = np.float32(1) / b
    q = a * y
    mask = np.uint32(0xfffff000)
    qh = (q.view(np.uint32) & mask).view(np.float32)
    bh = ((b.view(np.uint32) + np.uint32(0x800)) & mask).view(np.float32)
    ql, bl = q - qh, b - bh
    exact = q.astype(np.float64) * b - a
    residual = -a
    partial = residual.astype(np.float64)
    for i, (left, right) in enumerate(((qh, bh), (ql, bh), (qh, bl), (ql, bl))):
        product = left * right
        np.testing.assert_array_equal(product, left.astype(np.float64) * right)
        residual = residual + product
        partial = partial + product
        if i < 3:
            np.testing.assert_array_equal(residual, partial)
    np.testing.assert_array_equal(residual, exact.astype(np.float32))
    lo = q - residual * (y * np.float32(1 - 2**-21))
    hi = q - residual * (y * np.float32(1 + 2**-21))
    certified = lo == hi
    assert certified.any()
    np.testing.assert_array_equal(lo[certified], (a / b)[certified])


def test_scalar_division_uses_the_certified_path():
    cc, ir = specialize("bangc", divide_rows, [(64, 2048), (64,), (64, 2048)])
    src = json.loads(cc.compile(ir, exit="bangc"))["source"]
    assert "divisor_high_12(" in src and "certified_div_rn(" in src
    assert "0xffffe000U" not in src


@pytest.mark.parametrize("width", [2048, 2051])
def test_row_division_matches_ieee_bits_on_device(width):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    if not torch.mlu.is_available():
        pytest.skip("requires a physical MLU")
    rng = np.random.default_rng(172)
    a = rng.integers(0x3f800000, 0x40000000, (64, width), dtype=np.uint32)
    a[::2, ::3] |= np.uint32(0x80000000)
    a[0, 0] = 0x3fb6c8b0
    d = rng.integers(0x3f800000, 0x40000000, 64, dtype=np.uint32)
    d[:8] = [0x3fe0b3a9, 0x3ffff800, 0x3fffffff, 0x3f800800,
             0xbf800800, 0x20000800, 0x5fffffff, 0x40000000]
    a = a.view(np.float32)
    d = d.view(np.float32)
    a[:, 1:9] = [0., -0., 2.**-76, 2.**-77, 2.**-126, -(2.**-149), np.inf, np.nan]
    d[-6:] = [0., -0., np.inf, -np.inf, np.nan, 2.**-149]
    with np.errstate(all="ignore"):
        ref = a / d[:, None]
    vals = torch.from_numpy(a).to("mlu")
    divisors = torch.from_numpy(d).to("mlu")
    result = I.jit(divide_rows, backend="bangc")(vals, divisors).cpu().numpy()
    valid = ~np.isnan(ref)
    np.testing.assert_array_equal(np.isnan(result), ~valid)
    np.testing.assert_array_equal(result.view(np.uint32)[valid], ref.view(np.uint32)[valid])
