"""Scalar libm and native SIMD must use the same typed lane semantics."""
import os
import shutil

import pytest

import intentdsl as I


@I.kernel
def nonlinear_maps(x: I.In[I.f32, ("M", "N")], y: I.In[I.f32, ("M", "N")],
                   a: I.Out[I.f32, ("M", "N")], b: I.Out[I.f32, ("M", "N")],
                   c: I.Out[I.f32, ("M", "N")], d: I.Out[I.f32, ("M", "N")]):
    for row in I.parallel(x.dim(0)):
        v = x[row, :]
        a[row, :] = I.tanh(v)
        b[row, :] = I.expm1(v)
        c[row, :] = I.atan2(v, y[row, :])
        d[row, :] = I.copysign(v, y[row, :])


def test_scalar_and_vector_libm():
    torch = pytest.importorskip("torch")
    if not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    x = torch.linspace(-4, 4, 3 * 131).reshape(3, -1)
    x[:, 1:7] = torch.tensor([float("inf"), -float("inf"), float("nan"), -0.0, 0.0, 1.e-12])
    y = torch.cos(7 * x.nan_to_num(0., 1., -1.))
    got = I.jit(nonlinear_maps, backend="mojo")(x, y)
    refs = torch.tanh(x), torch.expm1(x), torch.atan2(x, y), torch.copysign(x, y)
    for observed, expected in zip(got, refs, strict=True):
        torch.testing.assert_close(observed, expected, atol=5.e-7, rtol=1.e-6, equal_nan=True)
        zeros = expected == 0
        assert torch.equal(observed[zeros].signbit(), expected[zeros].signbit())


@pytest.mark.parametrize("width", (2047, 2048, 2097, 4097, 1048576))
def test_dense_dot_rounding_and_fringe(width):
    import examples

    torch = pytest.importorskip("torch")
    if not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    rng = torch.Generator().manual_seed(0)
    x, y = (torch.randn(width, generator=rng) for _ in range(2))
    got = I.jit(examples.vector_dot, backend="mojo")(x, y)
    direct = (x.double() * y.double()).sum().float().reshape(1)
    torch.testing.assert_close(got, direct, atol=.002, rtol=.00001)
