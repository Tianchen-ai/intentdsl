"""Permutation, identity and target bounds for independent extrema packets."""
import os
import shutil

import numpy as np
import pytest

import intentdsl as I
from compiler_profiles import specialize
from examples.reductions.ops import softmax_reciprocal


@I.kernel
def upper(x: I.In[I.f32, ("R", "N")], out: I.Out[I.f32, ("R",)]):
    for i in I.parallel(x.dim(0)):
        out[i] = I.reduce(x[i, :], axis=0, combine=I.max_num, init=-I.inf)


@I.kernel
def lower(x: I.In[I.f32, ("R", "N")], out: I.Out[I.f32, ("R",)]):
    for i in I.parallel(x.dim(0)):
        out[i] = I.reduce(x[i, :], axis=0, combine=I.min_num, init=I.inf)


@I.kernel
def clipped(x: I.In[I.f32, ("R", "N")], out: I.Out[I.f32, ("R",)]):
    for i in I.parallel(x.dim(0)):
        out[i] = I.reduce(x[i, :], axis=0, combine=I.max_num, init=I.f32(0))


def lower_ir(fn, n=8192, change="", regs=32):
    cc, src = specialize("mojo", fn, [(17, n), (17, n) if fn is softmax_reciprocal else (17,)])
    opts = dict(vector_bits=512, vector_registers=regs, workers=8, calibration="x86",
                partial_extrema=change != "disabled")
    with cc.derive({"exits": {"mojo": {"options": opts}}}) as c:
        if change == "strict":
            src = src.replace(b"kir.structured", b"kir.structured, kir.strict_numerics")
            assert b"kir.strict_numerics" in src
        buf = c.compile(src, exit="mojo", through="cpu@buffers", text=True)
        if change in ("ordered", "reassociate"):
            target = b"kir.sequential_state, " if change == "ordered" else b""
            modified = buf.replace(b"kir.permutable_reduction, ", target)
            assert modified != buf
            buf = modified
        ir = c.compile(buf, exit="mojo", after="cpu@buffers", through="cpu@vectorized", text=True)
        if not change:
            assert c.compile(ir, exit="mojo", after="cpu@vectorized")
        return ir


@pytest.mark.parametrize("fn,kind,pred", [
    (upper, "maximum", "ogt"), (lower, "minimum", "olt"),
    (softmax_reciprocal, "maximum", "ogt"),
])
@pytest.mark.parametrize("n", [8192, 8199])
def test_extrema_numeric_carry(fn, kind, pred, n):
    ir = lower_ir(fn, n)
    assert b"cpu.extrema_partials = 4 " in ir
    assert f'exits/mojo::{kind}-tree'.encode() in ir
    assert ir.count(f"arith.cmpf {pred}".encode()) >= 7
    if n % 16:
        assert b"cpu.scalar_tail" in ir


@pytest.mark.parametrize("fn", [upper, lower])
@pytest.mark.parametrize("change", ["strict", "ordered", "reassociate", "disabled"])
def test_permutation_and_numerical_boundaries(fn, change):
    assert b"cpu.extrema_partials" not in lower_ir(fn, change=change)


def test_registers_and_seed_limit_the_number_of_carries():
    assert b"cpu.extrema_partials" not in lower_ir(clipped)
    assert b"cpu.extrema_partials" not in lower_ir(upper, regs=4)
    assert b"cpu.extrema_partials = 2 " in lower_ir(upper, regs=8)
    assert b"cpu.extrema_partials" not in lower_ir(upper, n=51)


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("fn,op,seed", [(upper, np.fmax, -np.inf), (lower, np.fmin, np.inf)])
def test_nonfinite_rows_and_scalar_tail(fn, op, seed, enabled):
    x = np.random.default_rng(9).standard_normal((9, 8199), dtype=np.float32)
    x[0] = np.nan
    x[1] = seed
    x[2, ::3] = np.nan
    x[3, -1] = -seed
    x[4, -1] = np.nan
    x[5] = -0.0
    x[6, :-1] = np.nan
    x[7, 2048:4096] = np.nan
    x[8] = 0.0
    cfg = {"exits": {"mojo": {"options": {"partial_extrema": enabled}}}}
    actual = I.jit(fn, backend="mojo", configuration=cfg)(x)
    expected = op.reduce(x, axis=1, initial=seed)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(np.signbit(actual[[5, 8]]), [True, False])
