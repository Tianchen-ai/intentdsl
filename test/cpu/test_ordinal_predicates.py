"""Quantified ordinal tests and reads that cannot be reduced to endpoints."""
import os
import shutil

import pytest

import intentdsl as I
from examples.reductions.compositions import row_boolean_reduction
from rvv_support import vector_options


@I.kernel
def boundaries(x: I.In[I.i32, ("M", "N")], y: I.Out[I.i32, ("M",)]):
    for i in I.parallel(x.dim(0)):
        a = I.indices(I.domain(2, x.dim(1)))
        one = I.any(a == i, axis=0)
        two = I.all(a != i, axis=0)
        three = I.any(a > i, axis=0)
        four = I.all(i <= a, axis=0)
        five = I.all(a == i, axis=0)
        six = I.any(i != a, axis=0)
        y[i] = (I.cast(one, I.i32) + 2 * I.cast(two, I.i32) + 4 * I.cast(three, I.i32)
                + 8 * I.cast(four, I.i32) + 16 * I.cast(five, I.i32) + 32 * I.cast(six, I.i32))


@I.kernel
def irregular(x: I.In[I.i32, ("M", "N")], y: I.Out[I.i32, ("M",)]):
    for i in I.parallel(x.dim(0)):
        indices = I.indices(I.domain(0, x.dim(1)))
        y[i] = I.cast(I.any((indices % 5) == i, axis=0), I.i32)


@pytest.mark.parametrize("fn", [row_boolean_reduction, boundaries, irregular])
@pytest.mark.parametrize("backend", ["mojo", "rvv"])
def test_exact_ordinal_folds_only(fn, backend):
    opts = vector_options() if backend == "rvv" else dict(
        workers=1, vector_bits=256, vector_registers=16, calibration="x86-1c")
    opts["arguments"] = [dict(shape=[8192, 4093], strides=[4093, 1], alias_group=0),
                         dict(shape=[8192], strides=[1], alias_group=1)]
    with I.Compiler(configuration={"exits": {backend: {"options": opts}}}) as cc:
        ir = cc.compile(I.canonical_ir(fn), exit=backend, through="cpu@buffers", text=True)
    assert (b"scf.for" in ir) == (fn is irregular)


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("n", [2, 3, 7, 64])
def test_empty_singleton_interior_and_endpoints(n):
    import numpy as np

    inputs = np.zeros((73, n), dtype=np.int32)
    result = I.jit(boundaries, backend="mojo")(inputs)
    expected = []
    for i in range(len(inputs)):
        a = range(2, n)
        tests = [any(j == i for j in a), all(j != i for j in a),
                 any(j > i for j in a), all(i <= j for j in a),
                 all(j == i for j in a), any(i != j for j in a)]
        expected.append(sum(1 << b for b, flag in enumerate(tests) if flag))
    np.testing.assert_array_equal(result, expected)
