"""Indirect row reads feed an ordered tensor state without reordering time."""
import os
import shutil

import numpy as np
import pytest

import intentdsl as I
from compiler_profiles import specialize
from examples.linalg.batches import _spmm, csr_spmm


@I.kernel
def affine_walk(
    starts: I.In[I.i32, ("B",)], stops: I.In[I.i32, ("B",)],
    bank: I.In[I.f32, ("N", "D")], output: I.Out[I.f32, ("B", "D")],
):
    for row in I.parallel(starts.dim(0)):
        state = I.full((bank.dim(1),), 1., dtype=I.f32)
        for t in I.ordered(I.cast(starts[row], I.index), I.cast(stops[row], I.index)):
            state = bank[t, :] - state * 0.5
        output[row, :] = state


@pytest.mark.parametrize("target", ["mojo", "rvv"])
@pytest.mark.parametrize("case", ["direct", "strided", "alias", "strict"])
def test_only_terminal_disjoint_members_keep_the_ordered_tensor(target, case):
    cc, ir = specialize(target, _spmm, [(13,), (107,), (107,), (32, 64), (12, 64)])
    options = cc.configuration["exits"][target]["options"]
    if case == "alias":
        options["arguments"][4]["alias_group"] = 3
    elif case == "strict":
        options["fpmath_mode"] = "strict"
    elif case == "strided":
        options["arguments"][3]["strides"] = [1, 32]
    with cc.derive({"exits": {target: {"options": options}}}) as c:
        formed = c.compile(ir, exit=target, through="cpu@formed", text=True)
        actual = case in ("direct", "strided")
        assert (b"cpu.slice_read" in formed) == actual
        if actual:
            assert b"kir.sequential_state" in formed
            assert b"kir.permutable_reduction" not in formed
            assert b"kir.reassociate" not in formed
            assert b":64 = scf.for" not in formed
        assert c.compile(formed, exit=target, after="cpu@formed")


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("width,strided", [(128, False), (33, True), (7, False)])
def test_ordered_sparse_and_affine_updates(width, strided):
    offsets = np.array([0, 3, 3, 4, 7], "i")
    ids = np.array([2, -1, 2, 4, 0, 0, 0], "i")
    scale = np.array([1., -3., 2., .5, 1.e20, -1.e20, 1.], "f")
    data = np.arange(7 * width, dtype="f").reshape(7, width) % 17
    if strided:
        data = data.T.copy().T
    got = I.jit(csr_spmm, backend="mojo")(offsets, ids, scale, data)
    expected = np.zeros((4, width), "f")
    for i in range(4):
        for j in range(offsets[i], offsets[i + 1]):
            expected[i] += data[ids[j]] * scale[j]
    np.testing.assert_array_equal(got, expected)
    starts, stops = offsets[:-1].copy(), offsets[1:].copy()
    cc, ir = specialize("mojo", affine_walk, [(4,), (4,), data.shape, expected.shape])
    assert b"cpu.slice_read" in cc.compile(ir, exit="mojo", through="cpu@formed", text=True)
    result = I.jit(affine_walk, backend="mojo")(starts, stops, data)
    expected.fill(1.)
    for i in range(4):
        for j in range(starts[i], stops[i]):
            expected[i] = data[j] - expected[i] * .5
    np.testing.assert_array_equal(result, expected)
