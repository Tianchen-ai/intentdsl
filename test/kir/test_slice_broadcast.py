"""Reject provably incompatible broadcasts without inventing slice lengths."""
import pytest

import intentdsl as I
from compiler_profiles import specialize


@I.kernel
def suffix_dot(a: I.In[I.f32, (7,)], b: I.In[I.f32, (10, 2)], y: I.Out[I.f32, (6, 2)]):
    # The first step is a valid singleton broadcast. Subsequent ones are not.
    for i in I.ordered(5, -1, -1):
        x = a[i + 1:, None]
        y[i, :] = I.sum(x * b[i + 1:, :], axis=0)


@I.kernel
def aligned_suffix(a: I.In[I.f32, (7,)], b: I.In[I.f32, (10, 2)], y: I.Out[I.f32, (6, 2)]):
    for i in I.ordered(5, -1, -1):
        x = a[i + 1:, None]
        y[i, :] = I.sum(x * b[i + 1:-3, :], axis=0)


@I.kernel
def guarded_suffix(a: I.In[I.f32, (7,)], b: I.In[I.f32, (10, 2)], y: I.Out[I.f32, (6, 2)]):
    for i in I.ordered(6):
        if i == 5:
            y[i, :] = I.sum(a[i + 1:, None] * b[i + 1:, :], axis=0)
        else:
            y[i, :] = b[i, :]


@I.kernel
def mismatched_strides(a: I.In[I.f32, (7,)], b: I.In[I.f32, (10, 2)], y: I.Out[I.f32, (2,)]):
    y[:] = I.sum(a[::2, None] * b[::2, :], axis=0)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
@pytest.mark.parametrize("kernel, shape, error", [
    (suffix_dot, (6, 2), "axis 0: extents 6 and 9"),
    (aligned_suffix, (6, 2), None),
    (guarded_suffix, (6, 2), None),
    (mismatched_strides, (2,), "axis 0: extents 4 and 5"),
])
def test_compatible_lengths_must_hold_at_reachable_coordinates(backend, kernel, shape, error):
    compiler, ir = specialize(backend, kernel, [(7,), (10, 2), shape])
    with compiler:
        if error:
            with pytest.raises(I.CompilationError, match="incompatible slice broadcast on " + error):
                compiler.compile(ir, exit=backend, through="block@panels", text=True)
        else:
            compiler.compile(ir, exit=backend, through="block@panels", text=True)
