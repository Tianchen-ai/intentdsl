"""Metadata-only binding observes the same scalar defaults as prepare."""

import pytest

import intentdsl as I
from examples.recurrences.ops import packed_convolution


def test_bound_signature_resolves_trailing_default():
    torch = pytest.importorskip("torch")
    kernel = I.jit(packed_convolution, backend="mojo")
    inputs = (torch.empty(30, 7, dtype=torch.bfloat16), torch.empty(3, dtype=torch.int64),
              torch.empty(2, 2, dtype=torch.int32), torch.empty(7, 4), torch.empty(7))
    assert kernel.bound_signature(inputs) == kernel.bound_signature((*inputs, 64))
    with pytest.raises(TypeError, match="missing required"):
        kernel.bound_signature(inputs[:-1])
    with pytest.raises(TypeError, match="input count"):
        kernel.bound_signature((*inputs, 64, 12))
