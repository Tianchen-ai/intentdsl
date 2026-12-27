"""Narrow literal types survive a control-flow merge with a device read."""

import json

import intentdsl as I
import pytest

from compiler_profiles import profile, specialize
from examples.attention.latent_gradient import sparse_gradient_main


def test_scalar_bfloat16_padding_of_an_atomic_gradient_branch():
    q, k = (1, 4, 4, 6), (1, 5, 2, 6)
    dy, index, s = (1, 4, 4, 3), (1, 4, 2, 3), q[:-1]
    cc, _ = specialize("cutile", sparse_gradient_main, [q, k, dy, index, s, s, k, q, None])
    ir = I.canonical_ir(sparse_gradient_main,
                        dimensions=dict(B=1, T=4, H=4, D=6, K=5, G=2, V=3, P=3))
    with cc.derive(profile("cutile")) as c:
        src = json.loads(c.compile_runtime(ir, exit="cutile")[0])["source"]
    assert "ct.bitcast(ct.full((),0,ct.int16),ct.bfloat16)" in src


T = I.DType("T")


@I.kernel(dtype_defaults={"T": I.f16})
def masked_fill(x: I.In[T, ("N",)], dst: I.Out[T, ("K",)]):
    for i in I.parallel(dst.dim(0)):
        dst[i] = x[i] if i < x.dim(0) else I.cast(-0.0, T)


@pytest.mark.parametrize("precision", ["f16", "bf16"])
def test_masked_fill_preserves_the_narrow_publication_type(precision):
    cc, _ = specialize("cutile", masked_fill, [(17,), (33,)])
    ir = I.canonical_ir(masked_fill, dimensions={"T": precision, "N": 17, "K": 33})
    with cc.derive(profile("cutile")) as c:
        src = json.loads(c.compile_runtime(ir, exit="cutile")[0])["source"]
    dtype = "ct.float16" if precision == "f16" else "ct.bfloat16"
    assert "ct.where(" in src and dtype in src


@pytest.mark.parametrize("precision", ["float16", "bfloat16"])
def test_exact_bits_of_the_fill_and_the_loaded_branch(precision):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile")
    x = torch.arange(17, device="cuda", dtype=getattr(torch, precision))
    y = x.new_empty((33,))
    I.jit(masked_fill, backend="cutile")(x, y)
    assert torch.equal(y[:17], x)
    assert (y[17:].view(torch.int16) == -32768).all().item()
