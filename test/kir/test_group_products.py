"""Group-ordered matrix recurrences use the same local kernel as scans."""

import json
import os
import shutil

import pytest

import intentdsl as I
from examples import deepgemm_fp8_2xacc
from test_segmented_programs import specialize


@I.kernel
def weighted_difference(
    a: I.In[I.f16, ("M", "G", "D")],
    b: I.In[I.f16, ("N", "G", "D")],
    weights: I.In[I.f32, ("M", "G")],
    gain: I.In[I.f32, ("NB", "G")],
    out: I.Out[I.f32, ("M", "N")],
):
    w = b.dim(2)
    I.require(b.dim(0) == gain.dim(0) * w)
    for j in I.parallel(gain.dim(0)):
        history = I.zeros((a.dim(0), w), dtype=I.f32)
        for g in I.ordered(a.dim(1)):
            now = I.matmul(a[:, g, :], b[j*w:(j+1)*w, g, :], transpose_rhs=True, acc=I.f32)
            history = now * weights[:, g][:, None] - history * gain[j, g]
        out[:, j*w:(j+1)*w] = history


@pytest.mark.parametrize("fn", [weighted_difference, deepgemm_fp8_2xacc])
def test_free_row_subdivision_keeps_group_order(fn):
    shapes = [(4096, 32, 128)] * 2 + [(4096, 32), (32, 32), (4096, 4096)]
    cc, src = specialize("mojo", fn, shapes)
    ir = cc.compile(src, exit="mojo", through="cpu@formed", text=True)
    assert ir.count(b'"cpu.panel_matmul"') == 1
    assert b"memref<524288xf32>" not in ir
    assert b"cpu.resident_columns = 128" in ir
    native = json.loads(cc.compile(src, exit="mojo"))["source"]
    assert "fma(" in native
    vector = cc.compile(src, exit="mojo", through="cpu@vectorized", text=True)
    assert b"vector.shuffle" in vector and b"cpu.transpose_columns" not in vector
    assert b"arith.mulf" in vector and b": vector<8xf32>" in vector
    if fn is deepgemm_fp8_2xacc:
        assert "float8_e4m3fn" in native
    else:
        assert b"arith.subf" in vector
    # A wider store would overlap the next owner even for a well-typed ABI.
    bad = ir.replace(b"arith.constant 128 : index", b"arith.constant 129 : index")
    assert bad != ir
    with pytest.raises(I.CompilationError, match="ownership|projection|shape|bound"):
        cc.compile(bad, exit="mojo", after="cpu@formed", through="cpu@tasked")


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("fn", [weighted_difference, deepgemm_fp8_2xacc])
def test_group_ordered_products_match_each_rounding_boundary(fn):
    torch = pytest.importorskip("torch")
    rng = torch.Generator().manual_seed(653)
    low = torch.float16 if fn is weighted_difference else torch.float8_e4m3fn
    a, b = [(torch.randint(-8, 9, (m, 3, 16), generator=rng).float() / 4).to(low)
            for m in (16, 32)]
    sa, sb = [torch.randint(-4, 5, (m, 3), generator=rng).float() / 4 for m in (16, 2)]
    result = torch.zeros(16, 32)
    for g in range(3):
        partial = a[:, g].float() @ b[:, g].float().mT
        left = sa[:, g, None]
        right = sb[:, g].repeat_interleave(16)[None, :]
        if fn is weighted_difference:
            result = partial * left - result * right
        else:
            result += partial * (left * right)
    if fn is deepgemm_fp8_2xacc:
        result = result.bfloat16()
    actual = I.jit(fn, backend="mojo")(a, b, sa, sb)
    torch.testing.assert_close(actual, result, atol=0, rtol=0)


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
def test_group_product_preserves_every_e4m3fn_encoding():
    torch = pytest.importorskip("torch")
    codes = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn)
    # Keep each NaN in its own row. Zero times NaN would contaminate a
    # whole row in an identity-matrix round trip with packed input bytes.
    a = torch.zeros((256, 1, 16), dtype=torch.uint8)
    a[:, 0, 0] = codes.view(torch.uint8)
    a = a.view(torch.float8_e4m3fn)
    b = torch.ones(16, 1, 16).to(torch.float8_e4m3fn)
    actual = I.jit(deepgemm_fp8_2xacc, backend="mojo")(
        a, b, torch.ones(256, 1), torch.ones(1, 1)
    )
    expected = codes.float().bfloat16()[:, None].expand(256, 16)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)


@pytest.mark.parametrize("fn", [weighted_difference, deepgemm_fp8_2xacc])
@pytest.mark.parametrize("workers, grain", [(2, 16), (4, 8), (8, 4), (16, 2)])
def test_uniform_panel_work_fills_the_requested_workers(fn, workers, grain):
    cc, src = specialize("mojo", fn, [(4096, 32, 128)] * 2 + [(4096, 32), (32, 32), (4096, 4096)])
    with cc.derive({"exits": {"mojo": {"options": {"workers": workers}}}}) as native:
        pkg = json.loads(native.compile(src, exit="mojo"))
        assert f"lo<32LL; lo+={grain}LL" in pkg["host"]
