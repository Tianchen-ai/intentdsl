"""Predicated row groups and arbitrary ordered product updates on CPU."""

import os
import shutil

import pytest

import intentdsl as I
from examples import conv2d_nhwc
from test_segmented_programs import specialize


@I.kernel
def dilated_history(
    x: I.In[I.f32, ("B", "R", "C")],
    w: I.In[I.f32, ("T", "C", "D")],
    y: I.Out[I.f32, ("B", "R", "D")],
):
    r = I.indices(I.domain(0, x.dim(1)))
    c = I.indices(I.domain(0, x.dim(2)))
    for b in I.parallel(x.dim(0)):
        history = I.zeros((x.dim(1), w.dim(2)), dtype=I.f32)
        for t in I.ordered(w.dim(0)):
            i = r - 2 * t
            selected = I.gather(x, (b, i[:, None], c[None, :]), (i >= 0)[:, None], I.f32(2))
            history = I.matmul(selected, w[t, :, :], acc=I.f32) - history
        y[b, :, :] = history


@pytest.mark.parametrize("fn,shapes", [
    (conv2d_nhwc, [(32, 128, 128, 256), (3, 3, 256, 512), (32, 128, 128, 512)]),
    (dilated_history, [(5, 32, 16), (5, 16, 32), (5, 32, 32)]),
])
def test_guarded_rows_enter_private_panel_without_global_columns(fn, shapes):
    cc, src = specialize("mojo", fn, shapes)
    formed = cc.compile(src, exit="mojo", through="cpu@formed", text=True)
    assert formed.count(b'"cpu.panel_matmul"') == 1
    assert b"scf.if" in formed and b"kir.gather" not in formed
    assert b"memref<65536xf32>" not in formed
    vector = cc.compile(src, exit="mojo", through="cpu@vectorized", text=True)
    assert b"cpu.register_panel" in vector
    assert b"vector.transfer_read" in vector
    assert b"arith.subf" in vector if fn is dilated_history else b"arith.addf" in vector


mojo = pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")


@mojo
@pytest.mark.parametrize("hw,rs,channels,outputs", [((3, 5), (2, 3), 7, 15),
                                                    ((5, 16), (3, 3), 16, 256)])
def test_masked_taps_do_not_advance_the_rounding_boundary(hw, rs, channels, outputs):
    torch = pytest.importorskip("torch")
    h, width = hw
    r, s = rs
    gen = torch.Generator().manual_seed(879)
    x, w = [torch.randint(-4, 5, size, generator=gen).half() / 4
            for size in ((2, h, width, channels), (r, s, channels, outputs))]
    padded = torch.nn.functional.pad(x.float(), (0, 0, s//2, s//2, r//2, r//2))
    ref = torch.zeros(2, h, width, outputs)
    for i in range(r):
        for j in range(s):
            ref += padded[:, i:i+h, j:j+width] @ w[i, j].float()
    actual = I.jit(conv2d_nhwc, backend="mojo")(x, w)
    torch.testing.assert_close(actual, ref.half(), atol=0, rtol=0)


@mojo
def test_gather_fallback_is_data_even_when_the_full_row_is_masked():
    torch = pytest.importorskip("torch")
    x = torch.arange(2*7*4).reshape(2, 7, 4).float()
    w = torch.arange(3*4*16).reshape(3, 4, 16).float() / 8
    ref = torch.zeros(2, 7, 16)
    for t in range(3):
        panel = torch.full_like(x, 2)
        panel[:, 2*t:] = x[:, :7-2*t]
        ref = panel @ w[t] - ref
    actual = I.jit(dilated_history, backend="mojo")(x, w)
    torch.testing.assert_close(actual, ref, atol=0, rtol=0)
