"""Small matrix state stays live across ordered axis collectives."""
import os
import shutil

import pytest

import intentdsl as I
from examples.linalg.mixing import balance_logits
from test_segmented_programs import specialize


@I.kernel
def subtract_axes(x: I.In[I.f32, ("B", "M", "N")],
                  y: I.Out[I.f32, ("B", "M", "N")]):
    for b in I.parallel(x.dim(0)):
        state = x[b, :, :]
        for t in I.ordered(3):
            d = state - I.sum(state, axis=1)[:, None]
            state = I.sum(d, axis=0)[None, :] - d
        y[b, :, :] = state


def configured(fn, shape, reason=None):
    cc, src = specialize("mojo", fn, [shape] * (1 if fn is balance_logits else 2))
    args = cc.configuration["exits"]["mojo"]["options"]["arguments"]
    opts = dict(arguments=args, workers=4, vector_registers=32, vector_bits=512)
    if reason == "pitch":
        args[0]["strides"][0] += 1
    elif reason == "overlap":
        args[-1]["strides"][0] -= 1
    elif reason == "alias":
        args[1]["alias_group"] = 0
    elif reason == "strict":
        opts["fpmath_mode"] = "strict"
    elif reason == "budget":
        opts["vector_registers"] = 16
    elif reason == "seed":
        marker = b"value = 0.0 : f32"
        assert marker in src
        src = src.replace(marker, b"value = 1.0 : f32", 1)
    return cc.derive({"exits": {"mojo": {"options": opts}}}), src


@pytest.mark.parametrize("fn,m,n", [(balance_logits, 4, 4), (subtract_axes, 2, 8),
                                     (subtract_axes, 4, 2)])
def test_register_plane_preserves_two_axis_visits(fn, m, n):
    cc, src = configured(fn, (1027, m, n))
    with cc:
        ir = cc.compile(src, exit="mojo", through="cpu@vectorized", text=True)
        assert f"cpu.ordered_map = array<i64: {m}, {n}>".encode() in ir
        assert ir.count(b"scf.for") == ir.count(b"kir.sequential_state") == 1
        assert b"kir.permutable_reduction" not in ir
        assert ir.count(b"memref.load") == ir.count(b"memref.store") == m * n
        assert ir.rindex(b"memref.load") < ir.index(b"scf.for") < ir.index(b"memref.store")
        if fn is balance_logits:
            assert ir.count(b"arith.divf") == 2 * m * n
        cc.compile_runtime(src, exit="mojo")


@pytest.mark.parametrize("reason", ["pitch", "overlap", "alias", "strict", "budget", "seed"])
def test_reject_invalid_or_overcommitted_planes(reason):
    cc, src = configured(subtract_axes, (1027, 2, 8), reason)
    with cc:
        assert b"cpu.ordered_map" not in cc.compile(src, exit="mojo", through="cpu@panels", text=True)


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
def test_inplace_normalization_and_noncommuting_steps():
    torch = pytest.importorskip("torch")
    gen = torch.Generator().manual_seed(982)
    x = torch.randint(-3, 4, (1027, 2, 8), generator=gen).float()
    ref = x
    for _ in range(3):
        d = ref - ref.sum(-1, keepdim=True)
        ref = d.sum(-2, keepdim=True) - d
    torch.testing.assert_close(I.jit(subtract_axes, backend="mojo")(x), ref, rtol=0, atol=0)
    y = torch.randn((1027, 4, 4), generator=gen)
    y[0, 1, 1] = torch.nan
    y[1] = -torch.inf
    y[-1, 1, 2] = torch.inf
    ref = y.exp()
    for _ in range(20):
        ref = ref / ref.sum(-1, keepdim=True)
        ref = ref / ref.sum(-2, keepdim=True)
    I.jit(balance_logits, backend="mojo")(y)
    torch.testing.assert_close(y, ref, rtol=2e-5, atol=1e-6, equal_nan=True)
