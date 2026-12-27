"""Clipped member intervals, owner-local scalars and quotient row sharing."""
import math
import os
import shutil

import pytest

import intentdsl as I
from examples.attention.context import attention_sink_prefill, capped_partials, gemma_gqa_prefill
from test_segmented_programs import specialize


def build(fn, n=512, heads=8):
    q = (2, heads, 1 if fn is capped_partials else 128, 32)
    k = (2, 2, n, 32)
    v = (2, 2, n, 48)
    out = (*q[:-1], 48)
    if fn is capped_partials:
        l = (2, heads, math.ceil(n / 256))
        views = [q, k, v, l, (*l, 48), None, None, None]
    elif fn is attention_sink_prefill:
        views = [q, k, v, (heads,), out, None]
    else:
        views = [q, k, v, out, None, None, None]
    cc, src = specialize("mojo", fn, views)
    return cc.derive({"exits": {"mojo": {"options": dict(vector_bits=512, workers=8,
                                                          vector_registers=32, calibration="x86")}}}), src


@pytest.mark.parametrize("fn", [attention_sink_prefill, gemma_gqa_prefill, capped_partials])
def test_one_score_sweep_when_panel_fits(fn):
    cc, src = build(fn)
    with cc:
        ir = cc.compile(src, exit="mojo", through="cpu@formed", text=True)
        assert b"cpu.score_terms = 1" in ir and ir.count(b"cpu.panel_matmul") == 2
        if fn is capped_partials:
            assert b"cpu.bounded_rows = 4" in ir and b"cpu.owners = 8" in ir
        out = cc.compile(src, exit="mojo", through="cpu@vectorized", text=True)
        if fn is not attention_sink_prefill:
            assert b"math.tanh" in out and b"arith.divf" in out
            assert b"vector<16xf32>" in next(s for s in out.splitlines() if b"math.tanh" in s)
        cc.compile(src, exit="mojo")


@pytest.mark.parametrize("case", ["short", "lower", "upper", "strict", "no-group"])
def test_window_requires_exact_interval_and_disjoint_groups(case):
    cc, src = build(capped_partials, n=513 if case == "short" else 512,
                    heads=2 if case == "no-group" else 8)
    with cc:
        if case in ("lower", "upper"):
            old, new = (b"ge", b"gt") if case == "lower" else (b"le", b"lt")
            altered = src.replace(b'opcode = "' + old + b'"', b'opcode = "' + new + b'"')
            assert src != altered
            src = altered
        if case == "strict":
            src = src.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
        ir = cc.compile(src, exit="mojo", through="cpu@formed", text=True)
        assert b"cpu.bounded_rows" not in ir


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("fn", [capped_partials, gemma_gqa_prefill, attention_sink_prefill])
def test_values_and_empty_interval_log_with_nonfinite_hidden_values(fn):
    torch = pytest.importorskip("torch")
    rng = torch.Generator().manual_seed(32)
    def data(*shape):
        return torch.randint(-2, 3, shape, generator=rng).bfloat16() * .25

    split, sink = fn is capped_partials, fn is attention_sink_prefill
    q = data(2, 8, 1 if split else 128, 32)
    k, v = data(2, 2, 192, 32), data(2, 2, 192, 48)
    # The skipped prefix or suffix has weight zero, but multiplication by
    # an unmasked NaN or infinity still has to reach the result.
    v[0, 0, 0, 0] = torch.nan
    v[0, 1, -1, 1] = torch.inf
    sinks = data(8)
    query = 191 if split else torch.arange(128)[:, None]
    col = torch.arange(192)
    score = q.float() @ k.repeat_interleave(4, 1).float().mT * .25
    full_v = v.repeat_interleave(4, 1).float()
    kernel = I.jit(fn, backend="mojo")
    for width in ([0] if sink else [-1, 0, 17, 64, 191]):
        visible = col <= query
        if not sink:
            visible = visible & (col >= query - width)
        z = (score if sink else (score / 2).tanh() * 2) * math.log2(math.e)
        z = z.masked_fill(~visible, -torch.inf)
        def expected(logits, values):
            origin = logits.amax(-1, keepdim=True)
            if sink:
                extra = sinks[None, :, None, None].float() * math.log2(math.e)
                origin = torch.maximum(origin, extra)
            weights = (logits - origin).exp2().nan_to_num()
            total = weights.sum(-1, keepdim=True)
            if sink:
                total += (extra - origin).exp2()
            num = weights.bfloat16().float() @ values
            inv = torch.where(total > 0, total.reciprocal(), 0.)
            return (origin + total.log2()).squeeze(-1), num * inv
        if split:
            logs = torch.empty(2, 8, 3)
            out = torch.empty(2, 8, 3, 48, dtype=v.dtype)
            kernel(q, k, v, .25, width, 2., 64, outputs=(logs, out))
            parts = [expected(a, b) for a, b in zip(z.split(64, -1), full_v.split(64, -2))]
            truth = torch.cat([v for _, v in parts], -2)
            torch.testing.assert_close(logs, torch.cat([l for l, _ in parts], -1),
                                       rtol=2e-6, atol=3e-6)
        else:
            out = kernel(q, k, v, sinks, .25) if sink else kernel(q, k, v, .25, width, 2.)
            _, truth = expected(z, full_v)
        # Bound the FP32 computation *before* narrowing. Two results on
        # opposite sides of a BF16 midpoint can round to adjacent values.
        # The mask and the empty cases still require exact agreement.
        torch.testing.assert_close(out.isnan(), truth.isnan())
        torch.testing.assert_close(out.isinf(), truth.isinf())
        if width <= 0:
            torch.testing.assert_close(out, truth.bfloat16(), rtol=0., atol=0., equal_nan=True)
        else:
            finite = truth.isfinite()
            lower, upper = [(truth[finite] + delta).bfloat16() for delta in (-1e-6, 1e-6)]
            assert torch.all((out[finite] >= lower) & (out[finite] <= upper))
