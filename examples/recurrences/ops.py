"""Algorithms with explicit order inside independent output owners."""

import intentdsl as I
from .._types import Element, State


@I.kernel
def packed_convolution(
    x: I.In[I.bf16, ("T", "C")],
    offsets: I.In[I.i64, ("B1",)],
    chunks: I.In[I.i32, ("Chunks", 2)],
    weight: I.In[I.f32, ("C", "W")],
    bias: I.In[I.f32, ("C",)],
    y: I.Out[I.bf16, ("T", "C")],
    span: I.Constexpr[I.index] = 64,
):
    """One chunk descriptor per non-overlapping segment of a sequence."""
    for p in I.parallel(chunks.dim(0)):
        seq = I.cast(chunks[p, 0], I.index)
        start = I.cast(offsets[seq], I.index)
        end = I.cast(offsets[seq + 1], I.index)
        base = start + span * I.cast(chunks[p, 1], I.index)
        for c in I.parallel(x.dim(1)):
            for t in I.parallel(base, I.minimum(base + span, end)):
                pos = t + 1 - weight.dim(1) + I.indices(I.domain(0, weight.dim(1)))
                samples = I.gather(x, (pos, c), pos >= start, I.bf16(0))
                value = I.sum(I.cast(samples, I.f32) * weight[c, :], axis=0) + bias[c]
                I.scatter_unique(y, (t, c), I.cast(value * I.sigmoid(value), I.bf16), valid=True)


@I.kernel
def packed_final_state(
    x: I.In[I.bf16, ("T", "C")],
    offsets: I.In[I.i64, ("B1",)],
    state: I.Out[I.bf16, ("B", "W", "C")],
):
    I.require(state.dim(0) + 1 == offsets.dim(0))
    for seq in I.parallel(state.dim(0)):
        start = I.cast(offsets[seq], I.index)
        end = I.cast(offsets[seq + 1], I.index)
        for t in I.parallel(state.dim(1)):
            pos = end - state.dim(1) + t
            for c in I.parallel(x.dim(1)):
                state[seq, t, c] = I.gather(x, (pos, c), pos >= start, I.bf16(0))


@I.program
def varlen_causal_conv1d(x, offsets, chunks, weight, bias, span: I.Constexpr[I.index] = 64):
    y = I.output(x.dtype, x.shape)
    state = I.output(x.dtype, (offsets.dim(0) - 1, weight.dim(1), x.dim(1)))
    packed_convolution(x, offsets, chunks, weight, bias, y, span)
    packed_final_state(x, offsets, state)
    return y, state


@I.kernel(dtype_defaults={"Element": I.bf16, "State": I.f32})
def causal_convolution_update(
    x: I.In[Element, ("B", "C")],
    cache: I.InOut[Element, ("B", "C", "W")],
    weight: I.In[State, ("C", "W")],
    bias: I.In[State, ("C",)],
    y: I.Out[Element, ("B", "C")],
):
    """Advance each channel by one sample, then apply its filter and SiLU."""
    width = cache.dim(2)
    I.require(width > 0)
    for b in I.parallel(x.dim(0)):
        for c in I.parallel(x.dim(1)):
            value = I.cast(bias[c], I.f32)
            for k in I.ordered(0, width - 1):
                tap = cache[b, c, k + 1]
                cache[b, c, k] = tap
                value = value + I.cast(tap, I.f32) * I.cast(weight[c, k], I.f32)
            current = x[b, c]
            cache[b, c, width - 1] = current
            value = value + I.cast(current, I.f32) * I.cast(weight[c, width - 1], I.f32)
            y[b, c] = I.cast(value * I.sigmoid(value), Element)


@I.kernel(dtype_defaults={"Element": I.bf16})
def gated_delta(
    q: I.In[Element, ("B", "T", "H", "K")],
    k: I.In[Element, ("B", "T", "H", "K")],
    v: I.In[Element, ("B", "T", "HV", "V")],
    gate: I.In[Element, ("B", "T", "HV")],
    beta: I.In[Element, ("B", "T", "HV")],
    out: I.Out[Element, ("B", "T", "HV", "V")],
    final: I.Out[I.f32, ("B", "HV", "K", "V")],
    scale: I.f32,
):
    for batch in I.parallel(v.dim(0)):
        for head in I.parallel(v.dim(2)):
            for feature in I.parallel(v.dim(3)):
                hidden = I.zeros((k.dim(3),), dtype=I.f32)
                qhead = head // (v.dim(2) // q.dim(2))
                for time in I.ordered(v.dim(1)):
                    key = I.cast(k[batch, time, qhead, :], I.f32)
                    query = I.cast(q[batch, time, qhead, :], I.f32) * scale
                    decayed = hidden * I.exp(I.cast(gate[batch, time, head], I.f32))
                    residual = I.cast(v[batch, time, head, feature], I.f32) - I.sum(
                        key * decayed, axis=0
                    )
                    hidden = decayed + key * (residual * I.cast(beta[batch, time, head], I.f32))
                    out[batch, time, head, feature] = I.cast(I.sum(hidden * query, axis=0), Element)
                final[batch, head, :, feature] = hidden


@I.kernel(dtype_defaults={"Element": I.f32})
def causal_linear_attention(
    q: I.In[Element, ("B", "S", "K")],
    k: I.In[Element, ("B", "S", "K")],
    v: I.In[Element, ("B", "S", "V")],
    out: I.Out[Element, ("B", "S", "V")],
    final: I.Out[I.f32, ("B", "K", "V")],
):
    for batch in I.parallel(q.dim(0)):
        for feature in I.parallel(v.dim(2)):
            state = I.zeros((q.dim(2),), dtype=I.f32)
            for time in I.ordered(q.dim(1)):
                state = state + I.cast(k[batch, time, :], I.f32) * I.cast(v[batch, time, feature], I.f32)
                out[batch, time, feature] = I.cast(I.sum(I.cast(q[batch, time, :], I.f32) * state, axis=0), Element)
            final[batch, :, feature] = state


@I.kernel(dtype_defaults={"Element": I.f32})
def state_passing(
    updates: I.In[Element, ("B", "C", "H", "D")],
    decay: I.In[I.f32, ("B", "H", "C")],
    initial: I.In[I.f32, ("B", "H", "D")],
    incoming: I.Out[I.f32, ("B", "C", "H", "D")],
    final: I.Out[I.f32, ("B", "H", "D")],
):
    """Publish every incoming state before applying the next transition."""
    for b in I.parallel(updates.dim(0)):
        for h in I.parallel(updates.dim(2)):
            for feature in I.parallel(updates.dim(3)):
                state = initial[b, h, feature]
                for t in I.ordered(updates.dim(1)):
                    incoming[b, t, h, feature] = state
                    state = I.exp(decay[b, h, t]) * state + I.cast(updates[b, t, h, feature], I.f32)
                final[b, h, feature] = state


@I.kernel(dtype_defaults={"Element": I.f32})
def selective_state_scan(
    x: I.In[Element, ("B", "S")],
    decay: I.In[Element, ("B", "S")],
    drive: I.In[Element, ("B", "S")],
    y: I.Out[Element, ("B", "S")],
):
    for b in I.parallel(x.dim(0)):
        state = I.cast(0, Element)
        for s in I.ordered(x.dim(1)):
            state = decay[b, s] * state + drive[b, s] * x[b, s]
            y[b, s] = state


@I.kernel(dtype_defaults={"Element": I.f32})
def cholesky(matrix: I.InOut[Element, ("B", "N", "N")]):
    for b in I.parallel(matrix.dim(0)):
        for c in I.ordered(matrix.dim(1)):
            square = I.cast(0, Element)
            for k in I.ordered(c):
                element = matrix[b, c, k]
                square = square + element * element
            diagonal = I.sqrt(matrix[b, c, c] - square)
            matrix[b, c, c] = diagonal
            for r in I.ordered(c + 1, matrix.dim(1)):
                dot = I.cast(0, Element)
                for k in I.ordered(c):
                    dot = dot + matrix[b, r, k] * matrix[b, c, k]
                matrix[b, r, c] = (matrix[b, r, c] - dot) / diagonal
                matrix[b, c, r] = I.cast(0, Element)


@I.kernel(dtype_defaults={"Element": I.f16})
def causal_convolution(
    x: I.In[Element, ("B", "C", "S")],
    w: I.In[Element, ("C", "W")],
    bias: I.In[Element, ("C",)],
    y: I.Out[Element, ("B", "C", "S")],
):
    for b in I.parallel(x.dim(0)):
        for c in I.parallel(x.dim(1)):
            for t in I.parallel(x.dim(2)):
                pos = t + 1 - w.dim(1) + I.indices(I.domain(0, w.dim(1)))
                samples = I.gather(x, (b, c, pos), pos >= 0, I.cast(0, Element))
                z = I.sum(I.cast(samples, I.f32) * I.cast(w[c, :], I.f32), axis=0) + I.cast(
                    bias[c], I.f32
                )
                y[b, c, t] = I.cast(z * I.sigmoid(z), Element)
