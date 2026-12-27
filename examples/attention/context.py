"""Attention with position-dependent domains, extra logits and latent caches."""

import intentdsl as I

from .._types import Element
from .decode import merge_grouped
from .forward import _base2_attention, _scores
from .online import _latent_interval, merge as _merge_interval


@I.fn
def _sparse_context(q, qr, k, v, kr, indices, scale):
    # Positions can repeat. Invalid positions contribute no mass.
    pos = I.cast(indices, I.index)
    live = (pos >= 0) & (pos < k.dim(0))
    key_columns = I.indices(I.domain(0, k.dim(1)))
    value_columns = I.indices(I.domain(0, v.dim(1)))
    rope_columns = I.indices(I.domain(0, kr.dim(1)))
    keys = I.gather(k, (pos[:, None], key_columns[None, :]), live[:, None], I.bf16(0))
    values = I.gather(v, (pos[:, None], value_columns[None, :]), live[:, None], I.bf16(0))
    angles = I.gather(kr, (pos[:, None], rope_columns[None, :]), live[:, None], I.bf16(0))
    dot = I.matmul(q, keys, transpose_rhs=True, acc=I.f32)
    rotary = I.matmul(qr, angles, transpose_rhs=True, acc=I.f32)
    scores = (dot + rotary) * (scale * I.LOG2E)
    peak = I.reduce(I.select(live[None, :], scores, -I.inf), axis=1, combine=I.max_num, init=-I.inf)
    origin = I.select(peak > -I.inf, peak, 0.0)
    weights = I.select(live[None, :], I.exp2(scores - origin[:, None]), 0.0)
    mass = I.sum(weights, axis=1)
    inv = I.select(mass > 0, I.f32(1) / mass, 0.0)
    numerator = I.matmul(I.cast(weights, I.bf16), values, acc=I.f32)
    return I.cast(numerator * inv[:, None], I.bf16), origin, origin + I.log2(mass)


@I.kernel
def token_sparse_mla_value_prefill(
    q: I.In[I.bf16, ("Q", "H", "D")],
    qr: I.In[I.bf16, ("Q", "H", "R")],
    k: I.In[I.bf16, ("K", "D")],
    v: I.In[I.bf16, ("K", "V")],
    kr: I.In[I.bf16, ("K", "R")],
    indices: I.In[I.i32, ("Q", "P")],
    y: I.Out[I.bf16, ("Q", "H", "V")],
    scale: I.f32,
):
    for t in I.parallel(q.dim(0)):
        output, peak, log_mass = _sparse_context(q[t, :, :], qr[t, :, :], k, v, kr, indices[t, :], scale)
        y[t, :, :] = output


@I.kernel
def token_sparse_mla_prefill(
    q: I.In[I.bf16, ("Q", "H", "D")],
    qr: I.In[I.bf16, ("Q", "H", "R")],
    k: I.In[I.bf16, ("K", "D")],
    kr: I.In[I.bf16, ("K", "R")],
    indices: I.In[I.i32, ("Q", "P")],
    y: I.Out[I.bf16, ("Q", "H", "D")],
    maximum: I.Out[I.f32, ("Q", "H")],
    lse: I.Out[I.f32, ("Q", "H")],
    scale: I.f32,
):
    for t in I.parallel(q.dim(0)):
        output, peak, log_mass = _sparse_context(q[t, :, :], qr[t, :, :], k, k, kr, indices[t, :], scale)
        y[t, :, :] = output
        maximum[t, :] = peak
        lse[t, :] = log_mass


@I.fn
def _sink_attention(scores, valid, values, sink):
    # A sink is a single extra logit with a zero value vector.
    peak = I.reduce(I.select(valid, scores, -I.inf), axis=1, combine=I.max_num, init=-I.inf)
    maximum = I.maximum(peak, sink)
    center = I.select(maximum == -I.inf, I.f32(0), maximum)
    weights = I.select(valid, I.exp2(scores - center[:, None]), 0.0)
    mass = I.sum(weights, axis=1) + I.exp2(sink - center)
    numerator = I.matmul(I.cast(weights, values.dtype), values, acc=I.f32)
    inv = I.select(mass > 0, I.f32(1) / mass, I.f32(0))
    return numerator * inv[:, None], center + I.log2(mass)


@I.kernel
def attention_sink_prefill(
    q: I.In[I.bf16, ("B", "HQ", "Q", "D")],
    k: I.In[I.bf16, ("B", "HK", "K", "D")],
    v: I.In[I.bf16, ("B", "HK", "K", "V")],
    sinks: I.In[I.bf16, ("HQ",)],
    y: I.Out[I.bf16, ("B", "HQ", "Q", "V")],
    scale: I.f32,
):
    I.require(q.dim(1) % k.dim(1) == 0)
    rows = I.indices(I.domain(0, q.dim(2)))
    cols = I.indices(I.domain(0, k.dim(2)))
    for b in I.parallel(q.dim(0)):
        for h in I.parallel(q.dim(1)):
            kv = h // (q.dim(1) // k.dim(1))
            scores = _scores(q[b, h, :, :], k[b, kv, :, :], scale * I.LOG2E)
            sink = I.cast(sinks[h], I.f32) * I.LOG2E
            result, logs = _sink_attention(scores, rows[:, None] >= cols[None, :], v[b, kv, :, :], sink)
            y[b, h, :, :] = I.cast(result, I.bf16)


@I.fn
def _capped_attention(q, k, v, scale, rows, cols, window, cap):
    scores = _scores(q, k, scale)
    logits = I.tanh(scores / cap) * (cap * I.LOG2E)
    valid = (cols <= rows) & (cols >= rows - window)
    return _base2_attention(logits, valid, v)


@I.kernel
def gemma_gqa_prefill(
    q: I.In[I.bf16, ("B", "HQ", "Q", "D")],
    k: I.In[I.bf16, ("B", "HK", "K", "D")],
    v: I.In[I.bf16, ("B", "HK", "K", "V")],
    y: I.Out[I.bf16, ("B", "HQ", "Q", "V")],
    scale: I.f32,
    window: I.i32,
    cap: I.f32,
):
    I.require(q.dim(1) % k.dim(1) == 0)
    rows = I.indices(I.domain(0, q.dim(2)))
    cols = I.indices(I.domain(0, k.dim(2)))
    for b in I.parallel(q.dim(0)):
        for h in I.parallel(q.dim(1)):
            kv = h // (q.dim(1) // k.dim(1))
            result, logs = _capped_attention(
                q[b, h, :, :], k[b, kv, :, :], v[b, kv, :, :], scale,
                rows[:, None], cols[None, :], I.cast(window, I.index), cap
            )
            y[b, h, :, :] = I.cast(result, I.bf16)


@I.kernel
def capped_partials(
    q: I.In[I.bf16, ("B", "HQ", 1, "D")],
    k: I.In[I.bf16, ("B", "HK", "K", "D")],
    v: I.In[I.bf16, ("B", "HK", "K", "V")],
    logs: I.Out[I.f32, ("B", "HQ", "S")],
    part: I.Out[I.bf16, ("B", "HQ", "S", "V")],
    scale: I.f32,
    window: I.i32,
    cap: I.f32,
    span: I.Constexpr[I.index] = 256,
):
    I.require(q.dim(1) % k.dim(1) == 0)
    for b in I.parallel(q.dim(0)):
        for h in I.parallel(q.dim(1)):
            kv = h // (q.dim(1) // k.dim(1))
            for s in I.parallel(logs.dim(2)):
                lo = s * span
                hi = I.minimum(lo + span, k.dim(2))
                cols = I.indices(I.domain(lo, hi))
                result, mass = _capped_attention(
                    q[b, h, :, :], k[b, kv, lo:hi, :], v[b, kv, lo:hi, :], scale,
                    k.dim(2) - 1, cols[None, :], I.cast(window, I.index), cap
                )
                logs[b, h, s] = mass[0]
                part[b, h, s, :] = I.cast(result[0, :], I.bf16)


@I.program
def gemma_decode(q, k, v, scale, window, cap, span: I.Constexpr[I.index] = 256):
    logs = I.workspace(I.f32, (q.dim(0), q.dim(1), I.ceildiv(k.dim(2), span)))
    part = I.workspace(q.dtype, (q.dim(0), q.dim(1), I.ceildiv(k.dim(2), span), v.dim(3)))
    y = I.output(q.dtype, (q.dim(0), q.dim(1), 1, v.dim(3)))
    capped_partials(q, k, v, logs, part, scale, window, cap, span)
    merge_grouped(part, logs, y)
    return y


@I.fn
def _latent_attention(query, position, key, key_pos, value, scale, valid):
    dot = I.matmul(query, key, transpose_rhs=True, acc=I.f32)
    rotary = I.matmul(position, key_pos, transpose_rhs=True, acc=I.f32)
    return _base2_attention((dot + rotary) * (scale * I.LOG2E), valid, value)


@I.kernel
def mla_prefill(
    q: I.In[I.f16, ("B", "HQ", "Q", "D")],
    qr: I.In[I.f16, ("B", "HQ", "Q", "R")],
    k: I.In[I.f16, ("B", "HK", "K", "D")],
    kr: I.In[I.f16, ("B", 1, "K", "R")],
    v: I.In[I.f16, ("B", "HK", "K", "V")],
    y: I.Out[I.f16, ("B", "HQ", "Q", "V")],
    scale: I.f32,
):
    I.require(q.dim(1) % k.dim(1) == 0)
    rows = I.indices(I.domain(0, q.dim(2)))
    cols = I.indices(I.domain(0, k.dim(2)))
    for b in I.parallel(q.dim(0)):
        for h in I.parallel(q.dim(1)):
            kv = h // (q.dim(1) // k.dim(1))
            result, logs = _latent_attention(
                q[b, h, :, :], qr[b, h, :, :], k[b, kv, :, :], kr[b, 0, :, :],
                v[b, kv, :, :], scale, rows[:, None] >= cols[None, :]
            )
            y[b, h, :, :] = I.cast(result, I.f16)


@I.kernel
def absorbed_mla_prefill(
    q: I.In[I.f16, ("B", "Q", "H", "D")],
    qr: I.In[I.f16, ("B", "Q", "H", "R")],
    k: I.In[I.f16, ("B", "K", "D")],
    kr: I.In[I.f16, ("B", "K", "R")],
    y: I.Out[I.f16, ("B", "Q", "H", "D")],
    scale: I.f32,
):
    rows = I.indices(I.domain(0, q.dim(1)))
    cols = I.indices(I.domain(0, k.dim(1)))
    for b in I.parallel(q.dim(0)):
        for h in I.parallel(q.dim(2)):
            result, logs = _latent_attention(
                q[b, :, h, :], qr[b, :, h, :], k[b, :, :], kr[b, :, :],
                k[b, :, :], scale, rows[:, None] >= cols[None, :]
            )
            y[b, :, h, :] = I.cast(result, I.f16)


@I.kernel
def absorbed_mla_decode(
    q: I.In[I.f16, ("B", "H", "D")],
    qr: I.In[I.f16, ("B", "H", "R")],
    k: I.In[I.f16, ("B", "K", "D")],
    kr: I.In[I.f16, ("B", "K", "R")],
    y: I.Out[I.f16, ("B", "H", "D")],
    scale: I.f32,
):
    for b in I.parallel(q.dim(0)):
        result, logs = _latent_attention(
            q[b, :, :], qr[b, :, :], k[b, :, :], kr[b, :, :], k[b, :, :], scale, True
        )
        y[b, :, :] = I.cast(result, I.f16)


@I.kernel(dtype_defaults={"Element": I.bf16})
def merge_context(
    partial: I.In[Element, ("B", "H", "S", "D")],
    logs: I.In[I.f32, ("B", "H", "S")],
    y: I.Out[Element, ("B", "H", "D")],
):
    for b in I.parallel(logs.dim(0)):
        for h in I.parallel(logs.dim(1)):
            scores = logs[b, h, :]
            center = I.reduce(scores, axis=0, combine=I.max_num, init=-I.inf)
            # The identity summary is a zero vector with log mass -inf.
            # An empty sequence has neither a finite origin nor a divisor.
            present = center > -I.inf
            weights = I.exp2(scores - I.select(present, center, 0.0))
            vector = I.sum(weights[:, None] * I.cast(partial[b, h, :, :], I.f32), axis=0)
            mass = I.select(present, I.sum(weights, axis=0), 1.0)
            y[b, h, :] = I.cast(vector / mass, Element)


@I.kernel
def context_partials(
    q: I.In[I.f16, ("B", "H", "D")],
    qr: I.In[I.f16, ("B", "H", "R")],
    k: I.In[I.f16, ("B", "K", "D")],
    kr: I.In[I.f16, ("B", "K", "R")],
    logs: I.Out[I.f32, ("B", "H", "S")],
    part: I.Out[I.f16, ("B", "H", "S", "D")],
    scale: I.f32,
    span: I.Constexpr[I.index] = 512,
):
    for b in I.parallel(q.dim(0)):
        for s in I.parallel(logs.dim(2)):
            lo = s * span
            hi = I.minimum(lo + span, k.dim(1))
            result, mass = _latent_attention(
                q[b, :, :], qr[b, :, :], k[b, lo:hi, :], kr[b, lo:hi, :], k[b, lo:hi, :], scale, True
            )
            logs[b, :, s] = mass
            part[b, :, s, :] = I.cast(result, I.f16)


@I.program
def splitk_mla_decode(q, qr, k, kr, scale, span: I.Constexpr[I.index] = 512):
    logs = I.workspace(I.f32, (q.dim(0), q.dim(1), I.ceildiv(k.dim(1), span)))
    part = I.workspace(q.dtype, (q.dim(0), q.dim(1), I.ceildiv(k.dim(1), span), q.dim(2)))
    y = I.output(q.dtype, q.shape)
    context_partials(q, qr, k, kr, logs, part, scale, span)
    merge_context(part, logs, y)
    return y


@I.kernel
def online_context_partials(
    q: I.In[I.f16, ("B", "H", "D")],
    qr: I.In[I.f16, ("B", "H", "R")],
    k: I.In[I.f16, ("B", "K", "D")],
    kr: I.In[I.f16, ("B", "K", "R")],
    logs: I.Out[I.f32, ("B", "H", "S")],
    part: I.Out[I.f16, ("B", "H", "S", "D")],
    scale: I.f32,
    span: I.Constexpr[I.index] = 512,
):
    I.require(span > 0 and k.dim(1) > 0 and logs.dim(2) == I.ceildiv(k.dim(1), span))
    d = I.indices(I.domain(0, q.dim(2)))
    r = I.indices(I.domain(0, qr.dim(2)))
    heads = I.indices(I.domain(0, q.dim(1)))
    for b in I.parallel(q.dim(0)):
        for s in I.parallel(logs.dim(2)):
            start = s * span
            count = I.minimum(span, k.dim(1) - start)
            pos = I.indices(I.domain(0, count))
            last = I.full((q.dim(1),), count - 1, dtype=I.index)
            query = I.gather(q, (b, heads[:, None], d[None, :]), True, I.f16(0))
            angle = I.gather(qr, (b, heads[:, None], r[None, :]), True, I.f16(0))
            keys = I.gather(k, (b, (start + pos)[:, None], d[None, :]), True, I.f16(0))
            rotary = I.gather(kr, (b, (start + pos)[:, None], r[None, :]), True, I.f16(0))
            zero = I.zeros((q.dim(1),), dtype=I.f32)
            empty = I.record(valid=I.full((q.dim(1),), False, dtype=I.bool), maximum=zero,
                             denominator=zero, accumulator=I.zeros((q.dim(1), q.dim(2)), dtype=I.f32))
            state = I.region_fold(
                (keys, rotary, pos), axis=0, summarize=_latent_interval, combine=_merge_interval,
                identity=empty, normalized=True, operands=(query, angle, last, scale),
            )
            mass = I.select(state.valid, state.denominator, 1.0)
            value = I.fdiv(state.accumulator, mass[:, None], approximate=True, flush_to_zero=True)
            lse = I.select(state.valid, state.maximum + I.log2(mass), -I.inf)
            I.scatter_unique(part, (b, heads[:, None], s, d[None, :]), I.cast(value, I.f16), valid=True)
            I.scatter_unique(logs, (b, heads, s), lse, valid=True)


@I.program
def online_splitk_mla_decode(q, qr, k, kr, scale, span: I.Constexpr[I.index] = 512):
    logs = I.workspace(I.f32, (q.dim(0), q.dim(1), I.ceildiv(k.dim(1), span)))
    part = I.workspace(q.dtype, (q.dim(0), q.dim(1), I.ceildiv(k.dim(1), span), q.dim(2)))
    y = I.output(q.dtype, q.shape)
    online_context_partials(q, qr, k, kr, logs, part, scale, span)
    merge_context(part, logs, y)
    return y


@I.kernel
def sink_partials(
    q: I.In[I.bf16, ("B", "HQ", "D")],
    k: I.In[I.bf16, ("B", "K", "HK", "D")],
    v: I.In[I.bf16, ("B", "K", "HK", "V")],
    sinks: I.In[I.bf16, ("HQ",)],
    start: I.In[I.i32, (1,)],
    logs: I.Out[I.f32, ("B", "HQ", "S")],
    part: I.Out[I.bf16, ("B", "HQ", "S", "V")],
    scale: I.f32,
    span: I.Constexpr[I.index] = 256,
):
    I.require(q.dim(1) % k.dim(2) == 0)
    for b in I.parallel(q.dim(0)):
        for h in I.parallel(q.dim(1)):
            kv = h // (q.dim(1) // k.dim(2))
            for s in I.parallel(logs.dim(2)):
                lo = s * span
                hi = I.minimum(lo + span, k.dim(1))
                cols = I.indices(I.domain(lo, hi))
                scores = _scores(q[b, h:h+1, :], k[b, lo:hi, kv, :], scale * I.LOG2E)
                sink = I.select(s == 0, I.cast(sinks[h], I.f32) * I.LOG2E, -I.inf)
                result, mass = _sink_attention(
                    scores, cols[None, :] <= I.cast(start[0], I.index), v[b, lo:hi, kv, :], sink
                )
                logs[b, h, s] = mass[0]
                part[b, h, s, :] = I.cast(result[0, :], I.bf16)


@I.program
def attention_sink_decode(q, k, v, sinks, start, scale, span: I.Constexpr[I.index] = 256):
    logs = I.workspace(I.f32, (q.dim(0), q.dim(1), I.ceildiv(k.dim(1), span)))
    part = I.workspace(q.dtype, (q.dim(0), q.dim(1), I.ceildiv(k.dim(1), span), v.dim(3)))
    y = I.output(q.dtype, (q.dim(0), q.dim(1), v.dim(3)))
    sink_partials(q, k, v, sinks, start, logs, part, scale, span)
    merge_context(part, logs, y)
    return y
