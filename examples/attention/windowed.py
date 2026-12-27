"""Grouped windows over causal rows and disjoint decode partitions."""

import intentdsl as I
from .decode import merge_grouped
from .online import merge as _merge_interval


@I.fn
def _masked_summary(values, logits, member):
    valid = I.any(member, axis=1)
    masked = I.select(member, logits, -I.inf)
    peak = I.select(valid, I.reduce(masked, axis=1, combine=I.max_num, init=-I.inf), 0.0)
    weights = I.select(member, I.exp2(masked - peak[:, None], approximate=True,
                                     flush_to_zero=True), 0.0)
    product = I.matmul(I.cast(weights, values.dtype), values, acc=I.f32)
    return I.record(valid=valid, maximum=peak, denominator=I.sum(weights, axis=1),
                    accumulator=I.select(valid[:, None], product, 0.0))


@I.fn
def _capped_summary(keys, values, pos, query, last, scale, cap):
    raw = I.matmul(query, keys, transpose_rhs=True, acc=I.f32) * scale
    # Permit a reciprocal for the score scale. Keep tanh and the
    # subsequent conversion to base two at their ordinary precision.
    scaled = I.fdiv(raw, cap, approximate=True, flush_to_zero=True)
    logits = I.tanh(scaled) * (cap * I.LOG2E)
    member = pos[None, :] <= last[:, None]
    return _masked_summary(values, logits, member)


@I.fn
def _window_summary(keys, values, positions, queries, rows, scale, window):
    scores = I.matmul(queries, keys, transpose_rhs=True, acc=I.f32) * (scale * I.LOG2E)
    row = rows[:, None]
    col = positions[None, :]
    return _masked_summary(values, scores, (col <= row) & (col > row - window))


@I.kernel
def online_window_attention(
    q: I.In[I.f16, ("B", "HQ", "Q", "D")],
    k: I.In[I.f16, ("B", "HK", "K", "D")],
    v: I.In[I.f16, ("B", "HK", "K", "V")],
    out: I.Out[I.f16, ("B", "HQ", "Q", "V")],
    scale: I.f32,
    window: I.Constexpr[I.index] = 1024,
):
    """Fold the trailing causal interval shared by grouped query heads."""
    I.require(k.dim(1) > 0 and q.dim(1) % k.dim(1) == 0 and window > 0)
    group = q.dim(1) // k.dim(1)
    rows = I.indices(I.domain(0, q.dim(2)))
    keys = I.indices(I.domain(0, k.dim(2)))
    for b in I.parallel(q.dim(0)):
        for h in I.parallel(q.dim(1)):
            source = h // group
            zero = I.zeros((q.dim(2),), dtype=I.f32)
            empty = I.record(
                valid=I.full((q.dim(2),), False, dtype=I.bool),
                maximum=zero, denominator=zero,
                accumulator=I.zeros((q.dim(2), v.dim(3)), dtype=I.f32),
            )
            state = I.region_fold(
                (k[b, source, :, :], v[b, source, :, :], keys), axis=0,
                summarize=_window_summary, combine=_merge_interval, identity=empty, normalized=True,
                operands=(q[b, h, :, :], rows, scale, window),
            )
            mass = I.select(state.valid, state.denominator, 1.0)
            out[b, h, :, :] = I.cast(
                I.fdiv(state.accumulator, mass[:, None], approximate=True, flush_to_zero=True),
                I.f16,
            )


@I.kernel
def window_partials(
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
    I.require(k.dim(1) > 0 and q.dim(1) % k.dim(1) == 0)
    I.require(span > 0 and k.dim(2) > 0 and logs.dim(2) == I.ceildiv(k.dim(2), span))
    group = q.dim(1) // k.dim(1)
    d = I.indices(I.domain(0, q.dim(3)))
    dv = I.indices(I.domain(0, v.dim(3)))
    origin = k.dim(2) - 1 - I.cast(window, I.index)
    for b in I.parallel(q.dim(0)):
        for kv in I.parallel(k.dim(1)):
            heads = kv * group + I.indices(I.domain(0, group))
            query = I.gather(q, (b, heads[:, None], 0, d[None, :]), True, I.bf16(0))
            for s in I.parallel(logs.dim(2)):
                lo = s * span
                end = I.minimum(lo + span, k.dim(2))
                begin = I.minimum(end, I.maximum(lo, origin))
                count = end - begin
                pos = I.indices(I.domain(0, count))
                last = I.full((group,), count - 1, dtype=I.index)
                keys = I.gather(k, (b, kv, (begin + pos)[:, None], d[None, :]), True, I.bf16(0))
                values = I.gather(v, (b, kv, (begin + pos)[:, None], dv[None, :]), True, I.bf16(0))
                zero = I.zeros((group,), dtype=I.f32)
                empty = I.record(valid=I.full((group,), False, dtype=I.bool), maximum=zero,
                                 denominator=zero, accumulator=I.zeros((group, v.dim(3)), dtype=I.f32))
                state = I.region_fold(
                    (keys, values, pos), axis=0, summarize=_capped_summary, combine=_merge_interval,
                    identity=empty, normalized=True, operands=(query, last, scale, cap),
                )
                mass = I.select(state.valid, state.denominator, 1.0)
                value = I.fdiv(state.accumulator, mass[:, None], approximate=True, flush_to_zero=True)
                lse = I.select(state.valid, state.maximum + I.log2(mass), -I.inf)
                I.scatter_unique(part, (b, heads[:, None], s, dv[None, :]), I.cast(value, I.bf16), valid=True)
                I.scatter_unique(logs, (b, heads, s), lse, valid=True)


@I.program
def windowed_gemma_decode(q, k, v, scale, window, cap, span: I.Constexpr[I.index] = 256):
    # A window of w includes the current key and up to w predecessors.
    # Discard only complete identity partitions. Keep the first partial
    # partition on its original boundary, including for a ragged last tile.
    I.require(span > 0)
    I.require(window >= 0)
    prefix = (k.dim(2) - 1 - window) // span if window < k.dim(2) else 0
    offset = prefix * span
    splits = I.ceildiv(k.dim(2), span) - prefix
    logs = I.workspace(I.f32, (q.dim(0), q.dim(1), splits))
    part = I.workspace(q.dtype, (q.dim(0), q.dim(1), splits, v.dim(3)))
    y = I.output(q.dtype, (q.dim(0), q.dim(1), 1, v.dim(3)))
    window_partials(q, k[:, :, offset:, :], v[:, :, offset:, :], logs, part, scale, window, cap, span)
    merge_grouped(part, logs, y)
    return y
