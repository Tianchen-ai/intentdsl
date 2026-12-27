"""Contiguous interval folds over token-major storage, with per-head projections."""
import intentdsl as I
from .online import merge, summarize


@I.fn
def _interval_identity(n, columns):
    zero = I.zeros((n,), dtype=I.f32)
    return I.record(
        valid=I.full((n,), False, dtype=I.bool), maximum=zero, denominator=zero,
        accumulator=I.zeros((n, columns), dtype=I.f32),
    )


@I.fn
def _finish(state):
    mass = I.select(state.valid, state.denominator, 1.0)
    return I.cast(I.fdiv(state.accumulator, mass[:, None], approximate=True,
                         flush_to_zero=True), I.f16)


@I.kernel
def interval_grouped_causal(
    q: I.In[I.f16, ("T", "HQ", "D")],
    k: I.In[I.f16, ("T", "HK", "D")],
    v: I.In[I.f16, ("T", "HK", "V")],
    lengths: I.In[I.i32, ("B",)],
    offsets: I.In[I.i32, ("BP",)],
    y: I.Out[I.f16, ("T", "HQ", "V")],
    scale: I.f32,
):
    I.require(k.dim(1) > 0 and q.dim(1) % k.dim(1) == 0)
    I.require(offsets.dim(0) == lengths.dim(0) + 1)
    for h in I.parallel(q.dim(1)):
        kv = h // (q.dim(1) // k.dim(1))
        for b in I.parallel(lengths.dim(0)):
            lo = I.cast(offsets[b], I.index)
            n = I.cast(lengths[b], I.index)
            hi = lo + n
            span = I.domain(lo, hi)
            pos = I.indices(span)
            state = I.region_fold(
                (k[span, kv, :], v[span, kv, :], pos), axis=0,
                summarize=summarize, combine=merge, normalized=True,
                identity=_interval_identity(n, v.dim(2)),
                operands=(q[span, h, :], pos, scale),
            )
            y[span, h, :] = _finish(state)


@I.fn
def _block_summary(keys, values, positions, queries, rows, scale, half, block):
    # The first half can see its corresponding block and earlier blocks
    # of the second half. The second half sees its own block prefix.
    left = rows >= half
    right = positions >= half
    a = I.select(left, rows - half, rows) // block
    b = I.select(right, positions - half, positions) // block
    same = a[:, None] == b[None, :]
    past = a[:, None] > b[None, :]
    member = I.select(right[None, :], past | (left[:, None] & same),
                      (rows[:, None] < half) & same)
    scores = I.matmul(queries, keys, transpose_rhs=True, acc=I.f32) * (scale * I.LOG2E)
    masked = I.select(member, scores, -I.inf)
    peak = I.reduce(masked, axis=1, combine=I.max_num, init=-I.inf)
    valid = I.any(member, axis=1)
    origin = I.select(valid, peak, 0.0)
    weight = I.select(member, I.exp2(masked - origin[:, None],
                                     approximate=True, flush_to_zero=True), 0.0)
    output = I.matmul(I.cast(weight, values.dtype), values, acc=I.f32)
    return I.record(valid=valid, maximum=origin, denominator=I.sum(weight, axis=1),
                    accumulator=I.select(valid[:, None], output, 0.0))


@I.fn
def _block_fold(q, k, v, pos, n, columns, scale, block):
    state = I.region_fold(
        (k, v, pos), axis=0, summarize=_block_summary, combine=merge, normalized=True,
        identity=_interval_identity(n, columns), operands=(q, pos, scale, n // 2, block),
    )
    return _finish(state)


@I.kernel
def paired_block_fold(
    q: I.In[I.f16, ("B", "T", "H", "D")],
    k: I.In[I.f16, ("B", "T", "H", "D")],
    v: I.In[I.f16, ("B", "T", "H", "V")],
    y: I.Out[I.f16, ("B", "T", "H", "V")],
    scale: I.f32,
    block: I.Constexpr[I.index] = 64,
):
    I.require(block > 0)
    pos = I.indices(I.domain(0, q.dim(1)))
    for h in I.parallel(q.dim(2)):
        for b in I.parallel(q.dim(0)):
            y[b, :, h, :] = _block_fold(q[b, :, h, :], k[b, :, h, :], v[b, :, h, :],
                                         pos, q.dim(1), v.dim(3), scale, block)


@I.kernel
def interval_paired_block_fold(
    q: I.In[I.f16, ("T", "H", "D")],
    k: I.In[I.f16, ("T", "H", "D")],
    v: I.In[I.f16, ("T", "H", "V")],
    offsets: I.In[I.i32, ("BP",)],
    y: I.Out[I.f16, ("T", "H", "V")],
    scale: I.f32,
    block: I.Constexpr[I.index] = 64,
):
    I.require(block > 0)
    for h in I.parallel(q.dim(1)):
        for b in I.parallel(offsets.dim(0) - 1):
            lo = I.cast(offsets[b], I.index)
            hi = I.cast(offsets[b + 1], I.index)
            span = I.domain(lo, hi)
            pos = I.indices(span) - lo
            y[span, h, :] = _block_fold(q[span, h, :], k[span, h, :], v[span, h, :],
                                         pos, hi - lo, v.dim(2), scale, block)
