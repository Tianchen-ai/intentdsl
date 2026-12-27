"""Indexed attention with explicit local narrowing and ordered summary merges."""

import intentdsl as I

from .forward import merge_log2_splits
from .online import merge


@I.fn
def _selected_summary(keys, values, live, queries, scale):
    scores = I.matmul(queries, keys, transpose_rhs=True, acc=I.f32) * (scale * I.LOG2E)
    mask = I.full(scores.shape, True, dtype=I.bool) & live[None, :]
    masked = I.select(mask, scores, -I.inf)
    peak = I.reduce(masked, axis=1, combine=I.max_num, init=-I.inf)
    valid = I.any(mask, axis=1)
    origin = I.select(valid, peak, 0.0)
    weights = I.select(mask, I.exp2(masked - origin[:, None],
                                   approximate=True, flush_to_zero=True), 0.0)
    output = I.matmul(I.cast(weights, values.dtype), values, acc=I.f32)
    return I.record(valid=valid, maximum=origin, denominator=I.sum(weights, axis=1),
                    accumulator=I.select(valid[:, None], output, 0.0))


@I.kernel
def selected_block_partials(
    q: I.In[I.f16, ("B", "HQ", "D")],
    k: I.In[I.f16, ("B", "K", "HK", "D")],
    v: I.In[I.f16, ("B", "K", "HK", "V")],
    selected: I.In[I.i32, ("B", "HK", "P")],
    lengths: I.In[I.i32, ("B",)],
    cuts: I.In[I.i32, ("S1",)],
    lse: I.Out[I.f32, ("B", "HQ", "S")],
    partial: I.Out[I.f32, ("B", "HQ", "S", "V")],
    scale: I.f32,
    block: I.Constexpr[I.index] = 32,
):
    """Each occurrence in the selection contributes once. A hole contributes nothing."""
    I.require(k.dim(2) > 0 and q.dim(1) % k.dim(2) == 0)
    I.require(cuts.dim(0) == lse.dim(2) + 1 and block > 0)
    group = q.dim(1) // k.dim(2)
    features = I.indices(I.domain(0, q.dim(2)))
    columns = I.indices(I.domain(0, v.dim(3)))
    for b in I.parallel(q.dim(0)):
        length = I.cast(lengths[b], I.index)
        for kv in I.parallel(k.dim(2)):
            heads = kv * group + I.indices(I.domain(0, group))
            queries = I.gather(q, (b, heads[:, None], features[None, :]), True, I.f16(0))
            for s in I.parallel(lse.dim(2)):
                start = I.cast(cuts[s], I.index)
                end = I.cast(cuts[s + 1], I.index)
                i = I.indices(I.domain(0, (end - start) * block))
                ids = I.gather(selected, (b, kv, start + i // block), True, I.i32(0))
                pos = I.cast(ids, I.index) * block + i % block
                live = (pos >= 0) & (pos < length) & (pos < k.dim(1))
                keys = I.gather(k, (b, pos[:, None], kv, features[None, :]), live[:, None], I.f16(0))
                values = I.gather(v, (b, pos[:, None], kv, columns[None, :]), live[:, None], I.f16(0))
                zero = I.zeros((group,), dtype=I.f32)
                empty = I.record(valid=I.full((group,), False, dtype=I.bool),
                                 maximum=zero, denominator=zero,
                                 accumulator=I.zeros((group, v.dim(3)), dtype=I.f32))
                state = I.region_fold(
                    (keys, values, live), axis=0, summarize=_selected_summary, combine=merge,
                    normalized=True, identity=empty, operands=(queries, scale),
                )
                mass = I.select(state.valid, state.denominator, 1.0)
                logs = I.select(state.valid, state.maximum + I.log(mass) * I.LOG2E, -I.inf)
                inv = 1.0 / mass
                result = I.select(state.valid[:, None], state.accumulator * inv[:, None], 0.0)
                I.scatter_unique(lse, (b, heads, s), logs, valid=True)
                I.scatter_unique(partial, (b, heads[:, None], s, columns[None, :]), result, valid=True)


@I.program
def online_block_sparse_gqa_decode(q, k, v, selected, lengths, cuts, scale,
                                   block: I.Constexpr[I.index] = 32):
    logs = I.workspace(I.f32, (q.dim(0), q.dim(1), cuts.dim(0) - 1))
    parts = I.workspace(I.f32, (q.dim(0), q.dim(1), cuts.dim(0) - 1, v.dim(3)))
    y = I.output(q.dtype, (q.dim(0), q.dim(1), v.dim(3)))
    selected_block_partials(q, k, v, selected, lengths, cuts, logs, parts, scale, block)
    merge_log2_splits(parts, logs, y)
    return y


@I.fn
def _local_projection(keys, rotary, values, active, query, angle, scale):
    dot = I.matmul(query, keys, transpose_rhs=True, acc=I.f32)
    pos = I.matmul(angle, rotary, transpose_rhs=True, acc=I.f32)
    scores = (dot + pos) * (scale * I.LOG2E)
    masked = I.select(active[None, :], scores, -I.inf)
    peak = I.reduce(masked, axis=1, combine=I.max_num, init=-I.inf)
    origin = I.select(peak > -I.inf, peak, 0.0)
    weights = I.select(active[None, :],
                       I.exp2(masked - origin[:, None], approximate=True, flush_to_zero=True), 0.0)
    mass = I.sum(weights, axis=1)
    numerator = I.matmul(I.cast(weights, values.dtype), values, acc=I.f32)
    return I.record(valid=mass > 0.0, maximum=origin, denominator=mass, accumulator=numerator)


@I.kernel
def indexed_latent_fold(
    q: I.In[I.bf16, ("Q", "H", "D")],
    qr: I.In[I.bf16, ("Q", "H", "R")],
    k: I.In[I.bf16, ("K", "D")],
    v: I.In[I.bf16, ("K", "V")],
    kr: I.In[I.bf16, ("K", "R")],
    selected: I.In[I.i32, ("Q", "P")],
    y: I.Out[I.bf16, ("Q", "H", "V")],
    scale: I.f32,
):
    """Each selected occurrence has its own mass. Empty rows publish zero."""
    heads = I.indices(I.domain(0, q.dim(1)))
    features = I.indices(I.domain(0, q.dim(2)))
    angles = I.indices(I.domain(0, qr.dim(2)))
    columns = I.indices(I.domain(0, v.dim(1)))
    pos = I.indices(I.domain(0, selected.dim(1)))
    for t in I.parallel(q.dim(0)):
        ids = I.cast(I.gather(selected, (t, pos), True, I.i32(0)), I.index)
        live = (ids >= 0) & (ids < k.dim(0))
        query = I.gather(q, (t, heads[:, None], features[None, :]), True, I.bf16(0))
        angle = I.gather(qr, (t, heads[:, None], angles[None, :]), True, I.bf16(0))
        keys = I.gather(k, (ids[:, None], features[None, :]), live[:, None], I.bf16(0))
        rotary = I.gather(kr, (ids[:, None], angles[None, :]), live[:, None], I.bf16(0))
        values = I.gather(v, (ids[:, None], columns[None, :]), live[:, None], I.bf16(0))
        zero = I.zeros((q.dim(1),), dtype=I.f32)
        empty = I.record(valid=I.full((q.dim(1),), False, dtype=I.bool),
                         maximum=zero, denominator=zero,
                         accumulator=I.zeros((q.dim(1), v.dim(1)), dtype=I.f32))
        state = I.region_fold(
            (keys, rotary, values, live), axis=0, summarize=_local_projection,
            combine=merge, identity=empty, operands=(query, angle, scale),
        )
        mass = I.select(state.valid, state.denominator, 1.0)
        result = I.fdiv(state.accumulator, mass[:, None], approximate=True, flush_to_zero=True)
        I.scatter_unique(y, (t, heads[:, None], columns[None, :]), I.cast(result, I.bf16), valid=True)
