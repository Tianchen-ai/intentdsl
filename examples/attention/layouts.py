"""Selected blocks, variable-length sequences and split publication precision."""

import intentdsl as I
from .context import merge_context
from .forward import _scores, _base2_attention, paged_partials, merge_log2_splits


@I.program
def splitk_paged_gqa_decode(q, keys, values, pages, table, lengths, cuts, scale):
    splits = (cuts.dim(0) - 1) // q.dim(0)
    logs = I.workspace(I.f32, (q.dim(0), q.dim(1), splits))
    partial = I.workspace(I.bf16, (q.dim(0), q.dim(1), splits, values.dim(3)))
    y = I.output(I.bf16, (q.dim(0), q.dim(1), values.dim(3)))
    paged_partials(q, keys, values, pages, table, lengths, cuts, logs, partial, scale)
    merge_context(partial, logs, y)
    return y


@I.fn
def _paired_blocks(q, k, v, scale, block):
    size = q.dim(0)
    half = size // 2
    pos = I.indices(I.domain(0, size))
    clean = pos >= half
    group = I.select(clean, pos - half, pos) // block
    same = group[:, None] == group[None, :]
    past = group[:, None] > group[None, :]
    valid = I.select(clean[None, :], past | (clean[:, None] & same), (pos[:, None] < half) & same)
    scores = _scores(q, k, scale * I.LOG2E)
    output, logs = _base2_attention(scores, valid, v)
    return I.cast(output, I.f16)


@I.kernel
def block_causal_attention(
    q: I.In[I.f16, ("B", "T", "H", "D")],
    k: I.In[I.f16, ("B", "T", "H", "D")],
    v: I.In[I.f16, ("B", "T", "H", "V")],
    y: I.Out[I.f16, ("B", "T", "H", "V")],
    scale: I.f32,
    block: I.Constexpr[I.index] = 64,
):
    for b in I.parallel(q.dim(0)):
        for h in I.parallel(q.dim(2)):
            y[b, :, h, :] = _paired_blocks(q[b, :, h, :], k[b, :, h, :], v[b, :, h, :], scale, block)


@I.kernel
def varlen_block_causal_attention(
    q: I.In[I.f16, ("T", "H", "D")],
    k: I.In[I.f16, ("T", "H", "D")],
    v: I.In[I.f16, ("T", "H", "V")],
    offsets: I.In[I.i32, ("BP",)],
    y: I.Out[I.f16, ("T", "H", "V")],
    scale: I.f32,
    block: I.Constexpr[I.index] = 64,
):
    for h in I.parallel(q.dim(1)):
        for b in I.parallel(offsets.dim(0) - 1):
            lo = I.cast(offsets[b], I.index)
            hi = I.cast(offsets[b + 1], I.index)
            y[lo:hi, h, :] = _paired_blocks(q[lo:hi, h, :], k[lo:hi, h, :], v[lo:hi, h, :], scale, block)


@I.fn
def _sparse_scores(query, k, v, b, kv, pos, valid, scale):
    dims = I.indices(I.domain(0, k.dim(3)))
    cols = I.indices(I.domain(0, v.dim(3)))
    keys = I.gather(k, (b, pos[:, None], kv, dims[None, :]), valid[:, None], I.f16(0))
    values = I.gather(v, (b, pos[:, None], kv, cols[None, :]), valid[:, None], I.f16(0))
    scores = _scores(query, keys, scale * I.LOG2E)
    return _base2_attention(scores, valid[None, :], values)


@I.kernel
def native_sparse_attention(
    q: I.In[I.f16, ("B", "T", "HQ", "D")],
    k: I.In[I.f16, ("B", "K", "HK", "D")],
    v: I.In[I.f16, ("B", "K", "HK", "V")],
    selected: I.In[I.i32, ("B", "T", "HK", "P")],
    y: I.Out[I.f16, ("B", "T", "HQ", "V")],
    scale: I.f32,
    block: I.Constexpr[I.index] = 64,
):
    I.require(q.dim(2) % k.dim(2) == 0)
    for b in I.parallel(q.dim(0)):
        for row in I.parallel(q.dim(1)):
            for h in I.parallel(q.dim(2)):
                kv = h // (q.dim(2) // k.dim(2))
                i = I.indices(I.domain(0, selected.dim(3) * block))
                ids = I.gather(selected, (b, row, kv, i // block), True, I.i32(0))
                pos = I.cast(ids, I.index) * block + i % block
                valid = (pos >= 0) & (pos <= row) & (pos < k.dim(1))
                result, lse = _sparse_scores(q[b, row, h, None, :], k, v, b, kv, pos, valid, scale)
                y[b, row, h, :] = I.cast(result[0, :], I.f16)


@I.kernel
def sparse_decode_parts(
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
    I.require((q.dim(1) % k.dim(2) == 0) & (cuts.dim(0) == lse.dim(2) + 1))
    for b in I.parallel(q.dim(0)):
        for h in I.parallel(q.dim(1)):
            for s in I.parallel(lse.dim(2)):
                kv = h // (q.dim(1) // k.dim(2))
                lo, hi = I.cast(cuts[s], I.index), I.cast(cuts[s + 1], I.index)
                i = I.indices(I.domain(0, (hi - lo) * block))
                ids = I.gather(selected, (b, kv, lo + i // block), True, I.i32(0))
                pos = I.cast(ids, I.index) * block + i % block
                valid = (pos >= 0) & (pos < I.cast(lengths[b], I.index)) & (pos < k.dim(1))
                value, logs = _sparse_scores(q[b, h, None, :], k, v, b, kv, pos, valid, scale)
                lse[b, h, s] = logs[0]
                partial[b, h, s, :] = value[0, :]


@I.program
def block_sparse_gqa_decode(q, k, v, selected, lengths, cuts, scale, block: I.Constexpr[I.index] = 32):
    logs = I.workspace(I.f32, (q.dim(0), q.dim(1), cuts.dim(0) - 1))
    parts = I.workspace(I.f32, (q.dim(0), q.dim(1), cuts.dim(0) - 1, v.dim(3)))
    y = I.output(q.dtype, (q.dim(0), q.dim(1), v.dim(3)))
    sparse_decode_parts(q, k, v, selected, lengths, cuts, logs, parts, scale, block)
    merge_log2_splits(parts, logs, y)
    return y


@I.kernel
def varlen_gqa_decode_with_sink_logits(
    q: I.In[I.f16, ("B", "HQ", "D")],
    k: I.In[I.f16, ("K", "HK", "D")],
    v: I.In[I.f16, ("K", "HK", "V")],
    offsets: I.In[I.i32, ("BP",)],
    sink: I.In[I.f32, ("HQ",)],
    y: I.Out[I.f16, ("B", "HQ", "V")],
    logits: I.Out[I.f32, ("B", "HQ", 64)],
    scale: I.f32,
):
    I.require((q.dim(1) % k.dim(1) == 0) & (offsets.dim(0) == q.dim(0) + 1))
    for b in I.parallel(q.dim(0)):
        for h in I.parallel(q.dim(1)):
            kv = h // (q.dim(1) // k.dim(1))
            lo, hi = I.cast(offsets[b], I.index), I.cast(offsets[b + 1], I.index)
            scores = _scores(q[b, h, None, :], k[lo:hi, kv, :], scale * I.LOG2E)
            peak = I.reduce(scores[0, :], axis=0, combine=I.max_num, init=-I.inf)
            mass = I.exp2(scores[0, :] - peak)
            inv = I.f32(1) / (I.sum(mass, axis=0) + sink[h]) if hi > lo else I.f32(0)
            out = I.matmul(I.cast(mass[None, :], I.f16), v[lo:hi, kv, :], acc=I.f32)
            y[b, h, :] = I.cast(out[0, :] * inv, I.f16)
            for block in I.parallel(logits.dim(2)):
                begin = I.minimum(hi - lo, block * 64)
                end = I.minimum(hi - lo, begin + 64)
                logits[b, h, block] = I.max(mass[begin:end], axis=0) * inv if begin < end else I.f32(0)
