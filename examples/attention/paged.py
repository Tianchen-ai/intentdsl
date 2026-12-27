"""One online fold per group and split, followed by an FP32 split merge."""

import intentdsl as I
from .context import merge_context
from .forward import Partial, _page_panel, merge_log2_splits, merge_splits
from .online import _latent_interval, _latent_logits, _natural_merge, merge, summarize


@I.kernel(dtype_defaults={"Partial": I.f32})
def paged_online_partials(
    q: I.In[I.f16, ("B", "HQ", "D")],
    keys: I.In[I.f16, ("P", "PS", "HK", "D")],
    values: I.In[I.f16, ("P", "PS", "HK", "V")],
    pages: I.In[I.i32, ("BP",)],
    table: I.In[I.i32, ("Entries",)],
    lengths: I.In[I.i32, ("B",)],
    cuts: I.In[I.i32, ("Cuts",)],
    lse: I.Out[I.f32, ("B", "HQ", "Splits")],
    partial: I.Out[Partial, ("B", "HQ", "Splits", "V")],
    scale: I.f32,
):
    I.require(keys.dim(2) > 0 and q.dim(1) % keys.dim(2) == 0)
    I.require(keys.dim(1) > 0 and pages.dim(0) == q.dim(0) + 1)
    I.require(cuts.dim(0) == q.dim(0) * lse.dim(2) + 1)
    group = q.dim(1) // keys.dim(2)
    d = I.indices(I.domain(0, q.dim(2)))
    v = I.indices(I.domain(0, values.dim(3)))
    for b in I.parallel(q.dim(0)):
        origin = I.cast(pages[b], I.index)
        length = I.cast(lengths[b], I.index)
        for s in I.parallel(lse.dim(2)):
            job = b * lse.dim(2) + s
            start = I.cast(cuts[job], I.index)
            end = I.cast(cuts[job + 1], I.index)
            # Bound the read itself so absent physical slots may contain NaNs.
            count = I.maximum(0, I.minimum((end - start) * keys.dim(1),
                                          length - (start - origin) * keys.dim(1)))
            pos = I.indices(I.domain(0, count))
            last = I.full((group,), count - 1, dtype=I.index)
            for kv in I.parallel(keys.dim(2)):
                heads = kv * group + I.indices(I.domain(0, group))
                queries = I.gather(q, (b, heads[:, None], d[None, :]), True, I.f16(0))
                page = I.gather(table, start + pos // keys.dim(1), True, I.i32(0))
                slot = pos % keys.dim(1)
                k = I.gather(keys, (page[:, None], slot[:, None], kv, d[None, :]), True, I.f16(0))
                val = I.gather(values, (page[:, None], slot[:, None], kv, v[None, :]), True, I.f16(0))
                zero = I.zeros((group,), dtype=I.f32)
                empty = I.record(
                    valid=I.full((group,), False, dtype=I.bool),
                    maximum=zero, denominator=zero,
                    accumulator=I.zeros((group, values.dim(3)), dtype=I.f32),
                )
                state = I.region_fold(
                    (k, val, pos), axis=0, summarize=summarize, combine=merge,
                    identity=empty, normalized=True, operands=(queries, last, scale),
                )
                mass = I.select(state.valid, state.denominator, 1.0)
                inv = 1.0 / mass
                logs = I.select(state.valid, state.maximum + I.log(mass) * I.LOG2E, -I.inf)
                result = I.select(state.valid[:, None], state.accumulator * inv[:, None], 0.0)
                I.scatter_unique(lse, (b, heads, s), logs, valid=True)
                I.scatter_unique(partial, (b, heads[:, None], s, v[None, :]),
                                 I.cast(result, Partial), valid=True)


@I.program
def paged_online_decode(q, keys, values, pages, table, lengths, cuts, scale):
    splits = (cuts.dim(0) - 1) // q.dim(0)
    logs = I.workspace(I.f32, (q.dim(0), q.dim(1), splits))
    partial = I.workspace(I.f32, (q.dim(0), q.dim(1), splits, values.dim(3)))
    y = I.output(q.dtype, (q.dim(0), q.dim(1), values.dim(3)))
    paged_online_partials(q, keys, values, pages, table, lengths, cuts, logs, partial, scale)
    merge_log2_splits(partial, logs, y)
    return y


@I.program
def splitk_paged_online_decode(q, keys, values, pages, table, lengths, cuts, scale):
    """FP16 queries and cache, FP32 log masses, BF16 split vectors and output."""
    splits = (cuts.dim(0) - 1) // q.dim(0)
    logs = I.workspace(I.f32, (q.dim(0), q.dim(1), splits))
    partial = I.workspace(I.bf16, (q.dim(0), q.dim(1), splits, values.dim(3)))
    y = I.output(I.bf16, (q.dim(0), q.dim(1), values.dim(3)))
    paged_online_partials(q, keys, values, pages, table, lengths, cuts, logs, partial, scale)
    merge_context(partial, logs, y)
    return y


# A single logical position feeds both projections and the value product.
@I.kernel
def paged_latent_fold(
    q: I.In[I.f16, ("B", "H", "D")],
    qr: I.In[I.f16, ("B", "H", "R")],
    latent: I.In[I.f16, ("P", "PS", "KV", "D")],
    rope: I.In[I.f16, ("P", "PS", "KV", "R")],
    offsets: I.In[I.i32, ("BP",)],
    table: I.In[I.i32, ("Slots",)],
    lengths: I.In[I.i32, ("B",)],
    out: I.Out[I.f16, ("B", "H", "D")],
    scale: I.f32,
):
    I.require(latent.dim(2) > 0 and q.dim(1) % latent.dim(2) == 0)
    I.require(latent.dim(1) > 0 and offsets.dim(0) == q.dim(0) + 1)
    group = q.dim(1) // latent.dim(2)
    d = I.indices(I.domain(0, q.dim(2)))
    r = I.indices(I.domain(0, qr.dim(2)))
    for b in I.parallel(q.dim(0)):
        origin = I.cast(offsets[b], I.index)
        length = I.cast(lengths[b], I.index)
        pos = I.indices(I.domain(0, length))
        last = I.full((group,), length - 1, dtype=I.index)
        for kv in I.parallel(latent.dim(2)):
            heads = kv * group + I.indices(I.domain(0, group))
            query = I.gather(q, (b, heads[:, None], d[None, :]), True, I.f16(0))
            angle = I.gather(qr, (b, heads[:, None], r[None, :]), True, I.f16(0))
            keys = _page_panel(latent, table, origin, pos, kv)
            rotary = _page_panel(rope, table, origin, pos, kv)
            zero = I.zeros((group,), dtype=I.f32)
            empty = I.record(valid=I.full((group,), False, dtype=I.bool), maximum=zero,
                             denominator=zero, accumulator=I.zeros((group, q.dim(2)), dtype=I.f32))
            state = I.region_fold(
                (keys, rotary, pos), axis=0, summarize=_latent_interval, combine=merge,
                identity=empty, normalized=True, operands=(query, angle, last, scale),
            )
            mass = I.select(state.valid, state.denominator, 1.0)
            value = I.fdiv(state.accumulator, mass[:, None], approximate=True, flush_to_zero=True)
            I.scatter_unique(out, (b, heads[:, None], d[None, :]), I.cast(value, I.f16), valid=True)


@I.fn
def _latent_split(content, rotary, pos, query, angle, last, scale):
    scores = _latent_logits(content, rotary, query, angle) * scale
    member = pos[None, :] <= last[:, None]
    masked = I.select(member, scores, -I.inf)
    valid = I.any(member, axis=1)
    maximum = I.select(valid, I.reduce(masked, axis=1, combine=I.max_num, init=-I.inf), 0.0)
    weight = I.select(member, I.exp(masked - maximum[:, None]), 0.0)
    value = I.matmul(I.cast(weight, content.dtype), content, acc=I.f32)
    return I.record(valid=valid, maximum=maximum, mass=I.sum(weight, axis=1),
                    value=I.select(valid[:, None], value, 0.0))


@I.kernel
def paged_latent_summaries(
    q: I.In[I.f16, ("B", "H", "D")],
    qr: I.In[I.f16, ("B", "H", "R")],
    latent: I.In[I.f16, ("P", "PS", "KV", "D")],
    rope: I.In[I.f16, ("P", "PS", "KV", "R")],
    offsets: I.In[I.i32, ("BP",)],
    table: I.In[I.i32, ("Slots",)],
    lengths: I.In[I.i32, ("B",)],
    logs: I.Out[I.f32, ("B", "H", "S")],
    partial: I.Out[I.f32, ("B", "H", "S", "D")],
    scale: I.f32,
):
    I.require(latent.dim(2) > 0 and q.dim(1) % latent.dim(2) == 0)
    I.require(latent.dim(1) > 0 and offsets.dim(0) == q.dim(0) + 1 and logs.dim(2) > 0)
    group = q.dim(1) // latent.dim(2)
    d = I.indices(I.domain(0, q.dim(2)))
    r = I.indices(I.domain(0, qr.dim(2)))
    for b in I.parallel(q.dim(0)):
        origin = I.cast(offsets[b], I.index)
        length = I.cast(lengths[b], I.index)
        pitch = I.ceildiv(length, logs.dim(2))
        for s in I.parallel(logs.dim(2)):
            start = s * pitch
            count = I.maximum(0, I.minimum(pitch, length - start))
            pos = I.indices(I.domain(0, count))
            last = I.full((group,), count - 1, dtype=I.index)
            for kv in I.parallel(latent.dim(2)):
                heads = kv * group + I.indices(I.domain(0, group))
                query = I.gather(q, (b, heads[:, None], d[None, :]), True, I.f16(0))
                angle = I.gather(qr, (b, heads[:, None], r[None, :]), True, I.f16(0))
                keys = _page_panel(latent, table, origin, start + pos, kv)
                rotary = _page_panel(rope, table, origin, start + pos, kv)
                zero = I.zeros((group,), dtype=I.f32)
                empty = I.record(valid=I.full((group,), False, dtype=I.bool), maximum=zero,
                                 mass=zero, value=I.zeros((group, q.dim(2)), dtype=I.f32))
                state = I.region_fold(
                    (keys, rotary, pos), axis=0, summarize=_latent_split, combine=_natural_merge,
                    identity=empty, normalized=True, operands=(query, angle, last, scale),
                )
                mass = I.select(state.valid, state.mass, 1.0)
                value = I.select(state.valid[:, None], state.value / mass[:, None], 0.0)
                lse = I.select(state.valid, state.maximum + I.log(mass), -I.inf)
                I.scatter_unique(partial, (b, heads[:, None], s, d[None, :]), value, valid=True)
                I.scatter_unique(logs, (b, heads, s), lse, valid=True)


@I.program
def paged_latent_split(q, qr, latent, rope, offsets, table, lengths, scale, splits: I.Constexpr[I.index] = 8):
    logs = I.workspace(I.f32, (q.dim(0), q.dim(1), splits))
    partial = I.workspace(I.f32, (q.dim(0), q.dim(1), splits, q.dim(2)))
    out = I.output(q.dtype, q.shape)
    paged_latent_summaries(q, qr, latent, rope, offsets, table, lengths, logs, partial, scale)
    merge_splits(partial, logs, out)
    return out
