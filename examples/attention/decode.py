"""Head-group and page-table projections with author-owned split workspaces."""

import intentdsl as I
from .._types import Element
from .forward import merge_splits, _base2_attention, _scores, _page_panel


@I.kernel
def continuous_gqa_decode(
    q: I.In[I.f16, ("B", "HQ", "D")],
    k: I.In[I.f16, ("B", "K", "HK", "D")],
    v: I.In[I.f16, ("B", "K", "HK", "V")],
    mask: I.In[I.u8, ("B", "K", "HK")],
    y: I.Out[I.f16, ("B", "HQ", "V")],
    scale: I.f32,
):
    I.require(q.dim(1) % k.dim(2) == 0)
    for b in I.parallel(q.dim(0)):
        for h in I.parallel(q.dim(1)):
            group = h // (q.dim(1) // k.dim(2))
            valid = mask[b, :, group] != I.u8(0)
            scores = _scores(q[b, h, None, :], k[b, :, group, :], scale * I.LOG2E)
            output, logs = _base2_attention(scores, valid[None, :], v[b, :, group, :])
            y[b, h, :] = I.cast(output[0, :], I.f16)


@I.kernel
def paged_gqa_decode_attention(
    q: I.In[I.f16, ("B", "HQ", "D")],
    k: I.In[I.f16, ("P", "PS", "HK", "D")],
    v: I.In[I.f16, ("P", "PS", "HK", "V")],
    offsets: I.In[I.i32, ("BP",)],
    pages: I.In[I.i32, ("Slots",)],
    lengths: I.In[I.i32, ("B",)],
    y: I.Out[I.f16, ("B", "HQ", "V")],
    scale: I.f32,
):
    I.require((q.dim(1) % k.dim(2) == 0) & (offsets.dim(0) == q.dim(0) + 1))
    for b in I.parallel(q.dim(0)):
        pos = I.indices(I.domain(0, I.cast(lengths[b], I.index)))
        origin = I.cast(offsets[b], I.index)
        for h in I.parallel(q.dim(1)):
            kv = h // (q.dim(1) // k.dim(2))
            keys = _page_panel(k, pages, origin, pos, kv)
            values = _page_panel(v, pages, origin, pos, kv)
            scores = _scores(q[b, h, None, :], keys, scale * I.LOG2E)
            value, log_mass = _base2_attention(scores, True, values)
            y[b, h, :] = I.cast(value[0, :], I.f16)


@I.kernel
def paged_mla_decode(
    q: I.In[I.f16, ("B", "HQ", "D")],
    qr: I.In[I.f16, ("B", "HQ", "R")],
    k: I.In[I.f16, ("P", "PS", "HK", "D")],
    kr: I.In[I.f16, ("P", "PS", "HK", "R")],
    offsets: I.In[I.i32, ("BP",)],
    pages: I.In[I.i32, ("Slots",)],
    lengths: I.In[I.i32, ("B",)],
    y: I.Out[I.f16, ("B", "HQ", "D")],
    scale: I.f32,
):
    I.require((q.dim(1) % k.dim(2) == 0) & (offsets.dim(0) == q.dim(0) + 1))
    for b in I.parallel(q.dim(0)):
        pos = I.indices(I.domain(0, I.cast(lengths[b], I.index)))
        origin = I.cast(offsets[b], I.index)
        for h in I.parallel(q.dim(1)):
            kv = h // (q.dim(1) // k.dim(2))
            keys = _page_panel(k, pages, origin, pos, kv)
            rope = _page_panel(kr, pages, origin, pos, kv)
            dot = I.matmul(q[b, h, None, :], keys, transpose_rhs=True, acc=I.f32)
            rotary = I.matmul(qr[b, h, None, :], rope, transpose_rhs=True, acc=I.f32)
            value, logs = _base2_attention((dot + rotary) * (scale * I.LOG2E), True, keys)
            y[b, h, :] = I.cast(value[0, :], I.f16)


@I.kernel
def flash_varlen_gqa_prefill(
    q: I.In[I.f16, ("T", "HQ", "D")],
    k: I.In[I.f16, ("T", "HK", "D")],
    v: I.In[I.f16, ("T", "HK", "V")],
    lengths: I.In[I.i32, ("B",)],
    offsets: I.In[I.i32, ("BP",)],
    y: I.Out[I.f16, ("T", "HQ", "V")],
    scale: I.f32,
):
    I.require((q.dim(1) % k.dim(1) == 0) & (offsets.dim(0) == lengths.dim(0) + 1))
    for b in I.parallel(lengths.dim(0)):
        lo = I.cast(offsets[b], I.index)
        hi = lo + I.cast(lengths[b], I.index)
        pos = I.indices(I.domain(lo, hi))
        for h in I.parallel(q.dim(1)):
            kv = h // (q.dim(1) // k.dim(1))
            scores = _scores(q[lo:hi, h, :], k[lo:hi, kv, :], scale * I.LOG2E)
            valid = pos[:, None] >= pos[None, :]
            value, mass = _base2_attention(scores, valid, v[lo:hi, kv, :])
            y[lo:hi, h, :] = I.cast(value, I.f16)


@I.kernel(dtype_defaults={"Element": I.bf16})
def grouped_partials(
    q: I.In[Element, ("B", "H", 1, "D")],
    keys: I.In[Element, ("B", "KV", "T", "D")],
    values: I.In[Element, ("B", "KV", "T", "V")],
    logs: I.Out[I.f32, ("B", "H", "S")],
    partial: I.Out[Element, ("B", "H", "S", "V")],
    scale: I.f32,
    span: I.Constexpr[I.index] = 256,
):
    for b in I.parallel(q.dim(0)):
        for h in I.parallel(q.dim(1)):
            kv = h // (q.dim(1) // keys.dim(1))
            for s in I.parallel(logs.dim(2)):
                lo = s * span
                scores = _scores(q[b, h, :, :], keys[b, kv, lo : lo + span, :], scale * I.LOG2E)
                result, mass = _base2_attention(scores, True, values[b, kv, lo : lo + span, :])
                partial[b, h, s, :] = I.cast(result[0, :], Element)
                logs[b, h, s] = mass[0]


@I.fn
def _merge_base2(partials, logs):
    peak = I.reduce(logs, axis=0, combine=I.max_num, init=-I.inf)
    present = peak > -I.inf
    weights = I.exp2(logs - I.select(present, peak, 0.0), approximate=True, flush_to_zero=True)
    numerator = I.sum(weights[:, None] * I.cast(partials, I.f32), axis=0)
    mass = I.select(present, I.sum(weights, axis=0), 1.0)
    inv = I.fdiv(I.f32(1), mass, approximate=True, flush_to_zero=True)
    return numerator * inv


@I.kernel(dtype_defaults={"Element": I.bf16})
def merge_context_exp2(
    partial: I.In[Element, ("B", "H", "S", "D")],
    logs: I.In[I.f32, ("B", "H", "S")],
    out: I.Out[Element, ("B", "H", "D")],
):
    """Merge log2 partials with explicit SFU and reciprocal permissions."""
    for b in I.parallel(logs.dim(0)):
        for h in I.parallel(logs.dim(1)):
            value = _merge_base2(partial[b, h, :, :], logs[b, h, :])
            out[b, h, :] = I.cast(value, Element)


@I.kernel(dtype_defaults={"Element": I.bf16})
def merge_grouped(
    partial: I.In[Element, ("B", "H", "S", "D")],
    logs: I.In[I.f32, ("B", "H", "S")],
    out: I.Out[Element, ("B", "H", 1, "D")],
):
    for b in I.parallel(logs.dim(0)):
        for h in I.parallel(logs.dim(1)):
            value = _merge_base2(partial[b, h, :, :], logs[b, h, :])
            out[b, h, 0, :] = I.cast(value, Element)


@I.program
def grouped_flash_decode(q, k, v, scale, span: I.Constexpr[I.index] = 256):
    logs = I.workspace(I.f32, (q.dim(0), q.dim(1), I.ceildiv(k.dim(2), span)))
    partial = I.workspace(q.dtype, (q.dim(0), q.dim(1), I.ceildiv(k.dim(2), span), v.dim(3)))
    out = I.output(q.dtype, (q.dim(0), q.dim(1), 1, v.dim(3)))
    grouped_partials(q, k, v, logs, partial, scale, span)
    merge_grouped(partial, logs, out)
    return out


@I.kernel(dtype_defaults={"Element": I.f16})
def latent_partials(
    q: I.In[Element, ("B", "H", "C")],
    qr: I.In[Element, ("B", "H", "R")],
    latent: I.In[Element, ("P", "PS", "KV", "C")],
    rope: I.In[Element, ("P", "PS", "KV", "R")],
    pages: I.In[I.i32, ("BP",)],
    table: I.In[I.i32, ("Slots",)],
    lengths: I.In[I.i32, ("B",)],
    logs: I.Out[I.f32, ("B", "H", "S")],
    partial: I.Out[I.f32, ("B", "H", "S", "C")],
    scale: I.f32,
):
    for b in I.parallel(q.dim(0)):
        length = I.cast(lengths[b], I.index)
        pitch = I.ceildiv(length, logs.dim(2))
        origin = I.cast(pages[b], I.index)
        for h in I.parallel(q.dim(1)):
            kv = h // (q.dim(1) // latent.dim(2))
            for s in I.parallel(logs.dim(2)):
                lo = s * pitch
                hi = I.minimum(lo + pitch, length)
                pos = I.indices(I.domain(lo, hi))
                content = _page_panel(latent, table, origin, pos, kv)
                rotary = _page_panel(rope, table, origin, pos, kv)
                scores = (
                    I.sum(I.cast(q[b, h, :], I.f32) * I.cast(content, I.f32), axis=1)
                    + I.sum(I.cast(qr[b, h, :], I.f32) * I.cast(rotary, I.f32), axis=1)
                ) * scale
                peak = I.reduce(scores, axis=0, combine=I.max_num, init=-I.inf)
                weights = I.exp(scores - peak)
                mass = I.sum(weights, axis=0)
                inv = I.f32(1) / mass if lo < hi else I.f32(0)
                partial[b, h, s, :] = (
                    I.sum(
                        I.cast(content, I.f32) * I.cast(I.cast(weights[:, None], Element), I.f32),
                        axis=0,
                    )
                    * inv
                )
                logs[b, h, s] = peak + I.log(mass) if lo < hi else -I.inf


@I.program
def paged_mla_decode_partials(
    q, qr, latent, rope, pages, table, lengths, scale, splits: I.Constexpr[I.index] = 8
):
    logs = I.workspace(I.f32, (q.dim(0), q.dim(1), splits))
    partial = I.workspace(I.f32, (q.dim(0), q.dim(1), splits, q.dim(2)))
    out = I.output(q.dtype, q.shape)
    latent_partials(q, qr, latent, rope, pages, table, lengths, logs, partial, scale)
    merge_splits(partial, logs, out)
    return out
