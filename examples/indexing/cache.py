"""Cache writes with caller-provided unique live slots."""

import intentdsl as I


@I.kernel
def store_cache_plane(
    x: I.In[I.f16, ("T", "H", "D")],
    slots: I.In[I.i32, ("T",)],
    cache: I.InOut[I.f16, ("P", "L", "H", "D")],
):
    heads = I.indices(I.domain(0, x.dim(1)))
    cols = I.indices(I.domain(0, x.dim(2)))
    for token in I.parallel(x.dim(0)):
        slot = I.cast(slots[token], I.index)
        page, index = slot // cache.dim(1), slot % cache.dim(1)
        I.scatter_unique(cache, (page, index, heads[:, None], cols[None, :]),
                         x[token, :, :], valid=True)


@I.program
def separate_cache_updates(key, value, slots, keys, values):
    store_cache_plane(key, slots, keys)
    store_cache_plane(value, slots, values)
    return keys, values


@I.kernel
def paired_cache_updates(
    key: I.In[I.f16, ("T", "H", "D")],
    value: I.In[I.f16, ("T", "H", "D")],
    slots: I.In[I.i32, ("T",)],
    keys: I.InOut[I.f16, ("P", "L", "H", "D")],
    values: I.InOut[I.f16, ("P", "L", "H", "D")],
):
    heads = I.indices(I.domain(0, key.dim(1)))
    cols = I.indices(I.domain(0, key.dim(2)))
    for token in I.parallel(key.dim(0)):
        slot = I.cast(slots[token], I.index)
        page, index = slot // keys.dim(1), slot % keys.dim(1)
        I.scatter_unique(keys, (page, index, heads[:, None], cols[None, :]),
                         key[token, :, :], valid=True)
        I.scatter_unique(values, (page, index, heads[:, None], cols[None, :]),
                         value[token, :, :], valid=True)


@I.kernel
def padded_rope_cache_update(
    packed: I.In[I.f16, ("B", "H", "D")],
    lengths: I.In[I.i32, ("B",)],
    storage: I.InOut[I.f16, ("O", "D")],
    theta: I.f32,
    linear_scale: I.f32,
    kv_heads: I.Constexpr[I.index] = 8,
):
    """Packed Q, K, V. Each length identifies a one-based live position."""
    I.require((kv_heads > 0) & (packed.dim(1) > 2 * kv_heads) & (packed.dim(2) % 2 == 0))
    queries = packed.dim(1) - 2 * kv_heads
    query_rows = packed.dim(0) * queries
    cache_rows = (storage.dim(0) - query_rows) // 2
    pitch = cache_rows // (packed.dim(0) * kv_heads)
    I.require((pitch > 0) & (storage.dim(0) == query_rows + 2 * pitch * kv_heads * packed.dim(0)))
    half = packed.dim(2) // 2
    for b in I.parallel(packed.dim(0)):
        for h in I.parallel(packed.dim(1)):
            for column in I.parallel(packed.dim(2)):
                pos = I.cast(lengths[b], I.index) - 1
                start = query_rows + (b * pitch + pos) * kv_heads
                value = h >= queries + kv_heads
                slot = I.select(value, start + cache_rows + h - queries - kv_heads, start + h - queries)
                row = I.select(h < queries, b * queries + h, slot)
                j = column % half
                exponent = -I.cast(j, I.f32) / I.cast(half, I.f32)
                angle = I.cast(pos, I.f32) * (theta ** exponent) / linear_scale
                c, s = I.cos(angle), I.sin(angle)
                x = I.cast(packed[b, h, j], I.f32)
                y = I.cast(packed[b, h, j + half], I.f32)
                # Queries and cache planes occupy disjoint row ranges. Each
                # (batch, head) pair owns one row, even at equal positions.
                valid = (pos >= 0) & (pos < pitch)
                left = I.select(value, x, x * c - y * s)
                right = I.select(value, y, y * c + x * s)
                result = I.cast(I.select(column < half, left, right), I.f16)
                I.scatter_unique(storage, (row, column), result, valid=valid)
