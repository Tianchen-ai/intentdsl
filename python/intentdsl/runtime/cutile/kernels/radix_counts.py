@ct.function
def paired_digits(digit):
    # Duplicate each digit in both bytes of a halfword. A pair of keys now
    # occupies one word in the byte order consumed by the shared-memory tile.
    words = ct.unpack_from_bytes(ct.pack_to_bytes(ct.astype(digit, ct.uint16)), ct.uint32)
    return words * ct.astype(0x0101, ct.uint32)


@ct.function
def digit_rows(mask, groups: ct.Constant[int], k: ct.Constant[int]):
    # The low and high halves of the tag domain alternate in memory.
    tile = ct.reshape(ct.bitcast(ct.pack_to_bytes(mask), ct.int8), (groups, 8, k, 2))
    return ct.reshape(ct.permute(tile, (0, 3, 1, 2)), (groups, 16, k))


@ct.function
def radix_groups(keys, active, bins: ct.Constant[int]):
    groups = 4
    k = 128
    # The extraction below discards unused bins inside the 16x16 square.
    # Saturate before narrowing so a negative key or a high byte cannot
    # alias a valid key. Keep any independent pre-conversion mask.
    outside = ct.astype(256, ct.uint32)
    bounded = ct.minimum(ct.astype(keys, ct.uint32), outside)
    upper = ct.where(active, bounded, outside) >> 4
    hi = ct.reshape(paired_digits(upper), (groups, 1, k // 2))
    lo = ct.reshape(paired_digits(keys & 15), (groups, 1, k // 2))

    # Per byte, the high bit changes between x + 127 - d and x + 128 - d
    # exactly where x == d. Both thresholds are independent constants for
    # each tag. No carry or borrow crosses a byte (0 <= x <= 16, d <= 15).
    tags = ct.astype(ct.arange(8, dtype=ct.int32) * 0x01010101 + 0x08000800, ct.uint32)
    tags = ct.reshape(tags, (1, 8, 1))
    bias = ct.astype(0x7f7f7f7f, ct.uint32)
    below = bias - tags
    above = below + ct.astype(0x01010101, ct.uint32)
    left = ~(hi + below) & (hi + above) & ~bias
    right = ~(lo + below) & (lo + above) & ~bias
    a = digit_rows(left, groups, k)
    b = digit_rows(right, groups, k)

    # Matching bytes represent -128. Each match contributes exactly 2**14.
    # Issue the low digit as the left operand and restore major order once.
    product = ct.mma(b, ct.permute(a, (0, 2, 1)), ct.zeros((groups, 16, 16), dtype=ct.int32))
    words = ct.reshape(ct.permute(product, (0, 2, 1)), (groups, 256))
    return ct.extract(words, index=(0, 0), shape=(groups, bins))


@ct.function
def count_radix_tiles(keys, active, bins: ct.Constant[int]):
    return ct.sum(radix_groups(keys, active, bins), axis=0) >> 14
