"""Portable matrix, normalization, and packed-record programs."""
import intentdsl as I

T = I.DType("T", floating=True)


@I.kernel(dtype_defaults={"T": I.f32})
def linear(
    x: I.In[T, ("M", "K")],
    w: I.In[T, ("N", "K")],
    out: I.Out[T, ("M", "N")],
):
    out[:, :] = I.cast(I.contract(x[:, :], w[:, :], axes=((1,), (1,)), acc=I.f32), T)


@I.kernel(dtype_defaults={"T": I.f32})
def rms_norm_unweighted(
    x: I.In[T, ("M", "N")],
    out: I.Out[T, ("M", "N")],
    inv_c: I.f32,
    eps: I.f32,
):
    for r in I.parallel(x.dim(0)):
        u = I.cast(x[r, :], I.f32)
        s = I.sum(u * u, axis=0, acc=I.f32)
        out[r, :] = I.cast(u * I.rsqrt(s * inv_c + eps), T)


@I.kernel
def shifted_exp_and_mass(
    x: I.In[I.f32, ("M", "N")],
    shifted: I.Out[I.f32, ("M", "N")],
    total: I.Out[I.f32, ("M",)],
    peak: I.f32,
):
    for r in I.parallel(x.dim(0)):
        values = I.exp(x[r, :] - peak, approximate=True)
        shifted[r, :] = values
        total[r] = I.sum(values, axis=0, acc=I.f32)


@I.fn
def q8_fields(row):
    # GGML uses the sign of the first element of greatest magnitude.
    magnitude, pos = I.arg_reduce.max(I.abs(row), axis=0)
    inv = I.f32(-127) / row[pos] if magnitude > 0 else I.f32(0)
    scale = I.f32(1) / inv if magnitude > 0 else I.f32(0)
    codes = I.cast(I.minimum(I.maximum(I.rint(row * inv), -128), 127), I.i32)
    sums = I.sum(I.reshape(codes, (16, 16)), axis=1)
    return scale, codes, sums


@I.kernel(fast_math=False)
def q8_quantize(x: I.In[I.f32, ("G", 256)], out: I.Out[I.u8, ("G", 292)]):
    for g in I.parallel(x.dim(0)):
        scale, codes, sums = q8_fields(x[g, :])
        shifts = I.cast(I.indices(I.domain(0, 4)) * 8, I.u32)
        out[g, :4] = I.cast(I.bitcast(scale, I.u32) >> shifts, I.u8)
        out[g, 4:260] = I.bitcast(I.cast(codes, I.i8), I.u8)
        # Each signed sum is stored little-endian, regardless of host ISA.
        out[g, 260:292:2] = I.cast(sums, I.u8)
        out[g, 261:292:2] = I.cast(sums >> 8, I.u8)


@I.fn
def half_at(records, n, g, offset):
    lo = I.cast(records[n, g, offset], I.u16)
    hi = I.cast(records[n, g, offset + 1], I.u16)
    bits = lo | (hi << 8)
    return I.cast(I.bitcast(bits, I.f16), I.f32)


@I.fn
def q4_fields(records, n, g):
    # Each Q4_K group of 32 has a 6-bit scale and minimum in the 12-byte header field.
    group = I.indices(I.domain(0, 8))
    lo = I.cast(I.gather(records, (n, g, 4 + group % 4), True, I.u8(0)), I.i32)
    hi = I.cast(I.gather(records, (n, g, 8 + group % 4), True, I.u8(0)), I.i32)
    extra = I.cast(I.gather(records, (n, g, 12 + group % 4), True, I.u8(0)), I.i32)
    scales = I.select(group < 4, lo & 63, ((lo >> 6) << 4) | (extra & 15))
    minima = I.select(group < 4, hi & 63, ((hi >> 6) << 4) | (extra >> 4))
    j = I.indices(I.domain(0, 256))
    byte = 16 + (j // 64) * 32 + j % 32
    packed = I.cast(I.gather(records, (n, g, byte), True, I.u8(0)), I.i32)
    weights = (packed >> I.cast((j // 32 % 2) * 4, I.i32)) & 15
    return scales, minima, weights


@I.kernel(fast_math=False)
def q4_dequantize(
    records: I.In[I.u8, ("N", "G", 144)],
    out: I.Out[I.f32, ("N", "G", 256)],
):
    for n in I.parallel(records.dim(0)):
        for g in I.parallel(records.dim(1)):
            scales, minima, weights = q4_fields(records, n, g)
            d = half_at(records, n, g, 0) * I.cast(scales, I.f32)
            bias = half_at(records, n, g, 2) * I.cast(minima, I.f32)
            values = I.cast(I.reshape(weights, (8, 32)), I.f32)
            out[n, g, :] = I.reshape(d[:, None] * values - bias[:, None], (256,))


@I.fn
def block_dot(records, n, g, scale, codes, sums):
    scales, minima, weights = q4_fields(records, n, g)
    dots = I.sum(I.reshape(weights * codes, (8, 32)), axis=1)
    totals = I.sum(I.reshape(sums, (8, 2)), axis=1)
    positive = half_at(records, n, g, 0) * I.cast(I.sum(scales * dots, axis=0), I.f32)
    negative = half_at(records, n, g, 2) * I.cast(I.sum(minima * totals, axis=0), I.f32)
    return scale * (positive - negative)


@I.kernel(fast_math=False)
def q4_projection_batched(
    records: I.In[I.u8, ("N", "G", 144)],
    x: I.In[I.f32, ("M", "G", 256)],
    out: I.Out[I.f32, ("M", "N")],
):
    for m in I.parallel(x.dim(0)):
        parts = I.buffer((records.dim(0), records.dim(1)), I.f32)
        for g in I.parallel(records.dim(1)):
            scale, codes, sums = q8_fields(x[m, g, :])
            for n in I.parallel(records.dim(0)):
                parts[n, g] = block_dot(records, n, g, scale, codes, sums)
        out[m, :] = I.sum(parts[:, :], axis=1)


@I.kernel(fast_math=False)
def q4_dot(
    records: I.In[I.u8, ("N", "G", 144)],
    act: I.In[I.u8, ("G", 292)],
    out: I.Out[I.f32, ("N",)],
):
    for n in I.parallel(records.dim(0)):
        parts = I.buffer((records.dim(1),), I.f32)
        for g in I.parallel(records.dim(1)):
            shifts = I.cast(I.indices(I.domain(0, 4)) * 8, I.u32)
            scale = I.bitcast(I.sum(I.cast(act[g, :4], I.u32) << shifts, axis=0), I.f32)
            codes = I.cast(I.bitcast(act[g, 4:260], I.i8), I.i32)
            lo = I.cast(act[g, 260:292:2], I.u16)
            hi = I.cast(act[g, 261:292:2], I.u16)
            sums = I.cast(I.bitcast(lo | (hi << 8), I.i16), I.i32)
            parts[g] = block_dot(records, n, g, scale, codes, sums)
        out[n] = I.sum(parts[:], axis=0)
