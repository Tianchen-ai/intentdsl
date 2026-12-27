"""Contractions over windows, explicit sparse metadata and block-scaled values."""

import intentdsl as I


@I.kernel
def block_sparse_matmul(
    a: I.In[I.f16, ("M", "K")],
    b: I.In[I.f16, ("K", "N")],
    enabled: I.In[I.u8, ("MB", "NB", "KB")],
    out: I.Out[I.f16, ("M", "N")],
):
    I.require((a.dim(0) % enabled.dim(0) == 0) & (b.dim(1) % enabled.dim(1) == 0))
    I.require(a.dim(1) % enabled.dim(2) == 0)
    m, n, k = a.dim(0) // enabled.dim(0), b.dim(1) // enabled.dim(1), a.dim(1) // enabled.dim(2)
    for i in I.parallel(enabled.dim(0)):
        for j in I.parallel(enabled.dim(1)):
            acc = I.zeros((m, n), dtype=I.f32)
            for l in I.ordered(enabled.dim(2)):
                lhs = a[i * m : (i + 1) * m, l * k : (l + 1) * k]
                rhs = b[l * k : (l + 1) * k, j * n : (j + 1) * n]
                product = (
                    I.matmul(lhs, rhs, acc=I.f32) if enabled[i, j, l] != 0 else I.zeros((m, n), dtype=I.f32)
                )
                acc = acc + product
            out[i * m : (i + 1) * m, j * n : (j + 1) * n] = I.cast(acc, I.f16)


@I.kernel
def sparse_2to4_gemm(
    a: I.In[I.f16, ("M", "KC")],
    metadata: I.In[I.i16, ("M", "KE")],
    b: I.In[I.f16, ("K", "N")],
    out: I.Out[I.f32, ("M", "N")],
):
    I.require((a.dim(1) * 2 == b.dim(0)) & (metadata.dim(1) * 16 == b.dim(0)))
    rows = I.indices(I.domain(0, a.dim(0)))
    group = I.indices(I.domain(0, b.dim(0) // 4))
    word = I.gather(metadata, (rows[:, None], group[None, :] // 4), True, I.i16(0))
    pair = I.cast(word, I.i32) >> I.cast((group[None, :] % 4) * 4, I.i32)
    pos = I.record(first=I.cast(pair & 3, I.index), second=I.cast((pair >> 2) & 3, I.index))
    out[:, :] = I.sparse_contract(a[:, :], pos, b[:, :], format=I.sparse_2_4, acc_dtype=I.f32)


@I.kernel
def conv2d_nhwc(
    x: I.In[I.f16, ("B", "H", "W", "C")],
    weight: I.In[I.f16, ("R", "S", "C", "N")],
    y: I.Out[I.f16, ("B", "H", "W", "N")],
):
    col = I.indices(I.domain(0, x.dim(2)))
    c = I.indices(I.domain(0, x.dim(3)))
    for b in I.parallel(x.dim(0)):
        for row in I.parallel(x.dim(1)):
            result = I.zeros((x.dim(2), weight.dim(3)), dtype=I.f32)
            for tap in I.ordered(weight.dim(0) * weight.dim(1)):
                r, s = tap // weight.dim(1), tap % weight.dim(1)
                i, j = row + r - weight.dim(0) // 2, col + s - weight.dim(1) // 2
                valid = (i >= 0) & (i < x.dim(1)) & (j >= 0) & (j < x.dim(2))
                panel = I.gather(x, (b, i, j[:, None], c[None, :]), valid[:, None], I.f16(0))
                result = result + I.matmul(panel, weight[r, s, :, :], acc=I.f32)
            y[b, row, :, :] = I.cast(result, I.f16)


@I.kernel
def deepgemm_fp8_2xacc(
    a: I.In[I.f8e4m3fn, ("M", "G", "Width")],
    b: I.In[I.f8e4m3fn, ("N", "G", "Width")],
    sa: I.In[I.f32, ("M", "G")],
    sb: I.In[I.f32, ("NB", "G")],
    y: I.Out[I.bf16, ("M", "N")],
):
    width = b.dim(2)
    I.require(b.dim(0) == sb.dim(0) * width)
    for j in I.parallel(sb.dim(0)):
        acc = I.zeros((a.dim(0), width), dtype=I.f32)
        for g in I.ordered(a.dim(1)):
            partial = I.matmul(
                a[:, g, :], b[j * width : (j + 1) * width, g, :], transpose_rhs=True, acc=I.f32
            )
            acc = acc + partial * (sa[:, g][:, None] * sb[j, g])
        y[:, j * width : (j + 1) * width] = I.cast(acc, I.bf16)


@I.kernel
def dequant_bf16_fp4_matmul(
    x: I.In[I.bf16, ("M", "K")],
    packed: I.In[I.u8, ("N", "P")],
    y: I.Out[I.bf16, ("M", "N")],
):
    I.require((x.dim(1) == packed.dim(1) * 2) & (x.dim(1) % 4 == 0))
    n = I.indices(I.domain(0, packed.dim(0)))[:, None]
    k = I.indices(I.domain(0, x.dim(1)))[None, :]
    hi = I.gather(packed, (n, k // 4 * 2), True, I.u8(0))
    lo = I.gather(packed, (n, k // 4 * 2 + 1), True, I.u8(0))
    word = (I.cast(hi, I.i32) << 8) | I.cast(lo, I.i32)
    pos = k % 4
    bits = I.select(
        pos == 3,
        ((word << 1) & 32768) | ((word >> 3) & 384) | ((word >> 7) & 64),
        word << I.cast(pos * 3, I.i32),
    )
    code = (bits >> 6) & 7
    magnitude = I.select(
        code < 5, I.cast(code, I.f32) * 0.5, I.select(code == 5, 3.0, I.select(code == 6, 4.0, 6.0))
    )
    values = I.cast(I.select((bits & 32768) != 0, -magnitude, magnitude), I.bf16)
    y[:, :] = I.cast(I.matmul(x[:, :], values, transpose_rhs=True, acc=I.f32), I.bf16)
