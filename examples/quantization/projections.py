"""Signed nibble, interleaved two-bit and output-quantized projections."""
import intentdsl as I


@I.fn
def _signed_nibble(raw, lane):
    code = (raw >> I.cast(lane * 4, I.i32)) & 15
    return code - ((code & 8) << 1)


@I.kernel
def weight_only_int4_matmul(
    x: I.In[I.f16, ("M", "K")],
    packed: I.In[I.i32, ("P", "N")],
    scales: I.In[I.f16, ("G", "N")],
    y: I.Out[I.f16, ("M", "N")],
    group_size: I.Constexpr[I.index] = 64,
):
    I.require((packed.dim(0) * 8 >= x.dim(1)) & (scales.dim(0) * group_size >= x.dim(1)))
    k = I.indices(I.domain(0, x.dim(1)))
    for n in I.parallel(packed.dim(1)):
        raw = I.gather(packed, (k // 8, n), True, I.i32(0))
        scale = I.gather(scales, (k // group_size, n), True, I.f16(0))
        w = I.cast(_signed_nibble(raw, k % 8), I.f32) * I.cast(scale, I.f32)
        total = I.contract(I.cast(x[:, :], I.f32), w, axes=((1,), (0,)), acc=I.f32)
        y[:, n] = I.cast(total, I.f16)


@I.kernel
def w4a8_packed_matmul(
    x: I.In[I.i8, ("M", "K")],
    packed: I.In[I.u8, ("N", "P")],
    out: I.Out[I.i32, ("N", "M")],
):
    I.require(packed.dim(1) * 2 >= x.dim(1))
    k = I.indices(I.domain(0, x.dim(1)))
    for n in I.parallel(packed.dim(0)):
        raw = I.gather(packed, (n, k // 2), True, I.u8(0))
        w = _signed_nibble(I.cast(raw, I.i32), k % 2)
        out[n, :] = I.contract(x[:, :], w, axes=((1,), (0,)), acc=I.i32)


@I.kernel
def bitnet_int2_matmul(
    x: I.In[I.i8, ("M", "K")],
    packed: I.In[I.u8, ("N", "P")],
    out: I.Out[I.i32, ("M", "N")],
):
    I.require(packed.dim(1) >= I.ceildiv(x.dim(1), 16) * 4)
    k = I.indices(I.domain(0, x.dim(1)))
    for n in I.parallel(packed.dim(0)):
        raw = I.gather(packed, (n, (k // 16) * 4 + k % 4), True, I.u8(0))
        w = (I.cast(raw, I.i32) >> I.cast(((k // 4) % 4) * 2, I.i32)) & 3
        out[:, n] = I.contract(x[:, :], w, axes=((1,), (0,)), acc=I.i32)


@I.kernel
def quantized_gemm(
    x: I.In[I.f16, ("M", "K")],
    w: I.In[I.f16, ("K", "N")],
    bias: I.In[I.f32, ("N",)],
    residual: I.In[I.f16, ("M", "N")],
    scale: I.In[I.f32, ("N",)],
    out: I.Out[I.i8, ("M", "N")],
):
    for m in I.parallel(x.dim(0)):
        dot = I.contract(x[m, :], w[:, :], axes=((0,), (0,)), acc=I.f32)
        z = I.maximum(dot + bias[:], 0.) + I.cast(residual[m, :], I.f32)
        out[m, :] = I.cast(I.minimum(I.maximum(z / scale[:], -128.), 127.), I.i8)
