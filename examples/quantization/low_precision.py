"""Explicit narrowing and grouped four-bit formats."""

import intentdsl as I


@I.kernel
def fp8_e5m2_matmul(
    a: I.In[I.f8e5m2, ("M", "K")], b: I.In[I.f8e5m2, ("N", "K")], out: I.Out[I.f8e5m2, ("M", "N")]
):
    product = I.matmul(a[:, :], b[:, :], transpose_rhs=True, acc=I.f32)
    out[:, :] = I.cast(product, I.f8e5m2)


@I.fn
def _e2m1(x):
    a = I.maximum(x, -x)
    code = I.select(a > 0.25, I.i32(1), I.i32(0))
    code = I.select(a >= 0.75, I.i32(2), code)
    code = I.select(a > 1.25, I.i32(3), code)
    code = I.select(a >= 1.75, I.i32(4), code)
    code = I.select(a > 2.5, I.i32(5), code)
    code = I.select(a >= 3.5, I.i32(6), code)
    code = I.select(a > 5.0, I.i32(7), code)
    return code | ((I.bitcast(x, I.i32) >> 28) & 8)


@I.kernel(fast_math=False)
def nvfp4_quantize(
    x: I.In[I.bf16, ("M", "N")],
    global_scale: I.In[I.f32, (1,)],
    packed: I.InOut[I.u8, ("M", "P")],
    scales: I.InOut[I.u8, ("MT", "NT", 32, 4, 4)],
):
    I.require((x.dim(0) == scales.dim(0) * 128) & (x.dim(1) == scales.dim(1) * 64))
    I.require(packed.dim(1) * 2 == x.dim(1))
    for row in I.parallel(x.dim(0)):
        for g in I.parallel(x.dim(1) // 16):
            block = I.cast(x[row, g * 16 : (g + 1) * 16], I.f32)
            maximum = I.max(I.maximum(block, -block), axis=0)
            scale = I.cast(I.maximum((maximum / 6.0) * global_scale[0], 1.5258789e-5), I.f8e4m3fn)
            # The row and group digits are permuted, with every digit
            # published once. The two shape requirements exclude padding.
            I.scatter_unique(scales, (row // 128, g // 4, row % 32, (row % 128) // 32, g % 4),
                             I.bitcast(scale, I.u8), valid=True)
            codes = I.reshape(_e2m1(block * (global_scale[0] / I.cast(scale, I.f32))), (8, 2))
            packed[row, g * 8 : (g + 1) * 8] = I.cast(codes[:, 0] | (codes[:, 1] << 4), I.u8)
