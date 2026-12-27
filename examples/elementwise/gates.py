"""Gated activations, elementwise records and scalar iteration."""

import intentdsl as I


@I.fn
def tanh_value(value):
    return I.tanh(I.cast(value, I.f32))


@I.fn
def gelu_tanh_value(value):
    value_f32 = I.cast(value, I.f32)
    inner = 0.7978845608028654 * (value_f32 + 0.044715 * value_f32 * value_f32 * value_f32)
    return 0.5 * value_f32 * (1.0 + tanh_value(inner))


@I.kernel
def gelu_tanh(x: I.In[I.f16, ("M", "N")], output: I.Out[I.f16, ("M", "N")]):
    (M, N) = x.shape
    columns = I.domain(0, N)
    for row in I.parallel(M):
        output[row, columns] = I.cast(gelu_tanh_value(x[row, columns]), I.f16)


@I.kernel
def paired_sum_product(x: I.In[I.f32, ("N",)], y: I.In[I.f32, ("N",)], output: I.Out[I.f32, ("N",)]):
    N = x.shape[0]
    for index in I.parallel(N):
        pair = I.record(summed=x[index] + y[index], multiplied=x[index] * y[index])
        output[index] = pair.summed + pair.multiplied


@I.kernel
def integer_log2_floor(values: I.In[I.i32, ("N",)], output: I.Out[I.i32, ("N",)]):
    N = values.shape[0]
    for index in I.parallel(N):
        value = values[index]
        exponent = I.cast(0, I.i32)
        while value > 1:
            value = value // 2
            exponent = exponent + 1
        output[index] = exponent


@I.kernel
def swiglu_backward(
    dc: I.In[I.bf16, ("M", "N")],
    a: I.In[I.bf16, ("M", "N")],
    b: I.In[I.bf16, ("M", "N")],
    da: I.Out[I.bf16, ("M", "N")],
    db: I.Out[I.bf16, ("M", "N")],
):
    (M, N) = dc.shape
    columns = I.domain(0, N)
    for row in I.parallel(M):
        dc_values = I.cast(dc[row, columns], I.f32)
        a_values = I.cast(a[row, columns], I.f32)
        b_values = I.cast(b[row, columns], I.f32)
        sigmoid = I.sigmoid(a_values)
        silu = a_values * sigmoid
        da[row, columns] = I.cast(dc_values * (silu * (1.0 - sigmoid) + sigmoid) * b_values, I.bf16)
        db[row, columns] = I.cast(dc_values * silu, I.bf16)


@I.fn
def sigmoid_helper(values):
    return 1.0 / (1.0 + I.exp(-values))


@I.kernel
def swiglu_forward_helper(
    gate: I.In[I.bf16, ("M", "N")], up: I.In[I.bf16, ("M", "N")], output: I.Out[I.bf16, ("M", "N")]
):
    (M, N) = gate.shape
    columns = I.domain(0, N)
    for row in I.parallel(M):
        gate_values = I.cast(gate[row, columns], I.f32)
        up_values = I.cast(up[row, columns], I.f32)
        output[row, columns] = I.cast(gate_values * sigmoid_helper(gate_values) * up_values, I.bf16)


@I.kernel
def addcmul(
    values: I.In[I.bf16, ("B", "C", "N")],
    weight: I.In[I.bf16, ("B", "C")],
    bias: I.In[I.bf16, ("B", "C")],
    result: I.Out[I.bf16, ("B", "C", "N")],
):
    result[:, :, :] = bias[:, :, None] + values[:, :, :] * weight[:, :, None]


@I.kernel
def silu_and_mul(packed: I.In[I.bf16, ("M", "C")], out: I.Out[I.bf16, ("M", "N")]):
    I.require(packed.dim(1) == 2 * out.dim(1))
    for row in I.parallel(packed.dim(0)):
        n = out.dim(1)
        x = I.cast(packed[row, :n], I.f32)
        up = I.cast(packed[row, n:], I.f32)
        sig = I.fdiv(I.f32(1), 1.0 + I.exp(-x), approximate=True, flush_to_zero=True)
        out[row, :] = I.cast(x * sig * up, I.bf16)


@I.program
def packed_swiglu(packed):
    out = I.output(packed.dtype, (packed.dim(0), packed.dim(1) // 2))
    silu_and_mul(packed, out)
    return out


@I.kernel
def geglu_tanh(packed: I.In[I.f16, ("M", "C")], out: I.Out[I.f16, ("M", "N")]):
    I.require(packed.dim(1) == 2 * out.dim(1))
    for row in I.parallel(packed.dim(0)):
        n = out.dim(1)
        up = I.cast(packed[row, :n], I.f32)
        gate = gelu_tanh_value(packed[row, n:])
        out[row, :] = I.cast(up * gate, I.f16)


@I.program
def packed_geglu(packed):
    out = I.output(packed.dtype, (packed.dim(0), packed.dim(1) // 2))
    geglu_tanh(packed, out)
    return out
