"""Boolean, residual and ordered online row statistics."""

import intentdsl as I


@I.kernel
def row_boolean_reduction(shape_source: I.In[I.f32, ("M", "N")], output: I.Out[I.i32, ("M",)]):
    (M, N) = shape_source.shape
    columns = I.domain(0, N)
    for row in I.parallel(M):
        column_indices = I.indices(columns)
        contains_origin = column_indices == 0
        stays_nonnegative = column_indices >= 0
        any_origin = I.any(contains_origin, axis=0)
        all_nonnegative = I.all(stays_nonnegative, axis=0)
        encoded = I.cast(any_origin, I.i32) + 2 * I.cast(all_nonnegative, I.i32)
        output[row] = encoded


@I.kernel
def fused_add_rms_norm(
    x: I.In[I.bf16, ("M", "N")],
    residual: I.In[I.bf16, ("M", "N")],
    weight: I.In[I.bf16, ("N",)],
    normalized: I.Out[I.bf16, ("M", "N")],
    residual_out: I.Out[I.bf16, ("M", "N")],
    inverse_features: I.f32,
    epsilon: I.f32,
    weight_offset: I.f32,
):
    (M, N) = x.shape
    columns = I.domain(0, N)
    for row in I.parallel(M):
        summed = I.cast(I.cast(x[row, columns], I.f32) + I.cast(residual[row, columns], I.f32), I.bf16)
        residual_out[row, columns] = summed
        summed_f32 = I.cast(summed, I.f32)
        mean_square = I.sum(summed_f32 * summed_f32, axis=0) * inverse_features
        normalized[row, columns] = I.cast(
            summed_f32 * I.rsqrt(mean_square + epsilon) * (I.cast(weight[columns], I.f32) + weight_offset),
            I.bf16,
        )


@I.fn
def merge_softmax_summary(lhs, rhs):
    valid = lhs.valid | rhs.valid
    maximum = I.select(lhs.valid, lhs.maximum, rhs.maximum)
    maximum = I.select(rhs.valid, I.maximum(maximum, rhs.maximum), maximum)
    lhs_maximum = I.select(lhs.valid, lhs.maximum, maximum)
    rhs_maximum = I.select(rhs.valid, rhs.maximum, maximum)
    lhs_scale = I.select(lhs.valid, I.exp(lhs_maximum - maximum), 0.0)
    rhs_scale = I.select(rhs.valid, I.exp(rhs_maximum - maximum), 0.0)
    return I.record(
        valid=valid, maximum=maximum, denominator=lhs_scale * lhs.denominator + rhs_scale * rhs.denominator
    )


@I.fn
def online_softmax_summary(values):
    return I.reduce(
        I.record(
            valid=I.full(values.shape, fill=True, dtype=I.bool),
            maximum=values,
            denominator=I.full(values.shape, fill=1.0, dtype=I.f32),
        ),
        axis=0,
        identity=I.record(valid=False, maximum=0.0, denominator=0.0),
        combine=merge_softmax_summary,
    )


@I.kernel
def stable_softmax_online(x: I.In[I.f32, ("M", "N")], y: I.Out[I.f32, ("M", "N")]):
    (M, N) = x.shape
    columns = I.domain(0, N)
    for row in I.parallel(M):
        values = x[row, columns]
        summary = online_softmax_summary(values)
        safe_denominator = I.select(summary.valid, summary.denominator, 1.0)
        y[row, columns] = I.select(summary.valid, I.exp(values - summary.maximum) / safe_denominator, 0.0)


@I.kernel
def streamed_online_softmax(x: I.In[I.f32, ("M", "N")], y: I.Out[I.f32, ("M", "N")]):
    (M, N) = x.shape
    columns = I.domain(0, N)
    for row in I.parallel(M):
        values = x[row, columns]
        summary = online_softmax_summary(values)
        safe_denominator = I.select(summary.valid, summary.denominator, 1.0)
        inverse_denominator = 1.0 / safe_denominator
        y[row, columns] = I.select(summary.valid, I.exp(values - summary.maximum) * inverse_denominator, 0.0)


@I.kernel
def streamed_online_softmax_f16(x: I.In[I.f16, ("M", "N")], y: I.Out[I.f16, ("M", "N")]):
    (M, N) = x.shape
    columns = I.domain(0, N)
    for row in I.parallel(M):
        values = I.cast(x[row, columns], I.f32)
        summary = online_softmax_summary(values)
        safe_denominator = I.select(summary.valid, summary.denominator, 1.0)
        inverse_denominator = 1.0 / safe_denominator
        normalized = I.select(summary.valid, I.exp(values - summary.maximum) * inverse_denominator, 0.0)
        y[row, columns] = I.cast(normalized, I.f16)


@I.kernel
def streamed_online_softmax_inline(x: I.In[I.f32, ("M", "N")], y: I.Out[I.f32, ("M", "N")]):
    (M, N) = x.shape
    columns = I.domain(0, N)
    for row in I.parallel(M):
        values = x[row, columns]
        summary = online_softmax_summary(values)
        safe_denominator = I.select(summary.valid, summary.denominator, 1.0)
        y[row, columns] = I.select(summary.valid, I.exp(values - summary.maximum) / safe_denominator, 0.0)


@I.kernel
def row_logsumexp(x: I.In[I.f32, ("M", "N")], out: I.Out[I.f32, ("M",)]):
    peak = I.reduce(x[:, :], axis=1, combine=I.max_num, init=-I.inf)
    out[:] = peak + I.log(I.sum(I.exp(x[:, :] - peak[:, None]), axis=1))


@I.kernel
def softmax_backward(p: I.In[I.f32, ("M", "N")], dy: I.In[I.f32, ("M", "N")], dx: I.Out[I.f32, ("M", "N")]):
    proj = I.sum(p[:, :] * dy[:, :], axis=1, acc=I.f32)
    dx[:, :] = p[:, :] * (dy[:, :] - proj[:, None])
