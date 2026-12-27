"""Stable classification summaries with absolute class indices."""
import intentdsl as I


@I.fn
def _class_block(values, positions, classes):
    peak = I.reduce(values, axis=0, combine=I.max_num, init=-I.inf)
    mass = I.sum(I.exp(values - peak), axis=0)
    first = I.min(I.select(values == peak, positions, classes), axis=0)
    return I.record(peak=peak, mass=mass, first=first)


@I.fn
def _merge_classes(a, b):
    peak = I.max_num(a.peak, b.peak)
    # Two empty chunks have zero mass; subtracting two -inf peaks would
    # otherwise introduce a NaN in this identity case.
    origin = I.select(peak > -I.inf, peak, 0.0)
    mass = a.mass * I.exp(a.peak - origin) + b.mass * I.exp(b.peak - origin)
    tied = I.minimum(a.first, b.first)
    winner = I.select(a.peak > b.peak, a.first, b.first)
    return I.record(peak=peak, mass=mass, first=I.select(a.peak == b.peak, tied, winner))


@I.fn
def _summarize_classes(values, indices, count):
    empty = I.record(peak=I.f32(-I.inf), mass=I.f32(0), first=count)
    return I.region_fold((values, indices), axis=0, identity=empty,
                         summarize=_class_block, combine=_merge_classes, operands=(count,))


@I.fn
def _classification(row, label, count):
    values = I.cast(row, I.f32)
    ids = I.cast(I.indices(I.domain(0, count)), label.dtype)
    summary = _summarize_classes(values, ids, I.cast(count, label.dtype))
    valid = label != -100
    index = I.cast(I.select(valid, label, I.cast(0, label.dtype)), I.index)
    loss = summary.peak + I.log(summary.mass) - values[index]
    grad = I.exp(values - summary.peak) / summary.mass - I.cast(ids == label, I.f32)
    return I.record(gradient=I.select(valid, grad, 0.0), loss=I.select(valid, loss, 0.0),
                    prediction=I.select(valid, summary.first, I.cast(-1, label.dtype)))


@I.kernel
def classification_gradient(logits: I.InOut[I.bf16, ("M", "V")],
                            labels: I.In[I.i64, ("M",)],
                            loss: I.Out[I.f32, ("M",)],
                            predicted: I.Out[I.i64, ("M",)]):
    """Labels are valid class indices or -100. Logits are finite."""
    I.require(logits.dim(1) > 0)
    for r in I.parallel(logits.dim(0)):
        result = _classification(logits[r, :], labels[r], logits.dim(1))
        loss[r] = result.loss
        predicted[r] = result.prediction
        logits[r, :] = I.cast(result.gradient, I.bf16)


@I.kernel
def classification_gradient_f32(logits: I.InOut[I.f32, ("M", "V")],
                                labels: I.In[I.i32, ("M",)],
                                loss: I.Out[I.f32, ("M",)],
                                predicted: I.Out[I.i32, ("M",)]):
    I.require(logits.dim(1) > 0)
    for r in I.parallel(logits.dim(0)):
        result = _classification(logits[r, :], labels[r], logits.dim(1))
        loss[r] = result.loss
        predicted[r] = result.prediction
        logits[r, :] = result.gradient


@I.kernel
def regularized_cross_entropy(logits: I.In[I.bf16, ("M", "V")],
                              labels: I.In[I.i64, ("M",)],
                              loss: I.Out[I.f32, ("M",)],
                              regularizer: I.Out[I.f32, ("M",)]):
    I.require(logits.dim(1) > 0)
    ids = I.cast(I.indices(I.domain(0, logits.dim(1))), I.i64)
    for r in I.parallel(logits.dim(0)):
        values = I.cast(logits[r, :], I.f32)
        summary = _summarize_classes(values, ids, I.cast(logits.dim(1), I.i64))
        label = labels[r]
        valid = label != -100
        index = I.cast(I.select(valid, label, I.cast(0, I.i64)), I.index)
        normalizer = summary.peak + I.log(summary.mass)
        z = 1.e-4 * normalizer * normalizer
        regularizer[r] = I.select(valid, z, 0.0)
        loss[r] = I.select(valid, normalizer - values[index] + z, 0.0)
