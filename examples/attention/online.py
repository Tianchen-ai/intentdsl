"""Online attention over aligned member panels and absolute key positions."""
import intentdsl as I
from .._types import Element


@I.fn
def summarize(keys, values, positions, queries, rows, scale):
    scores = I.matmul(queries, keys, transpose_rhs=True, acc=I.f32) * (scale * I.LOG2E)
    member = positions[None, :] <= rows[:, None]
    masked = I.select(member, scores, -I.inf)
    peak = I.reduce(masked, axis=1, combine=I.max_num, init=-I.inf)
    # Membership is independent of the payload, including nonfinite scores.
    valid = I.any(member, axis=1)
    origin = I.select(valid, peak, 0.0)
    centered = masked - origin[:, None]
    weight = I.select(member, I.exp2(centered, approximate=True, flush_to_zero=True), 0.0)
    output = I.matmul(I.cast(weight, values.dtype), values, acc=I.f32)
    return I.record(
        valid=valid, maximum=origin, denominator=I.sum(weight, axis=1),
        accumulator=I.select(valid[:, None], output, 0.0),
    )


@I.fn
def merge(lhs, rhs):
    peak = I.select(lhs.valid, lhs.maximum, rhs.maximum)
    peak = I.select(rhs.valid, I.max_num(peak, rhs.maximum), peak)
    left = I.select(lhs.valid, lhs.maximum, peak) - peak
    right = I.select(rhs.valid, rhs.maximum, peak) - peak
    a = I.select(lhs.valid, I.exp2(left, approximate=True, flush_to_zero=True), 0.0)
    b = I.select(rhs.valid, I.exp2(right, approximate=True, flush_to_zero=True), 0.0)
    return I.record(
        valid=I.or_(lhs.valid, rhs.valid), maximum=peak,
        denominator=a * lhs.denominator + b * rhs.denominator,
        accumulator=a[:, None] * lhs.accumulator + b[:, None] * rhs.accumulator,
    )


@I.fn
def _latent_logits(content, rotary, query, angle):
    return (I.matmul(query, content, transpose_rhs=True, acc=I.f32)
            + I.matmul(angle, rotary, transpose_rhs=True, acc=I.f32))


@I.fn
def _latent_value_interval(content, rotary, values, pos, query, angle, last, scale):
    scores = _latent_logits(content, rotary, query, angle) * (scale * I.LOG2E)
    member = pos[None, :] <= last[:, None]
    masked = I.select(member, scores, -I.inf)
    valid = I.any(member, axis=1)
    maximum = I.select(valid, I.reduce(masked, axis=1, combine=I.max_num, init=-I.inf), 0.0)
    weight = I.select(member, I.exp2(masked - maximum[:, None], approximate=True, flush_to_zero=True), 0.0)
    value = I.matmul(I.cast(weight, values.dtype), values, acc=I.f32)
    return I.record(valid=valid, maximum=maximum, denominator=I.sum(weight, axis=1),
                    accumulator=I.select(valid[:, None], value, 0.0))


@I.fn
def _latent_interval(content, rotary, pos, query, angle, last, scale):
    return _latent_value_interval(content, rotary, content, pos, query, angle, last, scale)


@I.kernel
def online_latent_prefill(
    q: I.In[I.f16, ("B", "HQ", "Q", "D")],
    qr: I.In[I.f16, ("B", "HQ", "Q", "R")],
    k: I.In[I.f16, ("B", "HK", "K", "D")],
    kr: I.In[I.f16, ("B", 1, "K", "R")],
    v: I.In[I.f16, ("B", "HK", "K", "V")],
    y: I.Out[I.f16, ("B", "HQ", "Q", "V")],
    scale: I.f32,
):
    """Grouped, causal two-projection scores with a separate value bank."""
    I.require(q.dim(1) % k.dim(1) == 0)
    rows = I.indices(I.domain(0, q.dim(2)))
    keys = I.indices(I.domain(0, k.dim(2)))
    for b in I.parallel(q.dim(0)):
        for h in I.parallel(q.dim(1)):
            head = h // (q.dim(1) // k.dim(1))
            zero = I.zeros((q.dim(2),), dtype=I.f32)
            empty = I.record(
                valid=I.full((q.dim(2),), False, dtype=I.bool),
                maximum=zero, denominator=zero,
                accumulator=I.zeros((q.dim(2), v.dim(3)), dtype=I.f32),
            )
            state = I.region_fold(
                (k[b, head, :, :], kr[b, 0, :, :], v[b, head, :, :], keys), axis=0,
                summarize=_latent_value_interval, combine=merge, identity=empty, normalized=True,
                operands=(q[b, h, :, :], qr[b, h, :, :], rows, scale),
            )
            mass = I.select(state.valid, state.denominator, 1.0)
            inv = I.fdiv(1.0, mass, approximate=True, flush_to_zero=True)
            result = I.select(state.valid[:, None], state.accumulator * inv[:, None], 0.0)
            y[b, h, :, :] = I.cast(result, I.f16)


@I.fn
def _latent_summary(latent, rotary, query, position, scale):
    scores = _latent_logits(latent, rotary, query, position) * (scale * I.LOG2E)
    member = I.full(scores.shape, True, dtype=I.bool)
    valid = I.any(member, axis=1)
    masked = I.select(member, scores, -I.inf)
    peak = I.reduce(masked, axis=1, combine=I.max_num, init=-I.inf)
    origin = I.select(valid, peak, 0.0)
    weight = I.select(member, I.exp2(masked - origin[:, None], approximate=True, flush_to_zero=True), 0.0)
    product = I.matmul(I.cast(weight, latent.dtype), latent, acc=I.f32)
    return I.record(
        valid=valid, maximum=origin, denominator=I.sum(weight, axis=1),
        accumulator=I.select(valid[:, None], product, 0.0),
    )


@I.kernel
def online_latent_decode(
    q: I.In[I.f16, ("B", "H", "D")],
    qr: I.In[I.f16, ("B", "H", "R")],
    k: I.In[I.f16, ("B", "K", "D")],
    kr: I.In[I.f16, ("B", "K", "R")],
    y: I.Out[I.f16, ("B", "H", "D")],
    scale: I.f32,
):
    for b in I.parallel(q.dim(0)):
        zero = I.zeros((q.dim(1),), dtype=I.f32)
        empty = I.record(valid=I.full((q.dim(1),), False, dtype=I.bool),
                         maximum=zero, denominator=zero,
                         accumulator=I.zeros((q.dim(1), q.dim(2)), dtype=I.f32))
        state = I.region_fold(
            (k[b, :, :], kr[b, :, :]), axis=0, summarize=_latent_summary, combine=merge,
            identity=empty, normalized=True, operands=(q[b, :, :], qr[b, :, :], scale),
        )
        mass = I.select(state.valid, state.denominator, 1.0)
        y[b, :, :] = I.cast(
            I.fdiv(state.accumulator, mass[:, None], approximate=True, flush_to_zero=True),
            I.f16,
        )


@I.kernel
def online_attention(
    q: I.In[I.f16, ("B", "H", "Q", "D")],
    k: I.In[I.f16, ("B", "H", "K", "D")],
    v: I.In[I.f16, ("B", "H", "K", "V")],
    out: I.Out[I.f16, ("B", "H", "Q", "V")],
    scale: I.f32,
):
    rows = I.indices(I.domain(0, q.dim(2)))
    keys = I.indices(I.domain(0, k.dim(2)))
    for b in I.parallel(q.dim(0)):
        for h in I.parallel(q.dim(1)):
            zero = I.zeros((q.dim(2),), dtype=I.f32)
            empty = I.record(
                valid=I.full((q.dim(2),), False, dtype=I.bool),
                maximum=zero, denominator=zero,
                accumulator=I.zeros((q.dim(2), v.dim(3)), dtype=I.f32),
            )
            summary = I.region_fold(
                (k[b, h, :, :], v[b, h, :, :], keys), axis=0,
                summarize=summarize, combine=merge, identity=empty, normalized=True,
                operands=(q[b, h, :, :], rows, scale),
            )
            mass = I.select(summary.valid, summary.denominator, 1.0)
            out[b, h, :, :] = I.cast(
                I.fdiv(summary.accumulator, mass[:, None], approximate=True, flush_to_zero=True),
                I.f16,
            )


@I.kernel(dtype_defaults={"Element": I.f16})
def online_grouped_causal(
    q: I.In[Element, ("B", "HQ", "Q", "D")],
    k: I.In[Element, ("B", "HK", "K", "D")],
    v: I.In[Element, ("B", "HK", "K", "V")],
    out: I.Out[Element, ("B", "HQ", "Q", "V")],
    scale: I.f32,
):
    """A causal fold over a K/V head shared by contiguous query heads."""
    I.require(k.dim(1) > 0 and q.dim(1) % k.dim(1) == 0)
    group = q.dim(1) // k.dim(1)
    rows = I.indices(I.domain(0, q.dim(2)))
    keys = I.indices(I.domain(0, k.dim(2)))
    for b in I.parallel(q.dim(0)):
        for h in I.parallel(q.dim(1)):
            source = h // group
            zero = I.zeros((q.dim(2),), dtype=I.f32)
            empty = I.record(
                valid=I.full((q.dim(2),), False, dtype=I.bool),
                maximum=zero, denominator=zero,
                accumulator=I.zeros((q.dim(2), v.dim(3)), dtype=I.f32),
            )
            summary = I.region_fold(
                (k[b, source, :, :], v[b, source, :, :], keys), axis=0,
                summarize=summarize, combine=merge, identity=empty, normalized=True,
                operands=(q[b, h, :, :], rows, scale),
            )
            mass = I.select(summary.valid, summary.denominator, 1.0)
            out[b, h, :, :] = I.cast(
                I.fdiv(summary.accumulator, mass[:, None], approximate=True, flush_to_zero=True),
                Element,
            )


@I.fn
def _all_keys(keys, values, queries, scale):
    scores = I.matmul(queries, keys, transpose_rhs=True, acc=I.f32) * (scale * I.LOG2E)
    peak = I.reduce(scores, axis=1, combine=I.max_num, init=-I.inf)
    valid = peak > -I.inf
    origin = I.select(valid, peak, 0.0)
    weights = I.exp2(scores - origin[:, None], approximate=True, flush_to_zero=True)
    acc = I.matmul(I.cast(weights, I.f16), values, acc=I.f32)
    return I.record(valid=valid, maximum=origin, denominator=I.sum(weights, axis=1),
                    accumulator=I.select(valid[:, None], acc, 0.0))


@I.kernel
def grouped_attention(
    q: I.In[I.f16, ("B", "HQ", "Q", "D")],
    k: I.In[I.f16, ("B", "HK", "K", "D")],
    v: I.In[I.f16, ("B", "HK", "K", "V")],
    out: I.Out[I.f16, ("B", "HQ", "Q", "V")],
    scale: I.f32,
):
    """Noncausal queries share the same K and V within each head group."""
    I.require(k.dim(1) > 0 and q.dim(1) % k.dim(1) == 0)
    I.require(k.dim(2) > 0)
    group = q.dim(1) // k.dim(1)
    for b in I.parallel(q.dim(0)):
        for h in I.parallel(q.dim(1)):
            source = h // group
            zero = I.zeros((q.dim(2),), dtype=I.f32)
            empty = I.record(
                valid=I.full((q.dim(2),), False, dtype=I.bool),
                maximum=zero, denominator=zero,
                accumulator=I.zeros((q.dim(2), v.dim(3)), dtype=I.f32),
            )
            state = I.region_fold(
                (k[b, source, :, :], v[b, source, :, :]), axis=0,
                summarize=_all_keys, combine=merge, identity=empty,
                operands=(q[b, h, :, :], scale),
            )
            den = I.select(state.valid, state.denominator, 1.0)
            out[b, h, :, :] = I.cast(state.accumulator / den[:, None], I.f16)


@I.fn
def _scaled_exp(value):
    return I.exp2(value * I.LOG2E, approximate=True, flush_to_zero=True)


@I.fn
def _summarize_f32(keys, values, positions, queries, rows, scale):
    score = I.matmul(queries, keys, transpose_rhs=True, acc=I.f32) * scale
    member = positions[None, :] <= rows[:, None]
    masked = I.select(member, score, -I.inf)
    peak = I.reduce(masked, axis=1, combine=I.max_num, init=-I.inf)
    present = I.any(member, axis=1)
    origin = I.select(present, peak, 0.0)
    p = I.select(member, _scaled_exp(masked - origin[:, None]), 0.0)
    return I.record(valid=present, maximum=origin, mass=I.sum(p, axis=1),
                    value=I.matmul(p, values, acc=I.f32))


@I.fn
def _combine_f32(a, b):
    peak = I.select(a.valid, a.maximum, b.maximum)
    peak = I.select(b.valid, I.max_num(peak, b.maximum), peak)
    l = I.select(a.valid, _scaled_exp(I.select(a.valid, a.maximum, peak) - peak), 0.0)
    r = I.select(b.valid, _scaled_exp(I.select(b.valid, b.maximum, peak) - peak), 0.0)
    return I.record(valid=I.or_(a.valid, b.valid), maximum=peak,
                    mass=l * a.mass + r * b.mass, value=l[:, None] * a.value + r[:, None] * b.value)


@I.kernel
def online_attention_f32(
    q: I.In[I.f32, ("B", "Q", "D")], k: I.In[I.f32, ("B", "K", "D")],
    v: I.In[I.f32, ("B", "K", "V")], out: I.Out[I.f32, ("B", "Q", "V")],
    scale: I.f32,
):
    """FP32 per-head fold. Peak storage is in natural logarithm units."""
    rows = I.indices(I.domain(0, q.dim(1)))
    positions = I.indices(I.domain(0, k.dim(1)))
    for b in I.parallel(q.dim(0)):
        zero = I.zeros((q.dim(1),), dtype=I.f32)
        empty = I.record(valid=I.full((q.dim(1),), False, dtype=I.bool), maximum=zero,
                         mass=zero, value=I.zeros((q.dim(1), v.dim(2)), dtype=I.f32))
        state = I.region_fold((k[b, :, :], v[b, :, :], positions), axis=0,
                              summarize=_summarize_f32, combine=_combine_f32, identity=empty,
                              operands=(q[b, :, :], rows, scale))
        mass = I.select(state.valid, state.mass, 1.0)
        inv = I.fdiv(I.f32(1), mass, approximate=True, flush_to_zero=True)
        out[b, :, :] = I.select(state.valid[:, None], state.value * inv[:, None], 0.0)


@I.fn
def _natural_summary(keys, values, positions, queries, rows, scale):
    scores = I.matmul(queries, keys, transpose_rhs=True, acc=I.f32) * scale
    member = positions[None, :] <= rows[:, None]
    masked = I.select(member, scores, -I.inf)
    peak = I.reduce(masked, axis=1, combine=I.max_num, init=-I.inf)
    valid = I.any(member, axis=1)
    origin = I.select(valid, peak, 0.0)
    p = I.select(member, I.exp(masked - origin[:, None]), 0.0)
    return I.record(valid=valid, maximum=origin, mass=I.sum(p, axis=1),
                    value=I.select(valid[:, None], I.matmul(p, values, acc=I.f32), 0.0))


@I.fn
def _natural_merge(a, b):
    peak = I.select(a.valid, a.maximum, b.maximum)
    peak = I.select(b.valid, I.max_num(peak, b.maximum), peak)
    left = I.select(a.valid, I.exp(I.select(a.valid, a.maximum, peak) - peak), 0.0)
    right = I.select(b.valid, I.exp(I.select(b.valid, b.maximum, peak) - peak), 0.0)
    return I.record(valid=I.or_(a.valid, b.valid), maximum=peak,
                    mass=left * a.mass + right * b.mass,
                    value=left[:, None] * a.value + right[:, None] * b.value)


@I.kernel
def natural_attention_fold(
    q: I.In[I.f32, ("B", "Q", "D")], k: I.In[I.f32, ("B", "K", "D")],
    v: I.In[I.f32, ("B", "K", "V")], out: I.Out[I.f32, ("B", "Q", "V")],
    scale: I.f32,
):
    """FP32 fold with natural exponential and direct normalization."""
    rows = I.indices(I.domain(0, q.dim(1)))
    positions = I.indices(I.domain(0, k.dim(1)))
    for b in I.parallel(q.dim(0)):
        zero = I.zeros((q.dim(1),), dtype=I.f32)
        empty = I.record(valid=I.full((q.dim(1),), False, dtype=I.bool), maximum=zero,
                         mass=zero, value=I.zeros((q.dim(1), v.dim(2)), dtype=I.f32))
        state = I.region_fold((k[b, :, :], v[b, :, :], positions), axis=0,
                              summarize=_natural_summary, combine=_natural_merge, identity=empty, normalized=True,
                              operands=(q[b, :, :], rows, scale))
        mass = I.select(state.valid, state.mass, 1.0)
        out[b, :, :] = I.select(state.valid[:, None], state.value / mass[:, None], 0.0)
