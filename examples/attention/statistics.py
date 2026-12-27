"""Causal attention, entropy and collision probabilities from one K/V stream.

The default rejects a segment whose numerical maximum is negative infinity.
For finite scores the author can instead define validity by membership. This
also defines what happens for an all-negative-infinity visible segment: it
participates and the resulting indeterminate normalization is not suppressed.
"""
import intentdsl as I


@I.fn
def _scores(k, position, q, row, scale):
    score = I.matmul(q, k, transpose_rhs=True, acc=I.f32) * (scale * I.LOG2E)
    member = position[None, :] <= row[:, None]
    masked = I.select(member, score, -I.inf)
    peak = I.reduce(masked, axis=1, combine=I.max_num, init=-I.inf)
    return score, member, peak


@I.fn
def _normalize(score, member, peak, present, v):
    origin = I.select(present, peak, 0.0)
    centered = I.select(member, score - origin[:, None], 0.0)
    weight = I.select(member, I.exp2(centered, approximate=True, flush_to_zero=True), 0.0)
    weighted = I.matmul(I.cast(weight, v.dtype), v, acc=I.f32)
    return origin, present, weight, centered, I.select(present[:, None], weighted, 0.0)


@I.fn
def _weights(k, v, position, q, row, scale):
    score, member, peak = _scores(k, position, q, row, scale)
    return _normalize(score, member, peak, peak > -I.inf, v)


@I.fn
def _member_weights(k, v, position, q, row, scale):
    score, member, peak = _scores(k, position, q, row, scale)
    return _normalize(score, member, peak, I.any(member, axis=1), v)


@I.fn
def _moments(terms):
    origin, present, weight, centered, weighted = terms
    square = weight * weight
    return I.record(
        peak=origin, valid=present,
        mass=I.sum(weight, axis=1),
        moment=I.sum(weight * centered, axis=1),
        second=I.sum(square, axis=1),
        third=I.sum(square * weight, axis=1),
        numerator=weighted,
    )


@I.fn
def _summarize(k, v, position, q, row, scale):
    return _moments(_weights(k, v, position, q, row, scale))


@I.fn
def _member_summary(k, v, position, q, row, scale):
    return _moments(_member_weights(k, v, position, q, row, scale))


@I.fn
def _alignment(a, b):
    peak = I.select(a.valid, a.peak, b.peak)
    peak = I.select(b.valid, I.maximum(peak, b.peak), peak)
    da = I.select(a.valid, a.peak, peak) - peak
    db = I.select(b.valid, b.peak, peak) - peak
    u = I.select(a.valid, I.exp2(da, approximate=True, flush_to_zero=True), 0.0)
    v = I.select(b.valid, I.exp2(db, approximate=True, flush_to_zero=True), 0.0)
    return peak, da, db, u, v


@I.fn
def _combine(a, b):
    peak, da, db, u, v = _alignment(a, b)
    return I.record(
        peak=peak, valid=I.or_(a.valid, b.valid),
        mass=u * a.mass + v * b.mass,
        moment=u * (a.moment + da * a.mass) + v * (b.moment + db * b.mass),
        second=(u * u) * a.second + (v * v) * b.second,
        third=(u * u * u) * a.third + (v * v * v) * b.third,
        numerator=u[:, None] * a.numerator + v[:, None] * b.numerator,
    )


@I.kernel
def attention_statistics(
    q: I.In[I.f16, ("B", "H", "Q", "D")],
    k: I.In[I.f16, ("B", "H", "K", "D")],
    v: I.In[I.f16, ("B", "H", "K", "V")],
    out: I.Out[I.f16, ("B", "H", "Q", "V")],
    entropy: I.Out[I.f32, ("B", "H", "Q")],
    pair: I.Out[I.f32, ("B", "H", "Q")],
    triple: I.Out[I.f32, ("B", "H", "Q")],
    scale: I.f32,
    by_members: I.Constexpr[I.bool] = False,
):
    rows = I.indices(I.domain(0, q.dim(2)))
    positions = I.indices(I.domain(0, k.dim(2)))
    for b in I.parallel(q.dim(0)):
        for h in I.parallel(q.dim(1)):
            zero = I.zeros((q.dim(2),), dtype=I.f32)
            empty = I.record(
                peak=zero, valid=I.full((q.dim(2),), False, dtype=I.bool),
                mass=zero, moment=zero, second=zero, third=zero,
                numerator=I.zeros((q.dim(2), v.dim(3)), dtype=I.f32),
            )
            state = I.region_fold(
                (k[b, h, :, :], v[b, h, :, :], positions), axis=0,
                identity=empty, normalized=True, combine=_combine,
                summarize=_member_summary if by_members else _summarize,
                operands=(q[b, h, :, :], rows, scale),
            )
            z = I.select(state.valid, state.mass, 1.0)
            out[b, h, :, :] = I.cast(state.numerator / z[:, None], I.f16)
            entropy[b, h, :] = I.log(z) - (state.moment / z) * 0.6931471805599453
            pair[b, h, :] = state.second / (z * z)
            triple[b, h, :] = state.third / (z * z * z)


@I.fn
def _entropy(terms):
    peak, valid, w, centered, numerator = terms
    return I.record(peak=peak, valid=valid, mass=I.sum(w, axis=1),
                    moment=I.sum(w * centered, axis=1), numerator=numerator)


@I.fn
def _entropy_part(k, v, position, q, row, scale):
    return _entropy(_weights(k, v, position, q, row, scale))


@I.fn
def _member_entropy(k, v, position, q, row, scale):
    return _entropy(_member_weights(k, v, position, q, row, scale))


@I.fn
def _entropy_merge(a, b):
    # Changing the origin translates the centered scores before rescaling.
    peak, da, db, u, v = _alignment(a, b)
    return I.record(
        peak=peak, valid=I.or_(a.valid, b.valid), mass=u * a.mass + v * b.mass,
        moment=u * (a.moment + da * a.mass) + v * (b.moment + db * b.mass),
        numerator=u[:, None] * a.numerator + v[:, None] * b.numerator,
    )


@I.kernel
def attention_entropy(
    q: I.In[I.f16, ("B", "H", "Q", "D")],
    k: I.In[I.f16, ("B", "H", "K", "D")],
    v: I.In[I.f16, ("B", "H", "K", "V")],
    out: I.Out[I.f16, ("B", "H", "Q", "V")],
    entropy: I.Out[I.f32, ("B", "H", "Q")],
    scale: I.f32,
    by_members: I.Constexpr[I.bool] = False,
):
    rows = I.indices(I.domain(0, q.dim(2)))
    positions = I.indices(I.domain(0, k.dim(2)))
    for b in I.parallel(q.dim(0)):
        for h in I.parallel(q.dim(1)):
            zero = I.zeros((q.dim(2),), dtype=I.f32)
            empty = I.record(peak=zero, valid=I.full((q.dim(2),), False, dtype=I.bool),
                             mass=zero, moment=zero,
                             numerator=I.zeros((q.dim(2), v.dim(3)), dtype=I.f32))
            state = I.region_fold(
                (k[b, h, :, :], v[b, h, :, :], positions), axis=0,
                identity=empty, normalized=True, combine=_entropy_merge,
                summarize=_member_entropy if by_members else _entropy_part,
                operands=(q[b, h, :, :], rows, scale),
            )
            z = I.select(state.valid, state.mass, 1.0)
            out[b, h, :, :] = I.cast(state.numerator / z[:, None], I.f16)
            entropy[b, h, :] = I.log(z) - (state.moment / z) * 0.6931471805599453


@I.fn
def _power(terms):
    peak, valid, w, centered, numerator = terms
    return I.record(peak=peak, valid=valid, mass=I.sum(w, axis=1),
                    second=I.sum(w * w, axis=1), numerator=numerator)


@I.fn
def _power_part(k, v, position, q, row, scale):
    return _power(_weights(k, v, position, q, row, scale))


@I.fn
def _member_power(k, v, position, q, row, scale):
    return _power(_member_weights(k, v, position, q, row, scale))


@I.fn
def _power_merge(a, b):
    # Each squared weight receives the square of the change of scale.
    peak, da, db, u, v = _alignment(a, b)
    return I.record(
        peak=peak, valid=I.or_(a.valid, b.valid), mass=u * a.mass + v * b.mass,
        second=(u * u) * a.second + (v * v) * b.second,
        numerator=u[:, None] * a.numerator + v[:, None] * b.numerator,
    )


@I.kernel
def attention_power(
    q: I.In[I.f16, ("B", "H", "Q", "D")],
    k: I.In[I.f16, ("B", "H", "K", "D")],
    v: I.In[I.f16, ("B", "H", "K", "V")],
    out: I.Out[I.f16, ("B", "H", "Q", "V")],
    collision: I.Out[I.f32, ("B", "H", "Q")],
    scale: I.f32,
    by_members: I.Constexpr[I.bool] = False,
):
    rows = I.indices(I.domain(0, q.dim(2)))
    positions = I.indices(I.domain(0, k.dim(2)))
    for b in I.parallel(q.dim(0)):
        for h in I.parallel(q.dim(1)):
            zero = I.zeros((q.dim(2),), dtype=I.f32)
            empty = I.record(peak=zero, valid=I.full((q.dim(2),), False, dtype=I.bool),
                             mass=zero, second=zero,
                             numerator=I.zeros((q.dim(2), v.dim(3)), dtype=I.f32))
            state = I.region_fold(
                (k[b, h, :, :], v[b, h, :, :], positions), axis=0,
                identity=empty, normalized=True, combine=_power_merge,
                summarize=_member_power if by_members else _power_part,
                operands=(q[b, h, :, :], rows, scale),
            )
            z = I.select(state.valid, state.mass, 1.0)
            out[b, h, :, :] = I.cast(state.numerator / z[:, None], I.f16)
            collision[b, h, :] = state.second / (z * z)
