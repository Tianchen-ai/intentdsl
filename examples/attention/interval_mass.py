"""One additional observable on the existing causal attention distribution."""
import intentdsl as I
from .statistics import _alignment, _member_weights, _weights


@I.fn
def _observe(terms, position, lo, hi):
    origin, present, weight, centered, weighted = terms
    square = weight * weight
    inside = (position >= I.cast(lo, I.index)) & (position < I.cast(hi, I.index))
    return I.record(
        peak=origin, valid=present,
        mass=I.sum(weight, axis=1),
        moment=I.sum(weight * centered, axis=1),
        second=I.sum(square, axis=1),
        third=I.sum(square * weight, axis=1),
        selected=I.sum(I.select(inside[None, :], weight, 0.0), axis=1),
        numerator=weighted,
    )


@I.fn
def _part(k, v, position, q, row, scale, lo, hi):
    return _observe(_weights(k, v, position, q, row, scale), position, lo, hi)


@I.fn
def _member_part(k, v, position, q, row, scale, lo, hi):
    return _observe(_member_weights(k, v, position, q, row, scale), position, lo, hi)


@I.fn
def _merge(a, b):
    peak, da, db, u, v = _alignment(a, b)
    return I.record(
        peak=peak, valid=I.or_(a.valid, b.valid),
        mass=u * a.mass + v * b.mass,
        moment=u * (a.moment + da * a.mass) + v * (b.moment + db * b.mass),
        second=(u * u) * a.second + (v * v) * b.second,
        third=(u * u * u) * a.third + (v * v * v) * b.third,
        selected=u * a.selected + v * b.selected,
        numerator=u[:, None] * a.numerator + v[:, None] * b.numerator,
    )


@I.kernel
def interval_mass(
    q: I.In[I.f16, ("B", "H", "Q", "D")],
    k: I.In[I.f16, ("B", "H", "K", "D")],
    v: I.In[I.f16, ("B", "H", "K", "V")],
    out: I.Out[I.f16, ("B", "H", "Q", "V")],
    entropy: I.Out[I.f32, ("B", "H", "Q")],
    pair: I.Out[I.f32, ("B", "H", "Q")],
    triple: I.Out[I.f32, ("B", "H", "Q")],
    probability: I.Out[I.f32, ("B", "H", "Q")],
    scale: I.f32,
    lo: I.i32,
    hi: I.i32,
    by_members: I.Constexpr[I.bool] = False,
):
    rows = I.indices(I.domain(0, q.dim(2)))
    positions = I.indices(I.domain(0, k.dim(2)))
    for b in I.parallel(q.dim(0)):
        for h in I.parallel(q.dim(1)):
            zero = I.zeros((q.dim(2),), dtype=I.f32)
            empty = I.record(
                peak=zero, valid=I.full((q.dim(2),), False, dtype=I.bool),
                mass=zero, moment=zero, second=zero, third=zero, selected=zero,
                numerator=I.zeros((q.dim(2), v.dim(3)), dtype=I.f32),
            )
            state = I.region_fold(
                (k[b, h, :, :], v[b, h, :, :], positions), axis=0,
                identity=empty, normalized=True, combine=_merge,
                summarize=_member_part if by_members else _part,
                operands=(q[b, h, :, :], rows, scale, lo, hi),
            )
            z = I.select(state.valid, state.mass, 1.0)
            out[b, h, :, :] = I.cast(state.numerator / z[:, None], I.f16)
            entropy[b, h, :] = I.log(z) - (state.moment / z) * 0.6931471805599453
            pair[b, h, :] = state.second / (z * z)
            triple[b, h, :] = state.third / (z * z * z)
            probability[b, h, :] = state.selected / z
