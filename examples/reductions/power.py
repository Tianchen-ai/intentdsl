"""Collision probability of masked logit rows with an empty-set identity."""
import intentdsl as I


@I.fn
def summarize_power(scores, visible):
    mask = visible != I.i32(0)
    peak = I.reduce(I.select(mask, scores, -I.inf), axis=1, combine=I.max_num, init=-I.inf)
    safe = I.select(peak > -I.inf, peak, 0.0)
    weight = I.select(mask, I.exp(I.select(mask, scores, safe[:, None]) - safe[:, None]), 0.0)
    return I.record(peak=peak, mass=I.sum(weight, axis=1), power=I.sum(weight * weight, axis=1))


@I.fn
def merge_power(a, b):
    peak = I.maximum(a.peak, b.peak)
    safe = I.select(peak > -I.inf, peak, 0.0)
    u, v = I.exp(a.peak - safe), I.exp(b.peak - safe)
    return I.record(peak=peak, mass=u * a.mass + v * b.mass,
                    power=(u * u) * a.power + (v * v) * b.power)


@I.kernel
def collision_mass(scores: I.In[I.f32, ("R", "T")], visible: I.In[I.i32, ("R", "T")],
                   probability: I.Out[I.f32, ("R",)], mass: I.Out[I.f32, ("R",)]):
    rows = scores.dim(0)
    zero = I.zeros((rows,), dtype=I.f32)
    empty = I.record(peak=I.full((rows,), -I.inf, dtype=I.f32), mass=zero, power=zero)
    stats = I.region_fold((scores[:, :], visible[:, :]), axis=1, identity=empty,
                          summarize=summarize_power, combine=merge_power)
    total = I.select(stats.mass > 0.0, stats.mass, 1.0)
    probability[:] = stats.power / (total * total)
    mass[:] = stats.mass
