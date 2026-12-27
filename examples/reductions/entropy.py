"""Shannon entropy (nats) of nonempty rows of finite logits."""
import intentdsl as I


@I.fn
def _moments(x):
    m = I.reduce(x, axis=1, combine=I.max_num, init=-I.inf)
    centered = x - m[:, None]
    weights = I.exp(centered)
    return I.record(peak=m, mass=I.sum(weights, axis=1),
                    moment=I.sum(weights * centered, axis=1))


@I.fn
def _combine(a, b):
    m = I.maximum(a.peak, b.peak)
    da = I.select(a.mass > 0.0, a.peak - m, 0.0)
    db = I.select(b.mass > 0.0, b.peak - m, 0.0)
    u = I.exp(da)
    v = I.exp(db)
    return I.record(
        peak=m, mass=u * a.mass + v * b.mass,
        moment=u * (a.moment + da * a.mass) + v * (b.moment + db * b.mass),
    )


@I.kernel
def row_entropy(x: I.In[I.f32, ("M", "N")], y: I.Out[I.f32, ("M",)]):
    I.require(x.dim(1) > 0)
    empty = I.record(peak=I.full((x.dim(0),), -I.inf, dtype=I.f32),
                     mass=I.zeros((x.dim(0),), dtype=I.f32),
                     moment=I.zeros((x.dim(0),), dtype=I.f32))
    stats = I.region_fold(x[:, :], axis=1, identity=empty,
                          summarize=_moments, combine=_combine)
    y[:] = I.log(stats.mass) - stats.moment / stats.mass
