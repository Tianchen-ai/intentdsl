"""Multi-head linear attention and ordered random paths."""

import intentdsl as I
from .segments import segment_update, compose_updates, apply_update


@I.fn
def _half_segment(q, k, v, pos, incoming):
    scores = I.matmul(q, k, transpose_rhs=True, acc=I.f32)
    causal = I.cast(I.select(pos[:, None] >= pos[None, :], scores, 0.0), I.f16)
    carried = I.matmul(q, I.cast(incoming, I.f16), acc=I.f32)
    return carried + I.matmul(causal, v, acc=I.f32)


@I.fn
def _prefix(q, k, v):
    pos = I.indices(I.domain(0, q.dim(0)))
    zero = I.zeros((k.dim(1), v.dim(1)), dtype=I.f32)
    return I.region_scan(
        (q, k, v, pos),
        axis=0,
        summarize=segment_update,
        combine=compose_updates,
        identity=zero,
        initial=zero,
        apply=apply_update,
        emit=_half_segment,
    )


@I.kernel
def linear_attention_forward(
    q: I.In[I.f16, ("B", "T", "H", "D")],
    k: I.In[I.f16, ("B", "T", "H", "D")],
    v: I.In[I.f16, ("B", "T", "H", "V")],
    out: I.Out[I.f32, ("B", "T", "H", "V")],
    final: I.Out[I.f32, ("B", "H", "D", "V")],
    scale: I.f32,
):
    for b in I.parallel(q.dim(0)):
        for h in I.parallel(q.dim(2)):
            query = I.cast(I.cast(q[b, :, h, :], I.f32) * scale, I.f16)
            result, state = _prefix(query, k[b, :, h, :], v[b, :, h, :])
            out[b, :, h, :] = result
            final[b, h, :, :] = state


@I.fn
def _backward_rows(x, b, h, reverse):
    cols = I.indices(I.domain(0, x.dim(3)))
    return I.gather(x, (b, reverse[:, None], h, cols[None, :]), True, I.f16(0))


@I.kernel
def linear_attention_backward(
    q: I.In[I.f16, ("B", "T", "H", "D")],
    k: I.In[I.f16, ("B", "T", "H", "D")],
    v: I.In[I.f16, ("B", "T", "H", "V")],
    grad: I.In[I.f16, ("B", "T", "H", "V")],
    dq: I.Out[I.f32, ("B", "T", "H", "D")],
    dk: I.Out[I.f32, ("B", "T", "H", "D")],
    dv: I.Out[I.f32, ("B", "T", "H", "V")],
    scale: I.f32,
):
    reverse = q.dim(1) - 1 - I.indices(I.domain(0, q.dim(1)))
    d = I.indices(I.domain(0, q.dim(3)))
    c = I.indices(I.domain(0, v.dim(3)))
    for b in I.parallel(q.dim(0)):
        for h in I.parallel(q.dim(2)):
            grad_q, end_q = _prefix(grad[b, :, h, :], v[b, :, h, :], k[b, :, h, :])
            dq[b, :, h, :] = grad_q * scale
            rg = _backward_rows(grad, b, h, reverse)
            rq = I.cast(I.cast(_backward_rows(q, b, h, reverse), I.f32) * scale, I.f16)
            grad_k, end_k = _prefix(_backward_rows(v, b, h, reverse), rg, rq)
            grad_v, end_v = _prefix(_backward_rows(k, b, h, reverse), rq, rg)
            I.scatter_unique(dk, (b, reverse[:, None], h, d[None, :]), grad_k, valid=True)
            I.scatter_unique(dv, (b, reverse[:, None], h, c[None, :]), grad_v, valid=True)


@I.kernel
def barrier_option_paths(
    payoffs: I.Out[I.f32, ("Paths",)],
    seed: I.u64,
    initial: I.f32,
    strike: I.f32,
    barrier: I.f32,
    drift: I.f32,
    volatility: I.f32,
    steps: I.Constexpr[I.index] = 64,
):
    for path in I.parallel(payoffs.dim(0)):
        price = initial
        for t in I.ordered(steps):
            draw = I.uniform(seed, I.cast(path * steps + t, I.u64))
            delta = I.select(draw >= 0.5, volatility, -volatility)
            price = I.select(price >= barrier, price, price * I.exp(drift + delta))
        payoffs[path] = I.select(price >= barrier, 0.0, I.maximum(price - strike, 0.0))
