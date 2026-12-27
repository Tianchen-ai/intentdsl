"""Gradient and state updates with explicit output ownership."""

import intentdsl as I


@I.kernel
def adafactor_rows(
    grad: I.In[I.f32, ("M", "N")], rows: I.InOut[I.f32, ("M",)], mean: I.InOut[I.f32, (1,)], decay: I.f32
):
    for i in I.parallel(grad.dim(0)):
        row = grad[i, :]
        value = I.sum(row * row, axis=0) / I.cast(grad.dim(1), I.f32)
        updated = decay * rows[i] + (1.0 - decay) * value
        rows[i] = updated
        I.atomic.rmw(mean, 0, updated / I.cast(grad.dim(0), I.f32), op="add")


@I.kernel
def adafactor_columns(grad: I.In[I.f32, ("M", "N")], cols: I.InOut[I.f32, ("N",)], decay: I.f32):
    for j in I.parallel(grad.dim(1)):
        column = grad[:, j]
        value = I.sum(column * column, axis=0) / I.cast(grad.dim(0), I.f32)
        cols[j] = decay * cols[j] + (1.0 - decay) * value


@I.kernel
def adafactor_apply(
    grad: I.In[I.f32, ("M", "N")],
    rows: I.In[I.f32, ("M",)],
    cols: I.In[I.f32, ("N",)],
    mean: I.In[I.f32, (1,)],
    p: I.InOut[I.f32, ("M", "N")],
    lr: I.f32,
    eps: I.f32,
):
    for i in I.parallel(grad.dim(0)):
        v = rows[i] * cols[:] / I.maximum(mean[0], eps)
        p[i, :] = p[i, :] - lr * grad[i, :] * I.rsqrt(v + eps)


@I.program
def adafactor(grad, p, rows, cols, mean, decay, lr, eps):
    adafactor_rows(grad, rows, mean, decay)
    adafactor_columns(grad, cols, decay)
    adafactor_apply(grad, rows, cols, mean, p, lr, eps)
    return p, rows, cols, mean


@I.kernel
def adafactor_apply_scalar_product(
    grad: I.In[I.f32, ("M", "N")],
    rows: I.In[I.f32, ("M",)],
    cols: I.In[I.f32, ("N",)],
    mean: I.In[I.f32, (1,)],
    p: I.InOut[I.f32, ("M", "N")],
    lr: I.f32,
    eps: I.f32,
):
    for i in I.parallel(grad.dim(0)):
        for j in I.parallel(grad.dim(1)):
            v = rows[i] * cols[j] / I.maximum(mean[0], eps)
            p[i, j] = p[i, j] - lr * grad[i, j] * I.rsqrt(v + eps)


@I.program
def adafactor_scalar_product(grad, p, rows, cols, mean, decay, lr, eps):
    adafactor_rows(grad, rows, mean, decay)
    adafactor_columns(grad, cols, decay)
    adafactor_apply_scalar_product(grad, rows, cols, mean, p, lr, eps)
    return p, rows, cols, mean


@I.kernel
def causal_filter_partials(
    x: I.In[I.f16, ("B", "C", "L")],
    w: I.In[I.f16, ("C", "W")],
    dy: I.In[I.f16, ("B", "C", "L")],
    dx: I.Out[I.f16, ("B", "C", "L")],
    dw: I.Out[I.f32, ("B", "C", "W")],
    db: I.Out[I.f32, ("B", "C")],
):
    t = I.indices(I.domain(0, x.dim(2)))[:, None]
    shift = w.dim(1) - 1 - I.indices(I.domain(0, w.dim(1)))[None, :]
    for b in I.parallel(x.dim(0)):
        for c in I.parallel(x.dim(1)):
            a = I.gather(x, (b, c, t - shift), t >= shift, I.f16(0))
            g = I.gather(dy, (b, c, t + shift), t + shift < x.dim(2), I.f16(0))
            grad = I.cast(dy[b, c, :], I.f32)
            db[b, c] = I.sum(grad, axis=0)
            dw[b, c, :] = I.sum(I.cast(a, I.f32) * grad[:, None], axis=0)
            dx[b, c, :] = I.cast(I.sum(I.cast(g, I.f32) * I.cast(w[c, None, :], I.f32), axis=1), I.f16)


@I.kernel
def causal_filter_merge(
    w: I.In[I.f32, ("B", "C", "W")],
    bias: I.In[I.f32, ("B", "C")],
    dw: I.Out[I.f32, ("C", "W")],
    db: I.Out[I.f32, ("C",)],
):
    dw[:, :] = I.sum(w[:, :, :], axis=0)
    db[:] = I.sum(bias[:, :], axis=0)


@I.program
def causal_conv1d_backward(x, w, dy):
    parts = I.workspace(I.f32, (x.dim(0), x.dim(1), w.dim(1)))
    bias = I.workspace(I.f32, (x.dim(0), x.dim(1)))
    dx = I.output(x.dtype, (x.dim(0), x.dim(1), x.dim(2)))
    dw = I.output(I.f32, (x.dim(1), w.dim(1)))
    db = I.output(I.f32, (x.dim(1),))
    causal_filter_partials(x, w, dy, dx, parts, bias)
    causal_filter_merge(parts, bias, dw, db)
    return dx, dw, db


@I.kernel
def group_norm_silu_backward(
    x: I.In[I.bf16, ("B", "C", "S")],
    dy: I.In[I.bf16, ("B", "C", "S")],
    w: I.In[I.f32, ("C",)],
    bias: I.In[I.f32, ("C",)],
    mean: I.In[I.f32, ("B", "G")],
    inv: I.In[I.f32, ("B", "G")],
    dx: I.Out[I.bf16, ("B", "C", "S")],
    dw: I.InOut[I.f32, ("C",)],
    db: I.InOut[I.f32, ("C",)],
    inv_count: I.f32,
):
    I.require(x.dim(1) % mean.dim(1) == 0)
    width = x.dim(1) // mean.dim(1)
    for b in I.parallel(x.dim(0)):
        for group in I.parallel(mean.dim(1)):
            lo, hi = group * width, (group + 1) * width
            z = (I.cast(x[b, lo:hi, :], I.f32) - mean[b, group]) * inv[b, group]
            a = z * w[lo:hi, None] + bias[lo:hi, None]
            s = I.sigmoid(a)
            grad = I.cast(dy[b, lo:hi, :], I.f32) * (s + a * s * (1.0 - s))
            channels = lo + I.indices(I.domain(0, width))
            I.atomic.rmw(dw, channels, I.sum(grad * z, axis=1), op="add")
            I.atomic.rmw(db, channels, I.sum(grad, axis=1), op="add")
            adj = grad * w[lo:hi, None]
            offset = I.sum(I.sum(adj, axis=1), axis=0) * inv_count
            coeff = I.sum(I.sum(z * adj, axis=1), axis=0) * inv_count
            dx[b, lo:hi, :] = I.cast((adj - offset - z * coeff) * inv[b, group], I.bf16)


@I.kernel
def moe_expert_ffn(
    x: I.In[I.f16, ("T", "D")],
    offsets: I.In[I.i32, ("E1",)],
    members: I.In[I.i32, ("R",)],
    token: I.In[I.i32, ("R",)],
    weights: I.In[I.f32, ("R",)],
    up: I.In[I.f16, ("E", "D", "F")],
    down: I.In[I.f16, ("E", "F", "D")],
    y: I.InOut[I.f32, ("T", "D")],
):
    I.require(offsets.dim(0) == up.dim(0) + 1)
    cols = I.indices(I.domain(0, x.dim(1)))
    for e in I.parallel(up.dim(0)):
        start, end = I.cast(offsets[e], I.index), I.cast(offsets[e + 1], I.index)
        routes = I.cast(members[start:end], I.index)
        rows = I.cast(I.gather(token, routes, True, I.i32(0)), I.index)
        prob = I.gather(weights, routes, True, I.f32(0))
        values = I.gather(x, (rows[:, None], cols[None, :]), True, I.f16(0))
        hidden = I.cast(I.maximum(I.matmul(values, up[e, :, :], acc=I.f32), 0.0), I.f16)
        result = I.matmul(hidden, down[e, :, :], acc=I.f32)
        I.atomic.rmw(y, (rows[:, None], cols[None, :]), result * prob[:, None], op="add")
