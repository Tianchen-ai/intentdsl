"""Residual stream mixing, alternated normalization and split projections."""

import intentdsl as I


@I.kernel
def mix_residual(
    residual: I.In[I.bf16, ("T", "S", "D")],
    layer: I.In[I.bf16, ("T", "D")],
    post: I.In[I.f32, ("T", "S")],
    mix: I.In[I.f32, ("T", "S", "S")],
    out: I.Out[I.bf16, ("T", "S", "D")],
):
    for t in I.parallel(residual.dim(0)):
        mixed = I.matmul(mix[t, :, :], I.cast(residual[t, :, :], I.f32), acc=I.f32)
        update = post[t, :][:, None] * I.cast(layer[t, :], I.f32)[None, :]
        out[t, :, :] = I.cast(mixed + update, I.bf16)


@I.kernel
def balance_logits(
    logits: I.InOut[I.f32, ("T", "S", "S")],
    iterations: I.Constexpr[I.index] = 20,
):
    for t in I.parallel(logits.dim(0)):
        matrix = I.exp(logits[t, :, :])
        for step in I.ordered(iterations):
            rows = matrix / I.sum(matrix, axis=1)[:, None]
            matrix = rows / I.sum(rows, axis=0)[None, :]
        logits[t, :, :] = matrix


@I.kernel
def projection_moments(
    x: I.In[I.bf16, ("T", "K")],
    weight: I.In[I.bf16, ("K", "C")],
    products: I.Out[I.f32, ("P", "T", "C")],
    squares: I.Out[I.f32, ("P", "T")],
):
    pitch = I.ceildiv(x.dim(1), products.dim(0))
    for p in I.parallel(products.dim(0)):
        lo = p * pitch
        hi = I.minimum(lo + pitch, x.dim(1))
        part = x[:, lo:hi]
        products[p, :, :] = I.matmul(part, weight[lo:hi, :], acc=I.f32)
        floats = I.cast(part, I.f32)
        squares[p, :] = I.sum(floats * floats, axis=1)


@I.kernel
def normalize_mixes(
    products: I.In[I.f32, ("P", "T", "C")],
    squares: I.In[I.f32, ("P", "T")],
    bias: I.In[I.bf16, ("C",)],
    out: I.Out[I.bf16, ("T", "C")],
    rms: I.Out[I.f32, ("T", 1)],
    width: I.index,
    streams: I.Constexpr[I.index] = 4,
):
    for t in I.parallel(products.dim(1)):
        magnitude = I.sqrt(I.sum(squares[:, t], axis=0) / I.cast(width, I.f32))
        linear = I.sum(products[:, t, :], axis=0) / magnitude + I.cast(bias[:], I.f32)
        col = I.indices(I.domain(0, products.dim(2)))
        gate = I.sigmoid(linear)
        y = I.select(col < streams, gate, I.select(col < 2 * streams, 2.0 * gate, linear))
        out[t, :] = I.cast(y, I.bf16)
        rms[t, 0] = magnitude


@I.program
def split_projection_rms(x, weight, bias, splits: I.Constexpr[I.index] = 16, streams: I.Constexpr[I.index] = 4):
    products = I.workspace(I.f32, (splits, x.dim(0), weight.dim(1)))
    squares = I.workspace(I.f32, (splits, x.dim(0)))
    out = I.output(x.dtype, (x.dim(0), weight.dim(1)))
    rms = I.output(I.f32, (x.dim(0), 1))
    projection_moments(x, weight, products, squares)
    normalize_mixes(products, squares, bias, out, rms, x.dim(1), streams)
    return out, rms
