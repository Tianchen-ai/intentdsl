"""Prepare the gate vectors, balanced transition and mixed input of a residual layer."""

import intentdsl as I


@I.kernel
def residual_projection(
    x: I.In[I.bf16, ("T", 4, "D")],
    weight: I.In[I.f32, (24, "K")],
    products: I.Out[I.f32, ("T", 24)],
    squares: I.Out[I.f32, ("T",)],
):
    I.require(x.dim(1) * x.dim(2) == weight.dim(1))
    values = I.reshape(x[:, :, :], (x.dim(0), weight.dim(1)))
    products[:, :] = I.matmul(values, I.cast(weight[:, :], I.bf16), transpose_rhs=True, acc=I.f32)
    fp = I.cast(values, I.f32)
    squares[:] = I.sum(fp * fp, axis=1)


@I.kernel
def fuse_streams(
    products: I.In[I.f32, ("T", 24)],
    squares: I.In[I.f32, ("T",)],
    scale: I.In[I.f32, (3,)],
    base: I.In[I.f32, (24,)],
    x: I.In[I.bf16, ("T", 4, "D")],
    post: I.Out[I.f32, ("T", 4)],
    transition: I.Out[I.f32, ("T", 4, 4)],
    layer: I.Out[I.bf16, ("T", "D")],
):
    for t in I.parallel(x.dim(0)):
        coeff = I.rsqrt(squares[t] / I.cast(x.dim(1) * x.dim(2), I.f32) + 1e-6)
        pre = I.sigmoid(products[t, :4] * coeff * scale[0] + base[:4]) + 1e-6
        post[t, :] = I.sigmoid(products[t, 4:8] * coeff * scale[1] + base[4:8])
        logits = I.reshape(products[t, 8:] * coeff * scale[2] + base[8:], (4, 4))
        e = I.exp(logits - I.max(logits, axis=1)[:, None])
        m = e / I.sum(e, axis=1)[:, None] + 1e-6
        matrix = m / (I.sum(m, axis=0)[None, :] + 1e-6)
        for step in I.ordered(9):
            rows = matrix / (I.sum(matrix, axis=1)[:, None] + 1e-6)
            matrix = rows / (I.sum(rows, axis=0)[None, :] + 1e-6)
        transition[t, :, :] = matrix
        layer[t, :] = I.cast(I.sum(pre[:, None] * I.cast(x[t, :, :], I.f32), axis=0), I.bf16)


@I.program
def mhc_pre(x, weight, scale, base):
    products = I.workspace(I.f32, (x.dim(0), 24))
    squares = I.workspace(I.f32, (x.dim(0),))
    post = I.output(I.f32, (x.dim(0), 4))
    transition = I.output(I.f32, (x.dim(0), 4, 4))
    layer = I.output(x.dtype, (x.dim(0), x.dim(2)))
    residual_projection(x, weight, products, squares)
    fuse_streams(products, squares, scale, base, x, post, transition, layer)
    return post, transition, layer
