"""Ordered product domains and masked spatial windows."""
import intentdsl as I
from .._types import Element


@I.kernel
def ordered_product_prefix(x: I.In[I.f32, ("B", "M", "N")],
                           y: I.Out[I.f32, ("B", "M", "N")]):
    rows, cols = x.dim(1), x.dim(2)
    for b in I.parallel(x.dim(0)):
        stream = I.reshape(x[b, :, :], (rows * cols,))
        y[b, :, :] = I.reshape(I.cumsum(stream, axis=0), (rows, cols))


@I.kernel
def ordered_prefix_nested(x: I.In[I.f32, ("B", "M", "N")],
                          y: I.Out[I.f32, ("B", "M", "N")]):
    for b in I.parallel(x.dim(0)):
        state = I.f32(0)
        for row in I.ordered(x.dim(1)):
            for col in I.ordered(x.dim(2)):
                state = state + x[b, row, col]
                y[b, row, col] = state


@I.kernel(dtype_defaults={"Element": I.f16})
def conv1d_same(x: I.In[Element, ("B", "T")], weight: I.In[Element, ("W",)],
                y: I.Out[Element, ("B", "T")]):
    for b in I.parallel(x.dim(0)):
        for t in I.parallel(x.dim(1)):
            p = I.indices(I.domain(0, weight.dim(0))) + t - weight.dim(0) // 2
            samples = I.gather(x, (b, p), (p >= 0) & (p < x.dim(1)), I.cast(0, Element))
            y[b, t] = I.cast(I.sum(I.cast(samples, I.f32) * I.cast(weight[:], I.f32), axis=0), Element)


@I.fn
def products(x, weight, b, row, col):
    y = I.indices(I.domain(0, weight.dim(0))) + row - weight.dim(0) // 2
    z = I.indices(I.domain(0, weight.dim(1))) + col - weight.dim(1) // 2
    valid = ((y >= 0) & (y < x.dim(1)))[:, None] & ((z >= 0) & (z < x.dim(2)))[None, :]
    window = I.gather(x, (b, y[:, None], z[None, :]), valid, I.f16(0))
    return I.cast(window, I.f32) * I.cast(weight[:, :], I.f32)


@I.kernel
def conv2d_same(x: I.In[I.f16, ("B", "H", "W")], weight: I.In[I.f16, ("R", "S")],
                out: I.Out[I.f16, ("B", "H", "W")]):
    for b in I.parallel(x.dim(0)):
        for row in I.parallel(x.dim(1)):
            for col in I.parallel(x.dim(2)):
                prod = products(x, weight, b, row, col)
                out[b, row, col] = I.cast(I.sum(I.sum(prod, axis=1), axis=0), I.f16)


@I.kernel
def conv2d_reduce_order(x: I.In[I.f16, ("B", "H", "W")], weight: I.In[I.f16, ("R", "S")],
                        out: I.Out[I.f16, ("B", "H", "W")]):
    for b in I.parallel(x.dim(0)):
        for row in I.parallel(x.dim(1)):
            for col in I.parallel(x.dim(2)):
                prod = products(x, weight, b, row, col)
                out[b, row, col] = I.cast(I.sum(I.sum(prod, axis=0), axis=0), I.f16)
