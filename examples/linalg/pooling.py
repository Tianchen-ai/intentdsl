"""Padded 3 by 3 max pooling with stride two, with or without positions."""
import intentdsl as I

from .._types import Element


@I.fn
def _window(x, b, c, r, s):
    tap = I.indices(I.domain(0, 9))
    i = 2 * r - 1 + tap // 3
    j = 2 * s - 1 + tap % 3
    valid = (i >= 0) & (j >= 0) & (i < x.dim(2)) & (j < x.dim(3))
    return I.gather(x, (b, c, i, j), valid, I.neg_inf(x.dtype))


@I.kernel(dtype_defaults={"Element": I.f16})
def pool_values(x: I.In[Element, ("B", "C", "H", "W")],
                y: I.Out[Element, ("B", "C", "R", "S")]):
    I.require(y.dim(2) == (x.dim(2) + 1) // 2)
    I.require(y.dim(3) == (x.dim(3) + 1) // 2)
    for b in I.parallel(x.dim(0)):
        for c in I.parallel(x.dim(1)):
            for r in I.parallel(y.dim(2)):
                for s in I.parallel(y.dim(3)):
                    y[b, c, r, s] = I.max(_window(x, b, c, r, s), axis=0)


@I.kernel(dtype_defaults={"Element": I.f16})
def pool_positions(x: I.In[Element, ("B", "C", "H", "W")],
                   y: I.Out[Element, ("B", "C", "R", "S")],
                   where: I.Out[I.i64, ("B", "C", "R", "S")]):
    I.require(y.dim(2) == (x.dim(2) + 1) // 2)
    I.require(y.dim(3) == (x.dim(3) + 1) // 2)
    for b in I.parallel(x.dim(0)):
        for c in I.parallel(x.dim(1)):
            for r in I.parallel(y.dim(2)):
                for s in I.parallel(y.dim(3)):
                    peak, index = I.arg_reduce.max(_window(x, b, c, r, s), axis=0)
                    tap = I.cast(index, I.index)
                    i = 2 * r - 1 + tap // 3
                    j = 2 * s - 1 + tap % 3
                    # Padding can tie the maximum when a window contains
                    # only negative infinity. Use the first real position.
                    origin = I.maximum(2 * r - 1, 0) * x.dim(3) + I.maximum(2 * s - 1, 0)
                    y[b, c, r, s] = peak
                    pos = I.select(peak == I.neg_inf(x.dtype), origin, i * x.dim(3) + j)
                    where[b, c, r, s] = I.cast(pos, I.i64)


@I.program
def max_pool2d(x):
    y = I.output(x.dtype, (x.dim(0), x.dim(1), (x.dim(2) + 1) // 2, (x.dim(3) + 1) // 2))
    pool_values(x, y)
    return y


@I.program
def max_pool2d_with_indices(x):
    y = I.output(x.dtype, (x.dim(0), x.dim(1), (x.dim(2) + 1) // 2, (x.dim(3) + 1) // 2))
    indices = I.output(I.i64, (x.dim(0), x.dim(1), (x.dim(2) + 1) // 2, (x.dim(3) + 1) // 2))
    pool_positions(x, y, indices)
    return y, indices
