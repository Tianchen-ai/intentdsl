"""Ordered matrix algorithms with independent work inside each step."""
import intentdsl as I


@I.kernel
def lu_factor(
    a: I.In[I.f32, ("N", "N")],
    factors: I.Out[I.f32, ("N", "N")],
):
    """Packed LU without pivoting. Use inputs with nonzero elimination pivots."""
    n = a.dim(0)
    work = I.buffer((n, n), I.f32, init=0.0)
    work[:, :] = a[:, :]
    for k in I.ordered(n):
        for i in I.ordered(k + 1, n):
            multiplier = work[i, k] / work[k, k]
            work[i, k] = multiplier
            for j in I.ordered(k + 1, n):
                work[i, j] = work[i, j] - multiplier * work[k, j]
    factors[:, :] = work[:, :]


@I.kernel
def column_pivots(
    x: I.In[I.f32, ("N", "N")],
    values: I.Out[I.f32, ("N",)],
    positions: I.Out[I.i64, ("N",)],
):
    """Find the first strict minimum on each column from its diagonal down."""
    n = x.dim(0)
    for k in I.parallel(n):
        value = x[k, k]
        position = k
        for i in I.ordered(k + 1, n):
            candidate = x[i, k]
            better = candidate < value
            value = I.select(better, candidate, value)
            position = I.select(better, i, position)
        values[k] = value
        positions[k] = I.cast(position, I.i64)
