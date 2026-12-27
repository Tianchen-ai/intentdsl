"""Stable selection, monotone cutoffs, and row-local sorting networks."""
import intentdsl as I


@I.kernel
def kmeans_assign(
    points: I.In[I.f16, ("M", "D")], centroids: I.In[I.f16, ("C", "D")],
    assignments: I.Out[I.i32, ("M",)], distances: I.Out[I.f32, ("M",)],
):
    I.require(centroids.dim(0) > 0)
    for point in I.parallel(points.dim(0)):
        best_distance = I.cast(I.inf, I.f32)
        best_cluster = I.cast(0, I.i32)
        sample = I.cast(points[point, :], I.f32)
        for cluster in I.ordered(centroids.dim(0)):
            delta = sample - I.cast(centroids[cluster, :], I.f32)
            distance = I.sum(delta * delta, axis=0)
            if distance < best_distance:
                best_distance = distance
                best_cluster = I.cast(cluster, I.i32)
        assignments[point] = best_cluster
        distances[point] = best_distance


@I.kernel
def sorted_nucleus_cutoff(
    probabilities: I.In[I.f32, ("M", "N")],
    cumulative: I.Out[I.f32, ("M", "N")], cutoff: I.Out[I.i32, ("M",)],
    threshold: I.f32,
):
    I.require(probabilities.dim(1) > 0)
    for row in I.parallel(probabilities.dim(0)):
        prefix = I.cumsum(probabilities[row, :], axis=0)
        cumulative[row, :] = prefix
        cutoff[row] = I.sum(I.cast(prefix < threshold, I.i32), axis=0) + 1


@I.kernel
def bitonic_sort_rows(
    values: I.In[I.f32, ("B", "N")], output: I.Out[I.f32, ("B", "N")],
):
    n = values.dim(1)
    I.require(n > 0 and (n & (n - 1)) == 0)
    for row in I.parallel(values.dim(0)):
        data = I.buffer((n,), I.f32, init=0.0)
        for j in I.ordered(n):
            data[j] = values[row, j]
        width = I.cast(2, I.index)
        while width <= n:
            stride = width // 2
            while stride > 0:
                # Insert a zero at the partner bit. This enumerates every
                # pair exactly once and keeps the two writes independent.
                for pair in I.ordered(n // 2):
                    i = pair + (pair & (0 - stride))
                    j = i + stride
                    lo = data[i]
                    hi = data[j]
                    swap = I.select((i & width) == 0, lo > hi, lo < hi)
                    data[i] = I.select(swap, hi, lo)
                    data[j] = I.select(swap, lo, hi)
                stride = stride >> 1
            width = width * 2
        output[row, :] = data[:]
