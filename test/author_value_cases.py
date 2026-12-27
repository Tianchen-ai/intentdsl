"""Independent language examples shared by lowering and GPU execution tests."""
import math as scalar_math
import intentdsl as I

MISSING = -7


@I.kernel
def select_entry(x: I.In[I.f32, (16, 32)], col: I.In[I.i64, (16,)],
                 y: I.Out[I.f32, (16,)]):
    for i in I.parallel(16):
        pos = col[i]
        y[i] = I.select(pos != MISSING, x[i, pos], I.f32(0.0))


@I.kernel
def row_min_order(x: I.In[I.f32, (1024, 1024)], value: I.Out[I.f32, (1024,)],
                  index: I.Out[I.i64, (1024,)]):
    v, p = I.arg_reduce.min(x[:, :], axis=1)
    value[:] = v
    index[:] = I.cast(p, I.i64)


@I.kernel
def local_spread(x: I.In[I.f32, (4, 32, 32, 32)],
                 out: I.Out[I.f32, (4, 1, 16, 16)]):
    a = x[:, :, :, :]
    energy = I.sum(a * a, axis=1, keepdims=True, acc=I.f32)
    total = I.sum(a, axis=1, keepdims=True, acc=I.f32)
    spread = energy - total * total * I.f32(0.03125)
    samples = I.unfold(spread, (3, 3), padding=1, stride=2)
    out[:, :, :, :] = I.sum(samples, axis=(4, 5), acc=I.f32)


@I.kernel
def guarded_shift(x: I.In[I.f32, (134021,)], result: I.Out[I.f32, ()]):
    values = x[:]
    smallest = I.min(values, axis=0)
    diff = values - smallest
    total = I.sum(diff, axis=0, acc=I.f32)
    invalid = I.any(I.isnan(values), axis=0)
    result[()] = I.select(invalid, smallest, I.select(I.isinf(smallest), smallest, total))


@I.kernel
def running_correlation(x: I.In[I.f32, (32, 32)], out: I.Out[I.f32, (32, 32)]):
    a = I.buffer((32, 32), I.f32, init=0.0)
    b = I.buffer((32, 32), I.f32, init=0.0)
    a[:, :] = x[:, :]
    axis = I.indices(I.domain(0, 32))
    b[:, :] = I.cast(axis[:, None] == axis[None, :], I.f32)
    for r in I.ordered(4):
        for k in I.parallel(16):
            p = (k + r) % 16
            q = 16 + k
            u = a[:, p]
            v = a[:, q]
            scale = I.sum(u * v, axis=0) / I.f32(32.0)
            lhs = b[:, p]
            rhs = b[:, q]
            a[:, p] = u - scale * v
            a[:, q] = v + I.f32(0.25) * u
            b[:, p] = lhs + scale * rhs
            b[:, q] = rhs - scale * lhs
    factors = I.sum(a[:, :] * a[:, :], axis=0, acc=I.f32)
    z = a[:, :] * I.rsqrt(I.f32(0.5) + factors[None, :])
    out[:, :] = I.matmul(z, I.transpose(b[:, :], (1, 0)), acc=I.f32)


@I.kernel
def short_basis(x: I.In[I.f32, (65539, 3, 8)], w: I.In[I.f32, (6, 3, 8)],
                b: I.In[I.f32, (6,)], out: I.Out[I.f32, (6, 65539)]):
    z = I.einsum("ijk,ljk->li", x[:, :, :], w[:, :, :], acc=I.f32)
    out[:, :] = z + b[:, None]


@I.kernel
def conditional_row_update(a: I.InOut[I.f32, (128, 128)], preserve: I.Constexpr[I.bool]):
    for j in I.ordered(8):
        anchor = a[j, :]
        a[j, j] = a[j, j] + I.f32(0.25)
        for i in I.parallel(128):
            dot = I.sum(a[i, :] * anchor, axis=0, acc=I.f32)
            old = a[i, j]
            if preserve:
                a[i, j] = I.select(i > j, dot, old)
            else:
                a[i, j] = I.select(i > j, dot, old + I.f32(0.25))


@I.kernel
def changing_prefix(a: I.InOut[I.f32, (128, 128)], weights: I.In[I.f32, (128,)]):
    cols = I.indices(I.domain(0, 128))
    for step in I.ordered(17):
        products = a[:, :] * weights[None, :]
        selected = I.select((cols < step)[None, :], products, I.f32(0.0))
        a[:, step] = I.sum(selected, axis=1, acc=I.f32)


@I.kernel
def private_prefix(a: I.In[I.f32, (128, 128)], b: I.In[I.f32, (128,)],
                   y: I.Out[I.f32, (128,)]):
    x = I.buffer((128, 1), I.f32, init=0.0)
    ids = I.indices(I.domain(0, 128))
    for i in I.ordered(128):
        v = x[:, 0]
        part = I.sum(I.select(ids < i, a[i, :] * v, I.f32(0.0)), axis=0)
        x[i, 0] = b[i] - part
    y[:] = x[:, 0]


@I.kernel
def rank_feedback(a: I.InOut[I.f32, (192, 256)], scale: I.In[I.f32, (7,)]):
    for step in I.ordered(7):
        old_row = a[step, :]
        old_column = a[:, step]
        a[:, :] = a[:, :] - old_column[:, None] * scale[step] * old_row[None, :]


@I.kernel
def streamed_update(a: I.InOut[I.f32, (128, 64)], z: I.InOut[I.f32, (128,)]):
    for j in I.ordered(3):
        left = a[:, j]
        right = a[j, :]
        a[:, :] = a[:, :] - left[:, None] * right[None, :]
        z[:] = z[:] + left


@I.kernel
def guarded_residuals(x: I.InOut[I.f32, (64, 64)]):
    for j in I.ordered(64):
        norm = I.sum(x[j, :] * x[j, :], axis=0)
        x[j, j] = I.f32(0.5) + norm
        for i in I.parallel(64):
            if i > j:
                dot = I.sum(x[i, :] * x[j, :], axis=0)
                x[i, j] = dot * I.f32(0.125)
        for i in I.parallel(64):
            if i < j:
                s = I.sum(x[i, :] * x[j, :], axis=0)
                x[i, j] = s * I.f32(0.25)


@I.kernel
def column_feedback(x: I.InOut[I.f32, (128, 35)]):
    for i in I.ordered(7):
        a = x[:, :]
        energy = I.sum(a * a, axis=0, acc=I.f32)
        x[:, :] = a - energy[None, :] * a * I.f32(0.001)


@I.kernel
def grouped_residuals(x: I.In[I.f32, (3, 24, 8192)], scale: I.In[I.f32, (24,)],
                      out: I.Out[I.f32, (3, 24, 8192)]):
    g = I.reshape(x[:, :, :], (3, 3, 8, 8192))
    avg = I.mean(g, axis=(2, 3), acc=I.f32, keepdims=True)
    d = g - avg
    dev = I.mean(I.abs(d), axis=(2, 3), acc=I.f32, keepdims=True)
    y = I.reshape(d + dev, (3, 24, 8192))
    out[:, :, :] = y * scale[None, :, None]


@I.kernel
def vector_deviation(x: I.In[I.f32, (262144,)], y: I.Out[I.f32, ()]):
    data = x[:]
    center = I.sum(data, axis=0, acc=I.f32) / I.f32(262144.0)
    delta = data - center
    y[()] = I.sum(delta * delta, axis=0, acc=I.f32) / I.f32(262144.0)


@I.kernel
def scalar_deviation(x: I.In[I.f32, (134021,)], y: I.Out[I.f32, ()]):
    data = x[:]
    center = I.sum(data, axis=0, acc=I.f32) / I.f32(134021.0)
    offset = I.abs(data - center)
    y[()] = I.sum(offset, axis=0, acc=I.f32) / I.f32(134021.0)


@I.kernel
def long_centered_map(x: I.In[I.f32, (3, 7, 83, 67)],
                      y: I.Out[I.f32, (3, 7, 83, 67)]):
    data = x[:, :, :, :]
    center = I.mean(data, axis=(1, 2, 3), acc=I.f32, keepdims=True)
    delta = data - center
    deviation = I.mean(I.abs(delta), axis=(1, 2, 3), acc=I.f32, keepdims=True)
    y[:, :, :, :] = delta / (deviation + I.f32(0.125))


@I.kernel
def sliced_trailing_update(x: I.In[I.f32, (96, 97)], y: I.Out[I.f32, (96, 97)]):
    work = I.buffer((96, 97), I.f32, init=0.0)
    work[:, :] = x[:, :]
    for p in I.ordered(96):
        for i in I.parallel(p + 1, 96):
            w = work[i, p] * I.f32(0.125)
            work[i, p] = w
            work[i, p + 1:97] = work[i, p + 1:97] - w * work[p, p + 1:97]
    y[:, :] = work[:, :]


@I.kernel
def shifted_private_copy(x: I.In[I.f32, (32, 64)], out: I.Out[I.f32, (32, 64)]):
    work = I.buffer((32, 64), I.f32, init=0.0)
    work[:, :] = x[:, :]
    for step in I.ordered(2):
        for i in I.parallel(32):
            work[i, 1:64] = work[i, 0:63] + I.f32(1.0)
    out[:, :] = work[:, :]


@I.kernel
def trailing_update(x: I.In[I.f32, (96, 97)], y: I.Out[I.f32, (96, 97)]):
    work = I.buffer((96, 97), I.f32, init=0.0)
    work[:, :] = x[:, :]
    for p in I.ordered(96):
        for i in I.ordered(p + 1, 96):
            w = work[i, p] * I.f32(0.125)
            work[i, p] = w
            for j in I.ordered(p + 1, 97):
                work[i, j] = work[i, j] - w * work[p, j]
    y[:, :] = work[:, :]


@I.kernel
def patch_bank(x: I.In[I.f32, (3, 16, 11, 18)], w: I.In[I.f32, (64, 16, 3, 3)],
               y: I.Out[I.f32, (3, 64, 9, 16)]):
    patches = I.unfold(x, (3, 3), padding=0)
    y[:, :, :, :] = I.einsum("nchwij,rcij->nrhw", patches, w, acc=I.f32)


@I.kernel
def shallow_scores(x: I.In[I.f32, (32, 2048)], bank: I.In[I.f32, (512, 2048)],
                   bias: I.In[I.f32, (512,)], y: I.Out[I.f32, (32, 512)]):
    dots = I.matmul(x, bank, transpose_rhs=True, acc=I.f32)
    y[:, :] = I.abs(dots + bias[None, :])


@I.kernel
def repeated_predicate(x: I.In[I.f32, (131072,)], mask: I.In[I.bool, (131072,)],
                       y: I.Out[I.f32, (65536,)]):
    pos = I.cumsum(I.cast(mask[:], I.i32), axis=0, inclusive=False)
    I.scatter_unique(y, pos, x[:] + I.f32(1), valid=mask[:])


@I.kernel
def projected_features(x: I.In[I.f32, (16, 32, 32, 32)],
                       w: I.In[I.f32, (32, 32, 3, 3)],
                       b: I.In[I.f32, (32,)],
                       y: I.Out[I.f32, (16, 32, 32, 32)]):
    patches = I.unfold(x, (3, 3), padding=1)
    a = I.einsum("bchwkl,fckl->bfhw", patches, w, acc=I.f32)
    y[:] = a + b[None, :, None, None]


@I.kernel
def projected_square(x: I.In[I.f32, (1024, 512)], w: I.In[I.f32, (512, 1024)],
                     y: I.Out[I.f32, (1024, 1024)]):
    v = I.matmul(x, w, acc=I.f32)
    y[:] = I.abs(v) + I.f32(0.25)


@I.kernel
def lower_projection(a: I.In[I.f32, (32, 32)], b: I.InOut[I.f32, (32, 32)]):
    for k in I.ordered(32):
        for j in I.parallel(32):
            if j > k:
                b[j, k] = a[j, k] - I.sum(a[j, :] * a[k, :], axis=0)


@I.kernel
def bank_distance(x: I.In[I.f32, (256, 320)], w: I.In[I.f32, (288, 320)],
                  out: I.Out[I.f32, (1,)]):
    a = I.matmul(x[:, :], w[:, :], transpose_rhs=True, acc=I.f32)
    out[0] = I.sum(I.abs(a), axis=(1, 0), acc=I.f32)


@I.kernel
def gram_residual(x: I.In[I.f32, (128, 64)], b: I.In[I.f32, (128, 128)],
                  y: I.Out[I.f32, (1,)]):
    gram = I.matmul(x[:, :], x[:, :], transpose_rhs=True, acc=I.f32)
    y[0] = I.sum(I.abs(gram - b[:, :]), axis=(1, 0), acc=I.f32)


@I.kernel
def cross_residual(x: I.In[I.f32, (128, 64)], w: I.In[I.f32, (128, 64)],
                   b: I.In[I.f32, (128, 128)], y: I.Out[I.f32, (1,)]):
    score = I.matmul(x[:, :], w[:, :], transpose_rhs=True, acc=I.f32)
    y[0] = I.sum(I.abs(score - b[:, :]), axis=(1, 0), acc=I.f32)


@I.kernel
def energy_per_row(x: I.In[I.f32, (128, 64)], w: I.In[I.f32, (64, 256)],
                   y: I.Out[I.f32, (128,)]):
    z = I.matmul(x[:, :], w[:, :], acc=I.f32)
    y[:] = I.sum(z * z, axis=1, acc=I.f32)


@I.kernel
def shared_column_sum(x: I.In[I.f32, (11, 128, 128)], z: I.In[I.f32, (11, 128, 128)],
                      out: I.Out[I.f32, (11, 128)]):
    delta = x[:, :, :] - z[:, :, :]
    energy = I.sum(delta * delta, axis=2)
    out[:, :] = energy - I.mean(energy, axis=1, keepdims=True)


@I.kernel
def shared_projection(x: I.In[I.f32, (15, 128)], w: I.In[I.f32, (256, 128)],
                      out: I.Out[I.f32, (15, 256)]):
    products = I.matmul(x[:, :], w[:, :], transpose_rhs=True, acc=I.f32)
    out[:, :] = products - I.max(products, axis=1, keepdims=True)


@I.kernel
def short_projection(x: I.InOut[I.f32, (512, 9)]):
    for k in I.ordered(3):
        values = x[:, :]
        avg = I.sum(values, axis=0) * I.f32(0.001953125)
        x[:, :] = values - avg[None, :] + I.f32(1.0)


@I.kernel
def segmented_counts(x: I.In[I.bool, (262144,)], y: I.Out[I.i32, (262144,)]):
    cells = I.cast(I.reshape(x[:], (16384, 16)), I.i32)
    y[:] = I.reshape(I.cumsum(cells, axis=1), (262144,))


@I.kernel
def row_totals(x: I.In[I.i32, (262144,)], y: I.Out[I.i32, (8192,)]):
    cells = I.reshape(x[:], (8192, 32))
    y[:] = I.sum(cells, axis=1, acc=I.i32)


@I.kernel
def narrowed_rows(x: I.In[I.f32, (67,)], out: I.Out[I.f32, (71,)]):
    ids = I.indices(I.domain(0, 67))
    for i in I.ordered(71):
        out[i] = I.sum(I.select(ids >= i, x[:], I.f32(0.0)), axis=0)


@I.kernel
def paired_projection(x: I.In[I.f32, (32, 32)], out: I.Out[I.f32, (32, 32)]):
    a = I.buffer((32, 32), I.f32, init=0.0)
    a[:, :] = x[:, :]
    for r in I.ordered(7):
        for i in I.parallel(16):
            p = (i + r) % 16
            q = 16 + (i + 2 * r) % 16
            u = a[:, p]
            v = a[:, q]
            scale = I.sum(u * v, axis=0) / I.f32(64.0)
            a[:, p] = u - scale * v
            a[:, q] = v + I.f32(0.25) * u
    out[:, :] = a[:, :]


@I.kernel
def repeated_projection(x: I.In[I.f32, (32, 32)], out: I.Out[I.f32, (32, 32)]):
    a = I.buffer((32, 32), I.f32, init=0.0)
    a[:, :] = x[:, :]
    for r in I.ordered(7):
        for i in I.ordered(16):
            p = (i + r) % 15
            q = 16 + (i + 2 * r) % 16
            u = a[:, p]
            v = a[:, q]
            scale = I.sum(u * v, axis=0) / I.f32(64.0)
            a[:, p] = u - scale * v
            a[:, q] = v + I.f32(0.25) * u
    out[:, :] = a[:, :]


@I.kernel
def private_column_pair(x: I.In[I.f32, (67, 13)], out: I.Out[I.f32, (67, 13)]):
    work = I.buffer((67, 13), I.f32, init=0.0)
    work[:, :] = x[:, :]
    for k in I.ordered(6):
        for j in I.ordered(k + 1, 13):
            a = work[:, k]
            b = work[:, j]
            work[:, k] = b + I.f32(1.0)
            work[:, j] = -a
    out[:, :] = work[:, :]


@I.kernel
def private_tail(x: I.In[I.f32, (33, 65)], out: I.Out[I.f32, (33, 65)]):
    work = I.buffer((33, 65), I.f32, init=0.0)
    work[:, :] = x[:, :]
    for k in I.ordered(32):
        for j in I.ordered(k + 1, 33):
            work[j, k + 1:65] = work[j, k + 1:65] - work[k, k + 1:65]
    out[:, :] = work[:, :]


@I.kernel
def centered_volume(x: I.In[I.f32, (7, 5, 9, 37)], out: I.Out[I.f32, (7, 5, 9, 37)]):
    values = x[:, :, :, :]
    center = I.mean(values, axis=(1, 2, 3), keepdims=True)
    diff = values - center
    norm = I.sum(diff * diff, axis=(1, 2, 3), keepdims=True)
    out[:, :, :, :] = I.rsqrt(norm + I.f32(1.0)) * diff


@I.kernel
def paired_cells(x: I.In[I.f32, (11, 3, 32, 32)], y: I.In[I.f32, (11, 3, 32, 32)],
                 out: I.Out[I.f32, (11,)]):
    a = I.reshape(x[:, :, :, :], (11, 3, 16, 2, 16, 2))
    b = I.reshape(y[:, :, :, :], (11, 3, 16, 2, 16, 2))
    prod = I.sum(a, axis=(3, 5)) * I.sum(b, axis=(3, 5))
    out[:] = I.sum(prod, axis=(1, 2, 3))


@I.kernel
def moving_square(x: I.InOut[I.f32, (19, 11)], z: I.Out[I.f32, (11,)]):
    for k in I.ordered(11):
        old = x[k:, k:]
        x[k:, k:] = old + I.f32(1.0)
        z[k] = I.sum(I.sum(old, axis=1), axis=0)


@I.kernel
def private_row_steps(x: I.In[I.f32, (33, 65)], y: I.Out[I.f32, (33, 65)]):
    work = I.buffer((33, 65), I.f32, init=0.0)
    work[:, :] = x[:, :]
    for i in I.ordered(32):
        for j in I.ordered(i + 1, 65):
            work[i + 1, j] = work[i + 1, j] + work[i, j]
    y[:, :] = work[:, :]


@I.kernel
def private_column_dependence(x: I.In[I.f32, (33, 65)], y: I.Out[I.f32, (33, 65)]):
    work = I.buffer((33, 65), I.f32, init=0.0)
    work[:, :] = x[:, :]
    for i in I.ordered(33):
        for j in I.ordered(i + 1, 65):
            work[i, j] = work[i, j] + work[i, j - 1]
    y[:, :] = work[:, :]


@I.kernel
def pivot_snapshot(x: I.InOut[I.f64, (65, 8)], out: I.Out[I.f64, (8,)]):
    for k in I.ordered(8):
        col = x[:, k]
        x[k, k] = I.f64(-17.0)
        old = col[k]
        out[k] = I.sum(col * old, axis=0, acc=I.f64)


@I.kernel
def reflect_intervals(x: I.InOut[I.f32, (33, 33)]):
    for p in I.ordered(5):
        for q in I.ordered(p + 1, 9):
            for i in I.ordered(p):
                a = x[i, p]
                b = x[i, q]
                x[i, p] = b
                x[p, i] = b
                x[i, q] = a
                x[q, i] = a
            for i in I.ordered(p + 1, q):
                a = x[p, i]
                b = x[i, q]
                x[p, i] = b
                x[i, p] = b
                x[i, q] = a
                x[q, i] = a
            for i in I.ordered(q + 1, 33):
                a = x[p, i]
                b = x[q, i]
                x[p, i] = b
                x[i, p] = b
                x[q, i] = a
                x[i, q] = a


@I.kernel
def rank_updates(x: I.InOut[I.f32, (96, 128)], directions: I.In[I.f32, (3, 96)]):
    for k in I.ordered(3):
        column = directions[k, :]
        old = x[:, :]
        weights = I.sum(column[:, None] * old, axis=0, acc=I.f32)
        x[:, :] = old - column[:, None] * weights[None, :]


@I.kernel
def masked_rank_updates(x: I.InOut[I.f32, (96, 20)], directions: I.In[I.f32, (3, 96)]):
    row = I.indices(I.domain(0, 96))
    for k in I.ordered(3):
        column = directions[k, :]
        old = x[:, :]
        weights = I.sum(I.select((row >= k)[:, None], column[:, None] * old,
                                 I.f32(0.0)), axis=0, acc=I.f32)
        x[:, :] = old - column[:, None] * weights[None, :]


@I.kernel
def previous_row(x: I.InOut[I.f32, (96, 128)]):
    for k in I.ordered(2):
        for i in I.ordered(96):
            for j in I.parallel(128):
                x[i, j] = x[(i + 95) % 96, j] + I.f32(1.0)


@I.kernel
def overlapping_columns(x: I.InOut[I.f32, (65, 7)]):
    for left in I.ordered(7):
        for right in I.ordered(7):
            for i in I.parallel(65):
                a = x[i, left]
                b = x[i, right]
                x[i, left] = b + I.f32(2.0)
                x[i, right] = a - I.f32(3.0)


@I.kernel
def sequential_columns(x: I.InOut[I.f32, (65, 7)]):
    for left in I.ordered(7):
        for right in I.ordered(7):
            for i in I.parallel(65):
                x[i, left] = x[i, right] + I.f32(2.0)
                x[i, right] = x[i, left] - I.f32(3.0)


@I.kernel
def overlapping_intervals(x: I.InOut[I.f32, (33, 33)]):
    for p in I.ordered(5):
        for q in I.ordered(p + 1, 9):
            for i in I.ordered(33):
                x[i, q] = x[p, i] + I.f32(1.0)


@I.kernel
def indexed_panel(x: I.In[I.f32, (32, 16)], out: I.Out[I.f32, (32, 16)]):
    state = I.buffer((32, 16), I.f32, init=0.0)
    state[:, :] = x[:, :]
    for i in I.ordered(1, 32):
        for j in I.ordered(16):
            state[i, j] = state[i, j] - state[i - 1, j]
    out[:, :] = state[:, :]


@I.kernel
def joined_state(x: I.In[I.f32, (65, 512)], b: I.In[I.f32, (65,)],
                 out: I.Out[I.f32, (65,)]):
    table = I.buffer((65, 513), I.f32, init=0.0)
    for i in I.ordered(65):
        for j in I.ordered(512):
            table[i, j] = x[i, j]
        table[i, 512] = b[i]
    for i in I.ordered(65):
        for j in I.ordered(512):
            table[i, j] = table[i, j] + table[i, 512]
    for i in I.parallel(65):
        out[i] = table[i, i * 8]


@I.kernel
def row_residual(x: I.In[I.f32, (128, 64)], ix: I.In[I.i64, (128,)],
                 result: I.Out[I.f32, (1,)], shifted: I.Out[I.f32, (128, 64)]):
    a = x[:, :]
    key = ix[:]
    valid = key >= I.i64(0)
    row = I.indices(I.domain(0, 128))
    chosen = I.gather(a, (row, I.cast(key, I.index)), valid, I.f32(0.0))
    peak = I.max(a, axis=1)
    diff = a - peak[:, None]
    energy = I.sum(diff * diff, axis=1)
    result[0] = I.sum(I.select(valid, energy + chosen, I.f32(0.0)), axis=0)
    shifted[:, :] = diff


@I.kernel
def scatter_valid(x: I.In[I.f32, (805,)], keys: I.In[I.i64, (805,)],
                  mask: I.In[I.bool, (805,)], out: I.Out[I.f32, (321,)]):
    pos = I.reshape(I.reshape(keys[:], (115, 7)), (805,))
    I.scatter_unique(out, I.cast(pos, I.index), x[:] + I.f32(2.0), valid=mask[:])


@I.kernel
def windowed_vectors(x: I.In[I.f32, (5, 13)], y: I.Out[I.f32, (5, 9)]):
    for i in I.parallel(5):
        patches = I.unfold(x[i, 2:11], (3,), padding=1)
        y[i, :] = I.sum(patches, axis=1) + I.mean(x[i, 2:11])


@I.kernel
def plane_updates(x: I.In[I.f32, (23, 65)], y: I.Out[I.f32, (23, 2, 65)]):
    a = x[:, :]
    y[:, 1, :] = a + I.f32(2.0)
    y[:, 0, :] = -a


@I.kernel
def dense_filter(x: I.In[I.f32, (131072,)], keep: I.In[I.bool, (131072,)],
                 dst: I.Out[I.f32, (65536,)]):
    bits = keep[:]
    keys = I.cumsum(I.cast(bits, I.i32), axis=0, inclusive=False)
    I.scatter_unique(dst, I.cast(keys, I.index), x[:] + I.f32(1.0), valid=bits)


@I.kernel
def exclusive_filter(x: I.In[I.f32, (33799,)], keep: I.In[I.bool, (33799,)],
                     dst: I.Out[I.f32, (3511,)]):
    bits = keep[:]
    keys = I.cumsum(I.cast(bits, I.i32), axis=0, inclusive=False)
    I.scatter_unique(dst, I.cast(keys, I.index), -x[:], valid=bits)


@I.kernel
def inclusive_filter(x: I.In[I.f32, (33799,)], keep: I.In[I.bool, (33799,)],
                     dst: I.Out[I.f32, (3511,)]):
    bits = keep[:]
    keys = I.cumsum(I.cast(bits, I.i32), axis=0) - I.i32(1)
    I.scatter_unique(dst, I.cast(keys, I.index), x[:] * x[:], valid=bits)


@I.kernel
def regrouped_center(x: I.In[I.f32, (4, 6, 5, 67)], dst: I.Out[I.f32, (4, 6, 5, 67)]):
    groups = I.reshape(x[:, :, :, :], (4, 3, 2, 5, 67))
    center = I.mean(groups, axis=(4, 3, 2), keepdims=True, acc=I.f32)
    dst[:, :, :, :] = I.reshape(groups - center, (4, 6, 5, 67))


@I.kernel
def nested_extrema(x: I.In[I.f32, (37, 71)], y: I.Out[I.f32, (37, 71)],
                   total: I.Out[I.f32, (1,)]):
    a = x[:, :]
    peaks = I.max(a, axis=1, keepdims=True)
    troughs = I.min(a, axis=1, keepdims=True)
    y[:, :] = a - peaks
    total[0] = I.sum(troughs[:, 0], axis=0)


@I.kernel
def moving_patches(x: I.In[I.f32, (2, 3, 15)], y: I.Out[I.f32, (2, 3, 7, 3)]):
    y[:, :, :, :] = I.unfold(x, (3,), stride=2, padding=1, dilation=2)


@I.kernel
def transformed_windows(x: I.In[I.f32, (7, 29)], y: I.Out[I.f32, (7, 15)]):
    values = I.cos(x[:, :] + I.f32(0.25))
    windows = I.unfold(values, (3,), stride=2, padding=1)
    y[:, :] = I.sum(windows, axis=2)


@I.kernel
def state_product(x: I.In[I.f32, (8, 8)], v: I.In[I.f32, (8, 8)],
                  y: I.Out[I.f32, (8, 8)]):
    state = I.buffer((8, 8), I.f32, init=0.0)
    state[:, :] = x[:, :]
    for r in I.ordered(8):
        state[r, r] = state[r, r] + I.f32(2.)
    y[:, :] = I.matmul(state, v[:, :], acc=I.f32)


@I.kernel
def neighborhood_product(x: I.In[I.f32, (2, 5, 8, 16)], w: I.In[I.f32, (32, 5, 3, 3)],
                         b: I.In[I.f32, (32,)], y: I.Out[I.f32, (2, 32, 8, 16)]):
    patches = I.unfold(x, (3, 3), padding=1)
    result = I.contract(patches, w[:, :, :, :], axes=((1, 4, 5), (1, 2, 3)), acc=I.f32)
    y[:, :, :, :] = I.transpose(result, (0, 3, 1, 2)) + b[None, :, None, None]


@I.kernel
def singleton_product(x: I.In[I.f32, (1, 3, 16, 32)], w: I.In[I.f32, (32, 3, 3, 3)],
                      y: I.Out[I.f32, (1, 32, 16, 32)]):
    v = I.unfold(x, (3, 3), padding=1)
    c = I.contract(v, w, axes=((1, 4, 5), (1, 2, 3)), acc=I.f32)
    y[:, :, :, :] = I.maximum(I.transpose(c, (0, 3, 1, 2)), I.f32(0.0))


@I.kernel
def partial_product(x: I.In[I.f32, (1, 3, 9, 11)], w: I.In[I.f32, (65, 3, 3, 3)],
                    b: I.In[I.f32, (65,)], y: I.Out[I.f32, (1, 65, 9, 11)]):
    patches = I.unfold(x, (3, 3), padding=1)
    conv = I.einsum("bchwij,fcij->bfhw", patches, w, acc=I.f32)
    y[:, :, :, :] = conv + b[None, :, None, None]


@I.kernel
def gram_activation(x: I.In[I.f32, (128, 128)], y: I.Out[I.f32, (128, 128)]):
    gram = I.matmul(x[:, :], I.transpose(x[:, :], (1, 0)), acc=I.f32)
    y[:, :] = I.erf(gram)


@I.kernel
def squeezed_dot(x: I.In[I.f32, (256, 1024)], v: I.In[I.f32, (1024,)],
                 y: I.Out[I.f32, (256,)]):
    values = I.matmul(x[:, :], I.reshape(v[:], (1024, 1)), acc=I.f32)
    y[:] = I.sigmoid(I.reshape(values, (256,)))


@I.kernel
def named_contraction(x: I.In[I.f32, (2, 5, 8, 16)], w: I.In[I.f32, (32, 5, 3, 3)],
                      y: I.Out[I.f32, (2, 32, 8, 16)]):
    panels = I.unfold(x, (3, 3), padding=1)
    y[:, :, :, :] = I.einsum("bchwij,fcij->bfhw", panels, w, acc=I.f32)


@I.kernel
def gated_projection(x: I.In[I.f32, (128, 384)], basis: I.In[I.f32, (384, 256)],
                     bias: I.In[I.f32, (256,)], y: I.Out[I.f32, (128, 256)]):
    value = I.matmul(x, basis, acc=I.f32) + bias[None, :]
    y[:, :] = I.select(value > I.f32(0.125), value, I.f32(0.0))


@I.kernel
def collapsed_axes(a: I.In[I.f32, (32, 4, 3, 8)], b: I.In[I.f32, (3, 8, 128)],
                   c: I.Out[I.f32, (32, 4, 128)]):
    left = I.reshape(a[:, :, :, :], (128, 24))
    right = I.reshape(b[:, :, :], (24, 128))
    product = I.matmul(left, right, acc=I.f32)
    c[:, :, :] = I.reshape(I.rsqrt(I.abs(product) + I.f32(1.0)), (32, 4, 128))


@I.kernel
def mixed_product(x: I.In[I.f16, (128, 256)], w: I.In[I.f16, (256, 256)],
                  r: I.In[I.f16, (128, 256)], y: I.Out[I.f16, (128, 256)]):
    z = I.matmul(x, w, acc=I.f32)
    y[:, :] = I.cast(z + I.cast(r[:, :], I.f32), I.f16)


@I.kernel
def extremum_payload(x: I.In[I.f16, (513,)], ids: I.In[I.i64, (513,)],
                     y: I.Out[I.i64, ()]):
    _, i = I.arg_reduce.max(x, axis=0)
    y[()] = I.gather(ids[:], (i,), i < 512, I.i64(-1))


@I.kernel
def projected_read(x: I.In[I.f32, (11, 8)], ids: I.In[I.i64, (5, 8)],
                   out: I.Out[I.f32, (5, 8)]):
    col = I.indices(I.domain(0, 8))[None, :]
    out[:, :] = x[I.cast(ids, I.index), col]


@I.kernel
def guarded_read(x: I.In[I.i64, (17,)], y: I.Out[I.i64, (19,)]):
    source = x[:]
    i = I.indices(I.domain(0, 19))
    y[:] = I.gather(source, (i,), i < 17, I.i64(-1))


@I.kernel
def kept(x: I.In[I.f32, (3, 5, 4)], out: I.Out[I.f32, (1, 5, 1)]):
    out[:, :, :] = I.sum(x, axis=(0, -1), keepdims=True)


@I.kernel
def join_values(x: I.In[I.f32, (11, 2)], y: I.In[I.f32, (11, 5)],
                out: I.Out[I.f32, (11, 7)]):
    out[:, :] = I.join(x, y, axis=1)


@I.kernel
def scalar_pair(x: I.In[I.f32, ("N",)], v: I.Out[I.f32, ()], i: I.Out[I.i64, ()]):
    value, pos = I.arg_reduce.max(x, axis=0)
    v[()] = value
    i[()] = I.cast(pos, I.i64)


@I.kernel
def shifted_rows(x: I.In[I.f32, (32, 128)], c: I.In[I.f32, ()],
                 y: I.Out[I.f32, (32,)]):
    y[:] = I.sum(x - c[()], axis=1)


@I.kernel
def row_endpoints(x: I.In[I.f32, (17, 1027)], lo: I.Out[I.f32, (17,)],
                  hi: I.Out[I.f32, (17,)]):
    lo[:] = I.min(x[:, :], axis=1)
    hi[:] = I.max(x[:, :], axis=1)


@I.kernel
def translated_rows(x: I.In[I.f32, (32, 1024)], out: I.Out[I.f32, (32, 1024)]):
    peak = I.max(x[:, :], axis=1)
    weights = I.exp(x[:, :] - peak[:, None])
    out[:, :] = weights / I.sum(weights, axis=1)[:, None]


@I.kernel
def collapsed_maximum(x: I.In[I.f32, (17459,)], y: I.Out[I.f32, (17,)]):
    rows = I.reshape(x[:], (17, 1027))
    for i in I.parallel(17):
        y[i] = I.max(rows[i, :], axis=0)


@I.kernel
def row_mean(x: I.In[I.f16, ("M", "K")], out: I.Out[I.f32, ("M",)]):
    out[:] = I.mean(x, axis=-1)


@I.kernel
def rank_average(x: I.In[I.f32, (3, 5, 4)], out: I.Out[I.f32, (1, 5, 1)]):
    out[:, :, :] = I.mean(x, axis=(0, 2), keepdims=True)


@I.kernel
def positions(x: I.In[I.f32, (19, 65)], out: I.Out[I.i64, (19,)]):
    out[:] = I.cast(I.argmin(x, axis=-1), I.i64)


@I.kernel
def descending(x: I.In[I.f32, (19, 65)], out: I.Out[I.f32, (19,)]):
    for row in I.parallel(19):
        total = I.f32(0.0)
        for i in I.ordered(64, -1, -3):
            total = total * I.f32(0.5) + x[row, i]
        out[row] = total


@I.kernel
def row_update(a: I.InOut[I.f32, (96, 96)], v: I.In[I.f32, (96,)]):
    value = I.contract(a[:, :], v[:], axes=((1,), (0,)), acc=I.f32)
    for row in I.parallel(96):
        a[row, 1] = value[row]


@I.kernel
def column_update(x: I.In[I.f32, (5, 8)], out: I.Out[I.f32, (5, 8)]):
    state = I.buffer((5, 8), I.f32, init=0.0)
    state[:, :] = x[:, :]
    for j in I.ordered(8):
        column = state[:, j]
        norm = I.sum(column * column, axis=0)
        state[:, j] = column - norm * state[:, 0]
    out[:, :] = state[:, :]


@I.kernel
def private_columns(x: I.In[I.f32, (13, 7)], out: I.Out[I.f32, (13, 7)]):
    state = I.buffer((13, 7), I.f32, init=0.0)
    state[:, :] = x[:, :]
    rows = I.indices(I.domain(0, 13))
    for j in I.ordered(7):
        v = state[rows, j]
        state[:, j] = v + state[:, 0]
    out[:, :] = state[:, :]


@I.kernel
def copy_then_update(x: I.InOut[I.f32, (8, 17)]):
    old = x[:, :]
    for i in I.ordered(8):
        x[i, :] = old[7 - i, :] + I.f32(2.0)


@I.kernel
def shifted_join(x: I.In[I.f32, (1025,)], y: I.Out[I.f32, (1025,)]):
    y[:] = I.join(x[512:], x[:512], axis=0)


@I.kernel
def special_literals(x: I.In[I.f32, (37,)], y: I.Out[I.f32, (37,)]):
    z = I.f32(float("nan"))
    inf = I.f32(float("inf"))
    y[:] = I.select(x[:] > I.f32(0.0), inf, z)


@I.kernel
def real_remainder(x: I.In[I.f32, (13,)], y: I.In[I.f32, (13,)], z: I.Out[I.f32, (13,)]):
    z[:] = I.rem(x[:], y[:])


@I.kernel
def projected_update(a: I.InOut[I.f32, (97, 64)], v: I.In[I.f32, (97,)]):
    old = a[:, :]
    first = old[0, 0]
    p = I.einsum("i,ij->j", v, old)
    a[:, :] = old - v[:, None] * p[None, :] + first


@I.kernel
def trailing_singletons(x: I.In[I.f32, (2, 3, 7, 13)], out: I.Out[I.f32, (2, 3, 1, 1)]):
    out[:, :, 0, 0] = I.sum(x, axis=(2, 3))


@I.kernel
def packed_publication(x: I.In[I.f32, (3, 9)], y: I.In[I.f32, (3, 9)],
                       z: I.Out[I.f32, (3, 2, 9)]):
    scale = I.f32(float(4 * 2))
    z[:, 1, :] = x[:, :] * y[:, :]
    z[:, 0, :] = (x[:, :] + y[:, :]) / scale
    return


@I.kernel
def repeated_fill(x: I.In[I.f32, (7,)], y: I.Out[I.f32, (97,)]):
    state = I.buffer((97,), I.f32, init=1.5)
    for i in I.ordered(7):
        state[i] = state[i] + x[i]
    y[:] = state[:]


@I.kernel
def global_energy(a: I.In[I.f32, (1048576,)], b: I.In[I.f32, (1048576,)],
                  out: I.Out[I.f32, (1,)]):
    difference = a[:] - b[:]
    out[0] = I.sqrt(I.mean(difference * difference, axis=0))


@I.kernel
def vector_sum(x: I.In[I.f32, ("N",)], y: I.Out[I.f32, (1,)]):
    y[0] = I.sum(x, axis=0)


@I.kernel
def grouped(x: I.In[I.f32, (8192,)], v: I.Out[I.f32, (16,)], i: I.Out[I.i64, (16,)]):
    for p in I.parallel(16):
        pos = p * 512
        vv, ii = I.arg_reduce.min(x[pos:pos + 512], axis=0)
        v[p] = vv
        i[p] = I.cast(ii + pos, I.i64)


@I.kernel
def grouped_positions(x: I.In[I.f32, (193, 8201)], v: I.Out[I.f32, (193,)],
                      i: I.Out[I.i64, (193,)]):
    for p in I.parallel(193):
        vv, ii = I.arg_reduce.max(x[p, :], axis=0)
        v[p] = vv
        i[p] = I.cast(ii, I.i64)


@I.kernel
def column_winners(x: I.In[I.f32, (513, 128)], v: I.Out[I.f32, (128,)],
                   i: I.Out[I.i64, (128,)]):
    values, positions = I.arg_reduce.min(x[:, :], axis=0)
    v[:] = values
    i[:] = I.cast(positions, I.i64)


@I.kernel
def collapsed_winners(x: I.In[I.f16, (32768,)], v: I.Out[I.f16, (128,)],
                      i: I.Out[I.i64, (128,)]):
    rows = I.reshape(x[:], (128, 256))
    values, positions = I.arg_reduce.max(rows, axis=1)
    v[:] = values
    i[:] = I.cast(positions, I.i64)


@I.kernel
def first_peak(x: I.In[I.f32, (1048576,)], v: I.Out[I.f32, (1,)],
               i: I.Out[I.i64, (1,)]):
    value, pos = I.arg_reduce.max(x[:], axis=0)
    v[0] = value
    i[0] = I.cast(pos, I.i64)


@I.kernel
def first_trough(x: I.In[I.f16, (131072,)], i: I.Out[I.i64, (1,)]):
    _, pos = I.arg_reduce.min(x[:], axis=0)
    i[0] = I.cast(pos, I.i64)


@I.kernel
def distinct_suffix(x: I.In[I.f32, (66, 37)], y: I.In[I.f32, (66, 3, 5)],
                    a: I.Out[I.f32, (66, 37)], b: I.Out[I.f32, (66, 3, 5)]):
    a[:, :] = x[:, :] * x[:, :]
    b[:, :, :] = -y[:, :, :]


@I.kernel
def staged_slice(x: I.In[I.f32, (65, 65)], out: I.Out[I.f32, (2, 65)]):
    private = I.buffer((65, 65), I.f32, init=0.0)
    private[:, :] = x[:, :]
    for i in I.ordered(2):
        old = private[i, :64]
        private[i, 1:65] = old * I.f32(2.)
        private[i, 0] = old[63]
        out[i, :] = private[i, :]


@I.kernel
def private_panel(x: I.In[I.f32, (9,)], y: I.Out[I.f32, (9,)], size: I.Constexpr[I.index]):
    state = I.buffer((size, 32), I.f32, init=0.0)
    for i in I.ordered(9):
        state[size - 1 - i, i] = x[i]
    for j in I.ordered(9):
        y[j] = state[size - 9 + j, 8 - j]


@I.kernel
def shrinking_square(x: I.In[I.f32, (32, 32)], result: I.Out[I.f32, ()]):
    state = I.buffer((32, 32), I.f32, init=0.0)
    state[:, :] = x[:, :]
    total = I.f32(0.0)
    for k in I.ordered(9):
        before = state[k:, k:]
        state[k:, k:] = before * I.f32(0.5)
        total = total + I.sum(before[:, 0], axis=0, acc=I.f32)
    result[()] = total


@I.kernel
def private_project_rounds(x: I.In[I.f32, (33, 13)],
                           out: I.Out[I.f32, (33, 13)]):
    a = I.buffer((33, 13), I.f32, init=0.0)
    v = I.buffer((33,), I.f32, init=0.0)
    a[:, :] = x[:, :]
    for k in I.ordered(4):
        v[:] = a[:, k]
        v[k] = v[k] + I.f32(0.75)
        dots = I.sum(v[:, None] * a[:, :], axis=0)
        a[:, :] = a[:, :] - I.f32(0.01) * v[:, None] * dots[None, :]
    out[:, :] = a[:, :]


@I.kernel
def private_before_update(x: I.In[I.f32, (33, 13)],
                          out: I.Out[I.f32, (33, 13)]):
    a = I.buffer((33, 13), I.f32, init=0.0)
    a[:, :] = x[:, :]
    for k in I.ordered(4):
        old = a[:, :]
        a[k, 3] = I.f32(-47.0)
        a[:, :] = a[:, :] + I.f32(0.1) * old
    out[:, :] = a[:, :]


@I.kernel
def varying_projections(x: I.In[I.f32, (23, 17)], out: I.Out[I.f32, (23, 17)],
                        total: I.Out[I.f32, (18,)]):
    a = I.buffer((23, 17), I.f32, init=0.0)
    a[:, :] = x[:, :]
    for k in I.ordered(18):
        window = a[k:, k:]
        dots = I.sum(window * window, axis=0)
        a[k:, k:] = window - I.f32(0.005) * dots[None, :]
        total[k] = I.sum(dots + I.f32(1.0), axis=0)
    out[:, :] = a[:, :]


@I.kernel
def row_selection(x: I.In[I.f32, (33, 67)], out: I.Out[I.f32, (33, 67)]):
    a = I.buffer((33, 67), I.f32, init=0.0)
    a[:, :] = x[:, :]
    for k in I.ordered(33):
        pos = k
        best = a[k, k]
        for i in I.ordered(k + 1, 33):
            value = a[i, k]
            take = value > best
            best = I.select(take, value, best)
            pos = I.select(take, i, pos)
        for j in I.ordered(67):
            saved = a[k, j]
            a[k, j] = a[pos, j]
            a[pos, j] = saved
    for k in I.ordered(33):
        at = k + I.cast(I.argmax(a[k:, 66], axis=0), I.index)
        for j in I.parallel(67):
            saved = a[k, j]
            a[k, j] = a[at, j]
            a[at, j] = saved
    out[:, :] = a[:, :]


@I.kernel
def shared_slope(x: I.In[I.f16, (5, 7, 96, 128)], s: I.In[I.f32, (7,)],
                 out: I.Out[I.f16, (5, 7, 96, 128)]):
    out[:] = I.cast(I.cast(x[:], I.f32) * s[None, :, None, None], I.f16)


@I.kernel
def swapped_minor(x: I.In[I.f16, (5, 7, 128, 96)], out: I.Out[I.f16, (5, 7, 96, 128)]):
    out[:] = I.transpose(x[:], (0, 1, 3, 2))


@I.kernel
def patch_energy(x: I.In[I.f32, (12, 5, 16, 32)], y: I.In[I.f32, (12, 5, 16, 32)],
                 out: I.Out[I.f32, (12,)]):
    x6 = I.reshape(x, (12, 5, 8, 2, 16, 2))
    y6 = I.reshape(y, (12, 5, 8, 2, 16, 2))
    delta = I.mean(x6, axis=(5, 3)) - I.mean(y6, axis=(5, 3))
    out[:] = I.sum(delta * delta, axis=(3, 2, 1))


@I.kernel
def row_contrast(x: I.In[I.f32, (3072, 128)], tags: I.In[I.i64, (3072,)],
                 out: I.Out[I.f32, (3072,)], active: I.Out[I.f32, (3072,)]):
    for i in I.parallel(3072):
        peak = I.max(x[i, :])
        shifted = x[i, :] - peak
        energy = I.sum(shifted * shifted, axis=0)
        index = I.minimum(I.maximum(tags[i], I.i64(0)), I.i64(127))
        out[i] = energy + x[i, index]
        active[i] = I.select(tags[i] >= 0, I.f32(1.0), I.f32(0.0))


@I.kernel
def grouped_residual(x: I.In[I.f32, (3, 8, 128, 128)], weight: I.In[I.f32, (8,)],
                     out: I.Out[I.f32, (3, 8, 128, 128)]):
    grouped = I.reshape(x, (3, 2, 4, 128, 128))
    mean = I.mean(grouped, axis=(2, 3, 4), keepdims=True)
    d = grouped - mean
    var = I.mean(d * d, axis=(2, 3, 4), keepdims=True)
    norm = I.reshape(d * I.rsqrt(var + I.f32(0.01)), (3, 8, 128, 128))
    out[:] = norm * weight[None, :, None, None]


@I.kernel
def periodic_projection(x: I.In[I.f32, (32, 32)], out: I.Out[I.f32, (32, 32)]):
    table = I.buffer((32, 32), I.f32, init=0.0)
    table[:] = x[:]
    for r in I.ordered(16):
        for i in I.parallel(16):
            p = (i + r) % 16
            q = 16 + (i + 2 * r) % 16
            a = table[:, p]
            b = table[:, q]
            d = I.sum(a * b, axis=0) * I.f32(0.01)
            table[:, p] = a - d * b
            table[:, q] = b + I.f32(0.125) * a
    out[:] = table[:]


@I.kernel
def column_residuals(a: I.InOut[I.f32, (128, 64)]):
    for k in I.ordered(6):
        v = a[:, k]
        inv = I.rsqrt(I.sum(v * v, axis=0) + I.f32(0.25))
        direction = v * inv
        projections = I.sum(a[:, :] * direction[:, None], axis=0)
        a[:, :] = a[:, :] - direction[:, None] * projections[None, :]


@I.kernel
def winner_indices(x: I.In[I.f32, (1024, 1024)], out: I.Out[I.i64, (1024,)]):
    _, p = I.arg_reduce.max(x[:, :], axis=1)
    out[:] = I.cast(p, I.i64)


@I.kernel
def complete_rows(x: I.In[I.f32, (1048576,)], out: I.Out[I.f32, (1024,)]):
    lines = I.reshape(x[:], (1024, 1024))
    out[:] = I.mean(I.exp(lines), axis=1)


@I.kernel
def padded_rows(x: I.In[I.f32, (1047552,)], out: I.Out[I.f32, (1024,)]):
    lines = I.reshape(x[:], (1024, 1023))
    out[:] = I.mean(I.exp(lines), axis=1)


@I.kernel
def projected_scale(a: I.InOut[I.f32, (128, 256)], b: I.InOut[I.f32, (128, 1)]):
    rows = I.indices(I.domain(0, 128))
    for k in I.ordered(5):
        direction = a[k, :]
        scale = b[k, 0]
        vector = a[:, k]
        a[k, k] = a[k, k] + I.f32(1.0)
        weights = I.select(rows > k, vector * I.f32(0.125), I.f32(0.0))
        a[:, :] = a[:, :] - weights[:, None] * direction[None, :]
        b[:, 0] = b[:, 0] + weights * scale


@I.kernel
def partial_scale(a: I.InOut[I.f32, (127, 256)], b: I.InOut[I.f32, (127, 1)]):
    rows = I.indices(I.domain(0, 127))
    for k in I.ordered(5):
        direction = a[k, :]
        scale = b[k, 0]
        vector = a[:, k]
        a[k, k] = a[k, k] + I.f32(1.0)
        weights = I.select(rows > k, vector * I.f32(0.125), I.f32(0.0))
        a[:, :] = a[:, :] - weights[:, None] * direction[None, :]
        b[:, 0] = b[:, 0] + weights * scale


@I.kernel
def split_depth(a: I.In[I.f16, (256, 4, 16)], b: I.In[I.f16, (4, 16, 128)],
                y: I.Out[I.f16, (256, 128)]):
    x = I.reshape(a[:], (256, 64))
    z = I.reshape(b[:], (64, 128))
    y[:] = I.cast(I.matmul(x, z, acc=I.f32), I.f16)


@I.kernel
def residual_product(a: I.In[I.f16, (256, 1024)], b: I.In[I.f16, (1024, 512)],
                     bias: I.In[I.f16, (256, 512)], out: I.Out[I.f16, (256, 512)]):
    out[:] = I.cast(I.matmul(a, b, acc=I.f32) + I.cast(bias[:], I.f32), I.f16)


@I.kernel
def split_within(a: I.In[I.f16, (256, 2, 64)], b: I.In[I.f16, (2, 64, 128)],
                y: I.Out[I.f16, (256, 128)]):
    x = I.reshape(a[:], (256, 128))
    z = I.reshape(b[:], (128, 128))
    y[:] = I.cast(I.matmul(x, z, acc=I.f32), I.f16)


@I.kernel
def split_crossing(a: I.In[I.f16, (256, 2, 48)], b: I.In[I.f16, (2, 48, 128)],
                y: I.Out[I.f16, (256, 128)]):
    x = I.reshape(a[:], (256, 96))
    z = I.reshape(b[:], (96, 128))
    y[:] = I.cast(I.matmul(x, z, acc=I.f32), I.f16)


@I.kernel
def long_window(x: I.In[I.f32, (1, 3, 704, 768)],
                w: I.In[I.f32, (6, 3, 3, 3)],
                y: I.Out[I.f32, (1, 6, 702, 766)]):
    panels = I.unfold(x, (3, 3))
    y[:] = I.einsum("bcuvij,fcij->bfuv", panels, w, acc=I.f32)


@I.kernel
def row_spread(x: I.In[I.f32, (64, 1024)], y: I.Out[I.f32, (64, 1024)]):
    for i in I.parallel(64):
        v = x[i, :]
        delta = v - I.mean(v, axis=0)
        dev = I.mean(I.abs(delta), axis=0)
        y[i, :] = delta + dev


@I.kernel
def updated_spread(x: I.InOut[I.f32, (64, 1024)], y: I.Out[I.f32, (64,)]):
    for i in I.parallel(64):
        v = x[i, :]
        average = I.mean(v, axis=0)
        x[i, :] = I.abs(v - average)
        y[i] = I.mean(x[i, :], axis=0)


@I.kernel
def tall_gram_residual(x: I.In[I.f32, (1024, 256)], residual: I.In[I.f32, (1024, 1024)],
                       result: I.Out[I.f32, (1,)]):
    matrix = I.matmul(x, x, transpose_rhs=True, acc=I.f32)
    result[0] = I.sum(I.abs(matrix - residual[:]), axis=(0, 1), acc=I.f32)


@I.kernel
def narrowing_patch(x: I.In[I.f32, (25, 25)], y: I.Out[I.f32, (25, 25)]):
    state = I.buffer((25, 25), I.f32, init=0.0)
    state[:, :] = x[:, :]
    for k in I.ordered(26):
        tail = state[k:, k:]
        scale = I.sum(tail, axis=0, acc=I.f32)
        state[k:, k:] = tail - scale[None, :] * I.f32(0.03125)
    y[:, :] = state[:, :]


@I.kernel
def dependent_patch(x: I.In[I.f32, (26, 25)], y: I.Out[I.f32, (26, 25)]):
    state = I.buffer((26, 25), I.f32, init=0.0)
    state[:, :] = x[:, :]
    for k in I.ordered(26):
        for i in I.ordered(25 - k):
            for j in I.ordered(25 - k):
                state[i + 1, j] = state[i, j] + I.f32(2.0)
    y[:, :] = state[:, :]


@I.kernel
def augmented_update(x: I.In[I.f32, (161, 257)], y: I.Out[I.f32, (161, 257)]):
    work = I.buffer((161, 257), I.f32, init=0.0)
    work[:, :] = x[:, :]
    for p in I.ordered(161):
        for i in I.ordered(p + 1, 161):
            w = work[i, p] * I.f32(0.25)
            work[i, p] = w
            for j in I.ordered(p + 1, 257):
                work[i, j] = work[i, j] + w * work[p, j]
    y[:, :] = work[:, :]


@I.kernel
def lower_suffix(x: I.In[I.f32, (65, 65)], value: I.Out[I.f32, (65,)],
                 index: I.Out[I.i64, (65,)]):
    for k in I.ordered(65):
        best = x[k, k]
        pos = k
        for i in I.ordered(k + 1, 65):
            v = x[i, k]
            better = v < best
            best = I.select(better, v, best)
            pos = I.select(better, i, pos)
        value[k] = best
        index[k] = I.cast(pos, I.i64)


@I.kernel
def last_suffix(x: I.In[I.f32, (65, 65)], value: I.Out[I.f32, (65,)],
                index: I.Out[I.i64, (65,)]):
    for k in I.ordered(65):
        best = x[k, k]
        pos = k
        for i in I.ordered(k + 1, 65):
            v = x[i, k]
            better = v <= best
            best = I.select(better, v, best)
            pos = I.select(better, i, pos)
        value[k] = best
        index[k] = I.cast(pos, I.i64)


@I.kernel
def shrinking_extreme(x: I.In[I.f32, (129,)], y: I.Out[I.i64, (129,)]):
    cells = I.buffer((129,), I.f32, init=0.0)
    cells[:] = x[:]
    for k in I.ordered(129):
        saved = cells[k:129]
        cells[128] = -I.f32(2.0) - I.cast(k, I.f32)
        y[k] = I.cast(I.argmax(saved, axis=0), I.i64)


@I.kernel
def suffix_snapshot(x: I.InOut[I.f32, (129,)], y: I.Out[I.f32, (130,)]):
    for i in I.ordered(130):
        first = x[i:129]
        x[128] = I.cast(i, I.f32)
        y[i] = I.sum(first, axis=0)


@I.kernel
def cropped_summary(x: I.InOut[I.f32, (80, 5)], w: I.In[I.f32, (64,)],
                    out: I.Out[I.f32, (3, 5)]):
    for i in I.ordered(3):
        values = x[:64, :]
        summary = I.sum(values * w[:, None], axis=0)
        x[i, :] = summary
        out[i, :] = summary


@I.kernel
def centered_rows(x: I.In[I.f32, (23, 1024)], out: I.Out[I.f32, (23, 1024)]):
    delta = x[:, :] - I.mean(x, axis=1, keepdims=True)
    energy = I.mean(delta * delta, axis=1, keepdims=True)
    out[:, :] = delta * I.rsqrt(energy + I.f32(1.e-4))


@I.kernel
def scaled_regions(x: I.In[I.f32, (7, 4, 37)], out: I.Out[I.f32, (7, 4, 37)]):
    energy = I.sum(x[:, :, :] * x[:, :, :], axis=(1, 2), keepdims=True)
    out[:, :, :] = x[:, :, :] / (I.f32(1.) + energy)


@I.kernel
def nested_energies(x: I.In[I.f32, (5, 64, 48)], out: I.Out[I.f32, (5, 64)]):
    norms = I.sqrt(I.sum(x[:, :, :] * x[:, :, :], axis=2))
    out[:, :] = norms - I.mean(norms, axis=1, keepdims=True)


@I.kernel
def independent_columns(x: I.In[I.f32, (8, 128)], out: I.Out[I.f32, (8, 128)]):
    # Losing the output column here would share sums of distinct data.
    out[:, :] = I.sum(x[:, :], axis=0, keepdims=True) - x[:, :]


@I.kernel
def binary64_sign(x: I.In[I.f64, (16,)], y: I.In[I.f64, (16,)], z: I.Out[I.f64, (16,)]):
    z[:] = I.copysign(x[:], y[:])


@I.kernel
def binary64_update(a: I.In[I.f32, (32, 32)], z: I.Out[I.f64, (32, 32)]):
    state = I.buffer((32, 32), I.f64, init=0.0)
    state[:, :] = I.cast(a[:, :], I.f64)
    for i in I.ordered(3):
        col = state[:, i]
        sign = I.copysign(I.f64(0.125), col[i])
        sums = I.sum(col[:, None] * state[:, :], axis=0, acc=I.f64)
        state[:, :] = state[:, :] + sign * col[:, None] * sums[None, :]
    z[:, :] = state[:, :]


@I.kernel
def moving_rectangle(a: I.InOut[I.f32, (95, 67)]):
    for k in I.ordered(17):
        x = a[k + 1:, k] * I.f32(0.5)
        old = a[k + 1:, k + 1:]
        y = a[k, k + 1:]
        a[k + 1:, k] = x
        a[k + 1:, k + 1:] = old - x[:, None] * y[None, :]


@I.kernel
def overlapping_rectangle(a: I.InOut[I.f32, (19, 29)]):
    for k in I.ordered(5):
        old = a[k + 1:, k + 1:]
        a[k + 1:, k + 1] = a[k + 1:, k]
        a[k + 1:, k + 1:] = old + I.f32(1)


@I.kernel
def shifted_rectangle(a: I.InOut[I.f32, (19, 29)]):
    for k in I.ordered(5):
        old = a[k + 1:, k:28]
        a[k + 1:, k + 1:] = old + I.f32(1)


@I.kernel
def growing_history(x: I.In[I.f32, (127,)], out: I.Out[I.f32, (127,)]):
    history = I.buffer((127,), I.f32)
    history[0] = x[0]
    for k in I.ordered(1, 127):
        history[k] = x[k] + I.sum(history[:k], axis=0, acc=I.f32) * I.f32(0.015625)
    out[:] = history[:]


@I.kernel
def guarded_row_updates(data: I.InOut[I.f32, (97, 71)]):
    rows = I.indices(I.domain(0, 97))
    cols = I.indices(I.domain(0, 71))
    for k in I.ordered(5):
        target = I.select(k == 0, I.index(-1), I.select(k == 1, I.index(97), k * (k - 1)))
        x = data[k, :]
        y = data[k + 1, :]
        old = data[:, :]
        data[:, :] = I.select((rows == k)[:, None], y[None, :] + I.f32(2.0),
                              I.select((rows == target)[:, None], x[None, :], old))
        active = I.logical_and((rows > k)[:, None], (cols >= k)[None, :])
        val = data[:, :]
        data[:, :] = I.select(active, val * I.f32(0.5), val)


@I.kernel
def row_feedback(a: I.In[I.f32, (64, 64)], z: I.Out[I.f32, (64, 64)]):
    state = I.buffer((64, 64), I.f32, init=0.0)
    state[:, :] = a[:, :]
    cols = I.indices(I.domain(0, 64))
    for k in I.ordered(7):
        pivot = state[k, :]
        for i in I.parallel(64):
            old = state[i, :]
            c = state[i, k]
            new = I.select(cols > k, old - c * pivot, old)
            state[i, :] = I.select(i > k, new, old)
    z[:, :] = state[:, :]


@I.kernel
def paired_columns(a: I.In[I.f64, (64, 64)], b: I.In[I.f64, (64, 64)],
                   y: I.Out[I.f64, (64, 64)]):
    x = I.buffer((64, 64), I.f64)
    z = I.buffer((64, 64), I.f64)
    x[:, :] = a[:, :]
    z[:, :] = b[:, :]
    for step in I.ordered(3):
        for k in I.parallel(32):
            i = k
            j = 32 + (k + step) % 32
            u = x[:, i]
            v = x[:, j]
            r = z[:, i]
            s = z[:, j]
            gain = I.sum(u * v, axis=0, acc=I.f64) * I.f64(0.03125)
            x[:, i] = u + gain * v
            x[:, j] = v - gain * u
            z[:, i] = r - gain * s
            z[:, j] = s + gain * r
    y[:, :] = x[:, :] + z[:, :]


@I.kernel
def narrow_product(a: I.In[I.f64, (64, 64)], b: I.In[I.f64, (64, 64)],
                   z: I.Out[I.f32, (64, 64)]):
    x = I.buffer((64, 64), I.f64)
    y = I.buffer((64, 64), I.f64)
    x[:, :] = a[:, :]
    y[:, :] = b[:, :]
    for i in I.ordered(2):
        x[:, i] = x[:, i] + I.f64(0.25)
    z[:, :] = I.cast(I.matmul(x[:, :], y[:, :], acc=I.f64), I.f32)


@I.kernel
def selected_series(x: I.In[I.f32, (8192,)], y: I.In[I.f32, (8192,)],
                    z: I.Out[I.f32, (8192,)]):
    shared = x[:] + I.f32(2.0)
    total = shared
    for j in I.static_range(24):
        total = total + I.pow(shared + I.f32(j), y[:])
    z[:] = I.select(x[:] < I.f32(0.0), total, shared)


@I.kernel
def selected_inverse(x: I.In[I.f32, (8192,)], z: I.Out[I.f32, (8192,)]):
    v = x[:]
    for j in I.static_range(24):
        v = I.sin(v)
    z[:] = I.select(x[:] >= I.f32(0.0), x[:], v)


@I.kernel
def column_feedback_direct(a: I.InOut[I.f32, (128, 35)], x: I.In[I.f32, (128,)]):
    work = I.buffer((128,), I.f32)
    work[:] = x[:]
    for k in I.ordered(34):
        work[k] = work[k] * I.f32(0.5)
        for j in I.parallel(35):
            old = a[:, j]
            s = I.sum(old * work[:], axis=0, acc=I.f32)
            a[:, j] = I.select(j >= k, old - work[:] * s, old)


@I.kernel
def terminal_crop(work: I.InOut[I.f32, (256, 13)], z: I.Out[I.f32, (128, 13)]):
    for i in I.ordered(8):
        work[i, :] = work[i, :] + I.f32(1.0)
    z[:, :] = work[:128, :]


@I.kernel
def captured_crop(work: I.InOut[I.f32, (16, 13)], z: I.Out[I.f32, (8, 13)]):
    old = work[:8, :]
    work[0, :] = work[0, :] + I.f32(1.0)
    z[:, :] = old


@I.kernel
def growing_matrix_dots(a: I.In[I.f32, (192, 192)], y: I.Out[I.f32, (16,)]):
    state = I.buffer((192, 192), I.f32, init=0.0)
    for k in I.ordered(16):
        state[k, k] = a[k, k]
        for i in I.parallel(k + 1, 192):
            state[i, k] = a[i, k] + I.sum(state[i, :] * state[k, :], axis=0, acc=I.f32)
        y[k] = I.sum(state[:, k] * state[:, k], axis=0, acc=I.f32)


@I.kernel
def shrinking_projection(a: I.InOut[I.f32, (160, 65)], x: I.In[I.f32, (160,)]):
    for k in I.ordered(65):
        panel = a[k:, k:]
        weights = x[k:, None]
        product = I.sum(weights * panel, axis=0, acc=I.f32)
        a[k:, k:] = panel - weights * product[None, :]


@I.kernel
def displaced_projection(a: I.InOut[I.f32, (160, 65)]):
    for k in I.ordered(8):
        panel = a[k:, k:64]
        product = I.sum(panel, axis=0, acc=I.f32)
        a[k:, k + 1:] = panel - product[None, :]


@I.kernel
def guarded_row_coefficients(a: I.In[I.f32, (64, 129)], y: I.Out[I.f32, (64, 129)]):
    work = I.buffer((64, 129), I.f32, init=0.0)
    work[:, :] = a[:, :]
    for k in I.ordered(7):
        _, pos = I.arg_reduce.max(work[:, k], axis=0)
        row = work[k, :]
        work[k, :] = work[pos, :]
        work[pos, :] = row
        basis = work[k, :]
        for i in I.parallel(64):
            if i > k:
                prior = work[i, k]
                work[i, :] = work[i, :] - prior * basis
                work[i, k] = prior + basis[k]
    y[:, :] = work[:, :]


@I.kernel
def dependent_row_coefficients(a: I.In[I.f32, (64, 129)], y: I.Out[I.f32, (64, 129)]):
    work = I.buffer((64, 129), I.f32, init=0.0)
    work[:, :] = a[:, :]
    for k in I.ordered(7):
        basis = work[k, :]
        for i in I.ordered(64):
            if i > k:
                prior = work[i - 1, k]
                work[i, :] = work[i, :] - prior * basis
                work[i, k] = prior + basis[k]
    y[:, :] = work[:, :]


@I.kernel
def masked_tail_product(a: I.InOut[I.f32, (128, 256)]):
    rows = I.indices(I.domain(0, 128))
    cols = I.indices(I.domain(0, 256))
    for k in I.ordered(9):
        active = I.logical_and((rows > k)[:, None], (cols > k)[None, :])
        col, row = a[:, k], a[k, :]
        a[:, :] = I.select(active, a[:, :] + col[:, None] * row[None, :], a[:, :])


@I.kernel
def rotating_lanes(x: I.In[I.f32, (32, 32)], out: I.Out[I.f32, (32, 32)],
                   use_floor: I.Constexpr[I.bool] = True):
    state = I.buffer((32, 32), I.f32, init=0.0)
    state[:] = x[:]
    for r in I.ordered(31):
        for i in I.parallel(16):
            if use_floor:
                p = I.floor_mod(r - i, 31)
            else:
                p = (r - i) % 31
            q = I.select(i == 0, 31, (r + i) % 31)
            a = state[:, p]
            b = state[:, q]
            d = I.sum(a * b, axis=0) * I.f32(0.01)
            state[:, p] = a - d * b
            state[:, q] = b + I.f32(0.125) * a
    out[:] = state[:]


@I.kernel
def masked_column_updates(a: I.InOut[I.f32, (128, 71)], fixed: I.Constexpr[I.bool] = False):
    rows = I.indices(I.domain(0, 128))[:, None]
    cols = I.indices(I.domain(0, 71))[None, :]
    for k in I.ordered(28, 66):
        v = a[:, k]
        old = a[:, :]
        dots = I.sum(v[:, None] * old, axis=0, acc=I.f32)
        active = I.logical_and(rows >= k, cols > k)
        next_value = I.select(active, old - v[:, None] * dots[None, :], old)
        if fixed:
            mark = I.logical_and(rows == k, cols == 0)
        else:
            mark = I.logical_and(rows == k, cols == k)
        a[:, :] = I.select(mark, I.f32(-0.5), next_value)


@I.kernel
def named_input_gather(a: I.In[I.f32, (19, 37)], idx: I.In[I.i64, (11, 37)],
                       out: I.Out[I.f32, (11, 37)]):
    snapshot = a[:, :]
    rows = I.cast(idx[:, :], I.index)
    cols = I.indices(I.domain(0, 37))[None, :]
    out[:] = snapshot[rows, cols]


@I.kernel
def singleton_history(x: I.In[I.f32, (64, 1)], z: I.Out[I.f32, (64, 1)]):
    work = I.buffer((64, 1), I.f32, init=0.0)
    work[:, :] = x[:, :]
    for i in I.ordered(5):
        column = work[:, 0]
        bias = I.sum(column * column, axis=0) * I.f32(0.03125)
        work[:, 0] = column - column * bias
    z[:, :] = work[:, :]


@I.kernel
def wide_total(x: I.In[I.f32, (134021,)], y: I.Out[I.f32, ()]):
    y[()] = I.cast(I.sum(x[:], axis=0, acc=I.f64), I.f32)


@I.kernel
def wide_deviation(x: I.In[I.f32, (134021,)], y: I.Out[I.f32, ()]):
    v = I.cast(x[:], I.f64)
    center = I.sum(v, axis=0, acc=I.f64) / I.f64(134021.0)
    diff = v - center
    y[()] = I.cast(I.sum(diff * diff, axis=0, acc=I.f64) / I.f64(134021.0), I.f32)


@I.kernel
def wide_guarded_sum(x: I.In[I.f32, (134021,)], y: I.Out[I.f32, ()]):
    v = x[:]
    has_nan = I.any(I.isnan(v), axis=0)
    amount = I.sum(I.abs(v), axis=0, acc=I.f64)
    y[()] = I.select(has_nan, I.f32(-1.0), I.cast(amount, I.f32))


@I.kernel
def streamed_private_rectangles(a: I.In[I.f32, (129, 65)], y: I.Out[I.f32, (129, 65)]):
    state = I.buffer((129, 65), I.f32, init=0.0)
    state[:] = a[:]
    for k in I.ordered(9):
        state[k + 1:, k:] = state[k + 1:, k:] * I.f32(0.5)
        state[:, k:] = state[:, k:] + I.f32(0.125)
    y[:] = state[:]


@I.kernel
def displaced_private_rectangles(a: I.In[I.f32, (129, 65)], y: I.Out[I.f32, (129, 65)]):
    state = I.buffer((129, 65), I.f32, init=0.0)
    state[:] = a[:]
    for k in I.ordered(9):
        state[k:, k + 1:] = state[k:, k:64] * I.f32(0.5)
    y[:] = state[:]


@I.kernel
def descending_prefix_feedback(x: I.In[I.f32, (67,)], y: I.Out[I.f32, (67,)]):
    s = I.buffer((67,), I.f32, init=0.0)
    s[:] = x[:]
    for k in I.ordered(66, -1, -1):
        pivot = s[k]
        s[:k] = s[:k] - I.f32(0.015625) * pivot
    y[:] = s[:]


@I.kernel
def private_suffix_exchange(x: I.In[I.f32, (65, 73)], y: I.Out[I.f32, (65, 73)]):
    rows = I.buffer((65, 73), I.f32, init=0.0)
    rows[:] = x[:]
    for i in I.ordered(65):
        selected = i + I.argmax(rows[i:, 0], axis=0)
        first = rows[i, :]
        winner = rows[selected, :]
        rows[i, :] = winner
        rows[selected, :] = first
    y[:] = rows[:]


@I.kernel
def empty_column_suffix(x: I.In[I.f32, (129, 65)], y: I.Out[I.f32, (129, 65)]):
    s = I.buffer((129, 65), I.f32, init=0.0)
    s[:] = x[:]
    for k in I.ordered(65):
        s[k+1:, k+1:] = s[k+1:, k+1:] + I.f32(0.5)
    y[:] = s[:]


@I.kernel
def selected_overrides(x: I.In[I.f32, (8201,)], y: I.In[I.f32, (8201,)],
                       z: I.Out[I.f32, (8201,)]):
    v = I.abs(x[:]) + I.f32(2.0)
    total = v
    for j in I.static_range(7):
        total = total + I.pow(v + I.f32(j), y[:])
    value = I.select(x[:] < I.f32(0.0), -v, total)
    value = I.select(x[:] < I.f32(2.0), value, y[:])
    z[:] = I.select(y[:] < I.f32(0.0), v, value)


@I.kernel
def selected_ratio_loop(x: I.In[I.f32, (8192,)], y: I.Out[I.f32, (8192,)]):
    v = I.cast(x[:], I.f64)
    q = v
    for i in I.ordered(32):
        q = q / (I.abs(v) + I.cast(i, I.f64) * I.f64(0.01) + I.f64(1.0))
    y[:] = I.cast(I.select(v > I.f64(0.0), q, v), I.f32)


@I.kernel
def ordered_decay(x: I.In[I.f64, (4103,)], z: I.Out[I.f64, (4103,)]):
    ratio = x[:]
    total = I.zeros((4103,), dtype=I.f64)
    term = total + I.f64(1.0)
    for i in I.ordered(48):
        total = total + term
        term = term * ratio / (I.cast(i, I.f64) + I.f64(1.0))
    z[:] = total


@I.kernel
def ordered_residual(x: I.In[I.f64, (4103,)], z: I.Out[I.f64, (4103,)]):
    term = I.cast(x[:], I.f64)
    residual = I.zeros((4103,), dtype=I.f64) + I.f64(2.0)
    for i in I.ordered(40):
        residual = residual - term
        step = I.cast(i, I.f64) + I.f64(2.0)
        term = term * term / (step * step)
    z[:] = residual


@I.kernel
def visible_decay_state(x: I.In[I.f64, (4103,)], z: I.Out[I.f64, (4103,)]):
    ratio = x[:]
    total = I.zeros((4103,), dtype=I.f64)
    term = total + I.f64(1.0)
    for i in I.ordered(48):
        total = total + term
        term = term * ratio / (I.cast(i, I.f64) + I.f64(1.0))
    z[:] = total * term


@I.kernel
def late_growth(x: I.In[I.f64, (4103,)], z: I.Out[I.f64, (4103,)]):
    ratio = x[:]
    total = I.zeros((4103,), dtype=I.f64)
    term = total + I.f64(1.0)
    for i in I.ordered(48):
        total = total + term
        step = I.f64(48.0) - I.cast(i, I.f64)
        term = term * ratio / (step * step)
    z[:] = total


@I.kernel
def mixed_radix_rows(x: I.In[I.f32, (2, 5, 7, 19)], y: I.InOut[I.f32, (2, 5, 7, 19)]):
    for p in I.parallel(2 * 5 * 7):
        i = p // (5 * 7)
        j = (p // 7) % 5
        k = p % 7
        v = x[i, j, k, :]
        state = I.zeros((19,), dtype=I.f32)
        for r in I.ordered(3):
            for s in I.ordered(2):
                state = state * I.f32(0.5) + v * I.cast(r + s + 1, I.f32)
        t = state + I.cast(p, I.f32)
        y[i, j, k, :] = I.select(t > I.f32(0.0), t, -t)


@I.kernel
def mixed_radix_outputs(x: I.In[I.f32, (7, 5, 19)], a: I.InOut[I.f32, (7, 5)], b: I.InOut[I.f32, (7, 5)]):
    for p in I.parallel(35):
        i = p // 5
        j = p % 5
        v = x[i, j]
        a[i, j] = I.sum(v, axis=0, acc=I.f32)
        b[i, j] = I.max(v, axis=0)


@I.kernel
def mixed_radix_horizontal(x: I.In[I.f32, (7, 5, 19)], y: I.Out[I.f32, (7, 5, 19)]):
    for p in I.parallel(35):
        i = p // 5
        j = p % 5
        state = x[i, j]
        for r in I.ordered(2):
            state = state - I.sum(state, axis=0, acc=I.f32) / I.f32(19.0)
        y[i, j, :] = state


@I.kernel
def colliding_radix(x: I.In[I.f32, (7, 5, 19)], y: I.InOut[I.f32, (7, 5, 19)]):
    for p in I.parallel(35):
        y[p // 5, p % 4, :] = x[p // 5, p % 5, :]


@I.kernel
def projected_view_gather(x: I.In[I.f32, (3, 7, 5)], y: I.Out[I.f32, (7, 5)]):
    i = I.indices(I.domain(0, 7))
    j = I.indices(I.domain(0, 5))
    plane = x[-1, :, :]
    a = I.gather(plane, (i[:, None] - 1, j[None, :]), i[:, None] > 0, I.f32(-3))
    b = I.gather(x[:, 2, :], (i[:, None] % 3, j[None, :]), j[None, :] != 1, I.f32(5))
    y[:] = a - b


@I.kernel
def wide_projected_update(x: I.In[I.f64, (51, 37)], c: I.In[I.f64, (51,)], y: I.Out[I.f64, (51, 37)]):
    a = I.buffer((51, 37), I.f64, init=0.)
    a[:] = x[:]
    for j in I.ordered(12):
        tail = a[j:, j+1:]
        scale = c[j:, None]
        coeff = I.sum(tail * scale, axis=0, acc=I.f64)
        a[j:, j+1:] = tail - scale * coeff[None, :]
    y[:] = a[:]


@I.kernel
def factored_scale(x: I.In[I.f32, (3, 24, 8192)], w: I.In[I.f32, (24,)],
                   out: I.Out[I.f32, (3, 24, 8192)]):
    g = I.reshape(x, (3, 3, 8, 8192))
    d = g - I.mean(g, axis=(2, 3), keepdims=True)
    residual = d + I.mean(I.abs(d), axis=(2, 3), keepdims=True)
    weight = I.reshape(w, (1, 3, 8, 1))
    out[:] = I.reshape(residual * weight, (3, 24, 8192))


@I.kernel
def permuted_scale(x: I.In[I.f32, (3, 24, 8192)], w: I.In[I.f32, (24,)],
                   out: I.Out[I.f32, (3, 24, 8192)]):
    g = I.reshape(x, (3, 3, 8, 8192))
    d = g - I.mean(g, axis=(2, 3), keepdims=True)
    residual = d + I.mean(I.abs(d), axis=(2, 3), keepdims=True)
    weight = I.transpose(I.reshape(w, (8, 3)), (1, 0))
    out[:] = I.reshape(residual * weight[None, :, :, None], (3, 24, 8192))


@I.kernel
def repeated_remainders(x: I.In[I.f32, (7, 5, 3, 2)], y: I.Out[I.f32, (2, 3, 5, 7)]):
    for p in I.parallel(2 * 3 * 5 * 7):
        i = p // 105
        left = p % 105
        j = left // 35
        right = left % 35
        k = right // 7
        m = right % 7
        y[i, j, k, m] = x[m, k, j, i]


@I.kernel
def incomplete_remainder(x: I.In[I.f32, (7, 5, 3, 2)], y: I.InOut[I.f32, (2, 3, 5, 7)]):
    for p in I.parallel(210):
        i = p // 105
        left = p % 105
        j = left // 35
        right = left % 34
        k = right // 7
        m = right % 7
        y[i, j, k, m] = x[m, k, j, i]


@I.kernel
def fixed_normalization(x: I.In[I.f32, (103,)], y: I.Out[I.f32, (103,)]):
    scale = I.f32(scalar_math.sqrt(3.) ** -1)
    bias = I.f32(scalar_math.log(2.0 * scalar_math.pi))
    y[:] = x[:] * scale + bias
