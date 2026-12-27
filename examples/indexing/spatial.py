"""Sampling regions, greedy box suppression and butterfly indices."""
import intentdsl as I


@I.kernel
def roi_align_center_sample(
    feature: I.In[I.f32, ("B", "C", "H", "W")],
    regions: I.In[I.f32, ("N", 5)],
    out: I.Out[I.f32, ("N", "C", 7, 7)],
):
    for r in I.parallel(regions.dim(0)):
        for c in I.parallel(feature.dim(1)):
            b = I.cast(I.cast(regions[r, 0], I.i32), I.index)
            x0, y0 = regions[r, 1], regions[r, 2]
            width = I.maximum(regions[r, 3] - x0, 1.) / 7.
            height = I.maximum(regions[r, 4] - y0, 1.) / 7.
            for i in I.parallel(7):
                for j in I.parallel(7):
                    x = x0 + (I.cast(j, I.f32) + .5) * width
                    y = y0 + (I.cast(i, I.f32) + .5) * height
                    left = I.minimum(I.maximum(I.cast(I.cast(x, I.i32), I.index), 0), feature.dim(3) - 1)
                    top = I.minimum(I.maximum(I.cast(I.cast(y, I.i32), I.index), 0), feature.dim(2) - 1)
                    right = I.minimum(left + 1, feature.dim(3) - 1)
                    bottom = I.minimum(top + 1, feature.dim(2) - 1)
                    u, v = x - I.cast(left, I.f32), y - I.cast(top, I.f32)
                    upper = feature[b, c, top, left] * (1. - u) + feature[b, c, top, right] * u
                    lower = feature[b, c, bottom, left] * (1. - u) + feature[b, c, bottom, right] * u
                    out[r, c, i, j] = upper * (1. - v) + lower * v


@I.kernel
def greedy_nms(
    boxes: I.In[I.f32, ("B", "N", 4)],
    keep: I.Out[I.bool, ("B", "N")],
    threshold: I.f32,
):
    for b in I.parallel(boxes.dim(0)):
        hidden = I.buffer((boxes.dim(1),), I.i32, init=0)
        for i in I.ordered(boxes.dim(1)):
            active = hidden[i] == I.i32(0)
            keep[b, i] = active
            if active:
                x0, y0 = boxes[b, i, 0], boxes[b, i, 1]
                x1, y1 = boxes[b, i, 2], boxes[b, i, 3]
                area = (x1 - x0) * (y1 - y0)
                for j in I.ordered(i + 1, boxes.dim(1)):
                    a, d = boxes[b, j, 0], boxes[b, j, 1]
                    c, e = boxes[b, j, 2], boxes[b, j, 3]
                    w = I.maximum(I.minimum(x1, c) - I.maximum(x0, a), 0.)
                    h = I.maximum(I.minimum(y1, e) - I.maximum(y0, d), 0.)
                    overlap = w * h
                    if overlap / (area + (c - a) * (e - d) - overlap) > threshold:
                        hidden[j] = I.i32(1)


@I.kernel
def radix2_fft(
    real: I.In[I.f32, ("B", "Width")],
    imag: I.In[I.f32, ("B", "Width")],
    wr: I.In[I.f32, ("Stages", "Carrier")],
    wi: I.In[I.f32, ("Stages", "Carrier")],
    out_r: I.Out[I.f32, ("B", "Width")],
    out_i: I.Out[I.f32, ("B", "Width")],
):
    n = real.dim(1)
    I.require((n == wr.dim(1) * 2) & (n == (1 << wr.dim(0))))
    for b in I.parallel(real.dim(0)):
        x = I.buffer((n,), I.f32, init=0.)
        y = I.buffer((n,), I.f32, init=0.)
        for i in I.ordered(n):
            rev = I.index(0)
            src = i
            for bit in I.ordered(wr.dim(0)):
                rev = rev * 2 + src % 2
                src = src // 2
            x[rev] = real[b, i]
            y[rev] = imag[b, i]
        for level in I.ordered(wr.dim(0)):
            half = 1 << level
            for pair in I.ordered(n // 2):
                j = pair % half
                lo = (pair // half) * (2 * half) + j
                hi = lo + half
                a, c = x[lo], y[lo]
                u = wr[level, j] * x[hi] - wi[level, j] * y[hi]
                v = wi[level, j] * x[hi] + wr[level, j] * y[hi]
                x[lo] = a + u
                y[lo] = c + v
                x[hi] = a - u
                y[hi] = c - v
        out_r[b, :] = x[:]
        out_i[b, :] = y[:]
