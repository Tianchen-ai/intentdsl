"""Elementwise, activation, optimizer, and rotary position operators."""

import intentdsl as I
from .._types import Element


@I.kernel
def batched_row_affine(x: I.In[I.f32, ("B", "M", "N")],
                       scale: I.In[I.f32, ("B", "M")],
                       bias: I.In[I.f32, ("B", "M")],
                       out: I.Out[I.f32, ("B", "M", "N")]):
    for batch in I.parallel(x.dim(0)):
        for row in I.parallel(x.dim(1)):
            out[batch, row, :] = x[batch, row, :] * scale[batch, row] + bias[batch, row]


@I.kernel(dtype_defaults={"Element": I.f16})
def relu(x: I.In[Element, ("*M", "N")], out: I.Out[Element, ("*M", "N")]):
    out[..., :] = I.maximum(x[..., :], I.cast(0.0, Element))


@I.kernel(dtype_defaults={"Element": I.f16})
def transpose(x: I.In[Element, ("M", "N")], out: I.Out[Element, ("N", "M")]):
    for row in I.parallel(x.dim(0)):
        out[:, row] = x[row, :]


@I.kernel(dtype_defaults={"Element": I.bf16})
def swiglu(
    gate: I.In[Element, ("*M", "N")],
    up: I.In[Element, ("*M", "N")],
    out: I.Out[Element, ("*M", "N")],
):
    for row in I.parallel(gate.shape[:-1]):
        x = I.cast(gate[row, :], I.f32)
        one = I.cast(1.0, I.f32)
        sigmoid = I.fdiv(
            one, one + I.exp(I.cast(0.0, I.f32) - x), approximate=True, flush_to_zero=True
        )
        rounded = I.cast(x * sigmoid, Element)
        out[row, :] = rounded * up[row, :]


@I.kernel(dtype_defaults={"Element": I.f16})
def dropout(
    x: I.In[Element, ("M", "N")],
    out: I.Out[Element, ("M", "N")],
    seed: I.i32,
    probability: I.f32,
    scale: I.f32,
):
    for row in I.parallel(x.dim(0)):
        h = (
            I.cast(row * x.dim(1) + I.indices(I.domain(0, x.dim(1))), I.i32)
            * I.cast(1103515245, I.i32)
            + seed
        )
        a = h ^ (h >> I.cast(16, I.i32))
        b = a ^ (a << I.cast(8, I.i32))
        c = b ^ (b >> I.cast(4, I.i32))
        u = I.cast(c & I.cast(2147483647, I.i32), I.f32) / I.cast(2147483647.0, I.f32)
        out[row, :] = I.select(
            u > probability, x[row, :] * I.cast(scale, Element), I.cast(0.0, Element)
        )


@I.kernel(dtype_defaults={"Element": I.f32})
def adamw(
    g: I.In[Element, ("N",)],
    p: I.InOut[Element, ("N",)],
    m: I.InOut[Element, ("N",)],
    v: I.InOut[Element, ("N",)],
    lr: I.f32,
    beta1: I.f32,
    beta2: I.f32,
    correction1: I.f32,
    correction2: I.f32,
    eps: I.f32,
    decay: I.f32,
):
    for i in I.parallel(g.dim(0)):
        one = I.cast(1.0, I.f32)
        grad = I.cast(g[i], I.f32)
        mean = beta1 * I.cast(m[i], I.f32) + (one - beta1) * grad
        square = beta2 * I.cast(v[i], I.f32) + ((one - beta2) * grad) * grad
        step = (mean / correction1) / (I.sqrt(square / correction2) + eps) + decay * I.cast(p[i], I.f32)
        updated = I.cast(p[i], I.f32) - lr * step
        m[i] = I.cast(mean, Element)
        v[i] = I.cast(square, Element)
        p[i] = I.cast(updated, Element)


@I.kernel
def adam_moments(g: I.In[I.f32, ("N",)], m: I.InOut[I.f32, ("N",)],
                 v: I.InOut[I.f32, ("N",)], b1: I.f32, b2: I.f32):
    for i in I.parallel(g.dim(0)):
        m[i] = b1 * m[i] + (1. - b1) * g[i]
        v[i] = b2 * v[i] + (1. - b2) * g[i] * g[i]


@I.kernel
def adam_parameter(
    p: I.InOut[I.f32, ("N",)],
    m: I.In[I.f32, ("N",)],
    v: I.In[I.f32, ("N",)],
    lr: I.f32,
    inverse_first: I.f32,
    inverse_second: I.f32,
    eps: I.f32,
    decay: I.f32,
):
    for i in I.parallel(p.dim(0)):
        denominator = 1. / I.rsqrt(v[i] * inverse_second) + eps
        p[i] = p[i] * (1. - lr * decay) - lr * (m[i] * inverse_first) / denominator


@I.program
def adamw_split(g, p, m, v, lr, b1, b2, inverse_first, inverse_second, eps, decay):
    adam_moments(g, m, v, b1, b2)
    adam_parameter(p, m, v, lr, inverse_first, inverse_second, eps, decay)
    return p, m, v


@I.kernel(dtype_defaults={"Element": I.f16})
def rope(
    q: I.InOut[Element, ("B", "HQ", "S", "D")],
    k: I.InOut[Element, ("B", "HK", "S", "D")],
    cosine: I.In[Element, (1, "S", "D")],
    sine: I.In[Element, (1, "S", "D")],
):
    I.require(q.dim(3) % 2 == 0)
    for b in I.parallel(q.dim(0)):
        for t in I.parallel(q.dim(2)):
            half = q.dim(3) // 2
            c = cosine[0, t, :half]
            s = sine[0, t, :half]
            for h in I.parallel(q.dim(1)):
                lo = q[b, h, t, :half]
                hi = q[b, h, t, half:]
                q[b, h, t, :half] = lo * c - hi * s
                q[b, h, t, half:] = hi * c + lo * s
            for h in I.parallel(k.dim(1)):
                lo = k[b, h, t, :half]
                hi = k[b, h, t, half:]
                k[b, h, t, :half] = lo * c - hi * s
                k[b, h, t, half:] = hi * c + lo * s


@I.fn
def _rotate_prefix(x, b, t, c, s, width):
    half = width // 2
    for h in I.parallel(x.dim(1)):
        left = I.cast(x[b, h, t, :half], I.f32)
        right = I.cast(x[b, h, t, half:width], I.f32)
        x[b, h, t, :half] = I.cast(left * c - right * s, x.dtype)
        x[b, h, t, half:width] = I.cast(right * c + left * s, x.dtype)


@I.kernel(dtype_defaults={"Element": I.f16})
def rope_prefix(
    q: I.InOut[Element, ("B", "HQ", "S", "D")],
    k: I.InOut[Element, ("B", "HK", "S", "D")],
    cosine: I.In[Element, (1, "S", "R")],
    sine: I.In[Element, (1, "S", "R")],
):
    width = cosine.dim(2)
    I.require((width % 2 == 0) & (width <= q.dim(3)))
    for b in I.parallel(q.dim(0)):
        for t in I.parallel(q.dim(2)):
            c = I.cast(cosine[0, t, :width//2], I.f32)
            s = I.cast(sine[0, t, :width//2], I.f32)
            _rotate_prefix(q, b, t, c, s, width)
            _rotate_prefix(k, b, t, c, s, width)


@I.kernel(dtype_defaults={"Element": I.f16})
def rotary_embedding_flat(
    x: I.In[Element, ("R", "D")],
    c: I.In[Element, ("U", "F")],
    s: I.In[Element, ("U", "F")],
    y: I.Out[Element, ("R", 2, "F")],
):
    width = x.dim(1)
    half = c.dim(1)
    I.require(width == half * 2)
    I.require((c.dim(0) > 0) and (x.dim(0) % c.dim(0) == 0))
    columns = I.domain(0, width)
    for row in I.parallel(x.dim(0)):
        token = row // (x.dim(0) // c.dim(0))
        i = I.indices(columns)
        partner = I.floor_mod(i - half, width)
        phase = i % half
        sign = I.cast(I.cast(i >= half, I.i32) * 2 - 1, Element)
        other = I.gather(x, (row, partner), True, I.cast(0, Element))
        cosine = I.gather(c, (token, phase), True, I.cast(0, Element))
        sine = I.gather(s, (token, phase), True, I.cast(0, Element))
        rotated = x[row, columns] * cosine + other * sine * sign
        y[row, :, :] = I.reshape(rotated, (2, half))


@I.kernel(dtype_defaults={"Element": I.f16})
def rotary_embedding_equivalent_index(
    x: I.In[Element, ("R", "D")],
    c: I.In[Element, ("U", "F")],
    s: I.In[Element, ("U", "F")],
    y: I.Out[Element, ("R", 2, "F")],
):
    width = x.dim(1)
    half = c.dim(1)
    I.require(width == half * 2)
    I.require((c.dim(0) > 0) and (x.dim(0) % c.dim(0) == 0))
    columns = I.domain(0, width)
    for row in I.parallel(x.dim(0)):
        token = row // (x.dim(0) // c.dim(0))
        i = I.indices(columns)
        partner = (i + half) % width
        phase = i % half
        sign = I.select(i < half, I.cast(-1.0, Element), I.cast(1.0, Element))
        other = I.gather(x, (row, partner), True, I.cast(0, Element))
        cosine = I.gather(c, (token, phase), True, I.cast(0, Element))
        sine = I.gather(s, (token, phase), True, I.cast(0, Element))
        rotated = x[row, columns] * cosine + other * sine * sign
        y[row, :, :] = I.reshape(rotated, (2, half))


@I.kernel(dtype_defaults={"Element": I.bf16})
def rotary_embedding(
    x: I.In[Element, ("B", "S", "H", "D")], cosine: I.In[I.f32, ("S", "F")],
    sine: I.In[I.f32, ("S", "F")], y: I.Out[Element, ("B", "S", "H", "D")],
):
    half = cosine.dim(1)
    I.require(x.dim(3) == 2 * half)
    for b in I.parallel(x.dim(0)):
        for t in I.parallel(x.dim(1)):
            c = cosine[t, :]
            s = sine[t, :]
            for h in I.parallel(x.dim(2)):
                real = I.cast(x[b, t, h, :half], I.f32)
                imag = I.cast(x[b, t, h, half:], I.f32)
                y[b, t, h, :half] = I.cast(real * c - imag * s, Element)
                y[b, t, h, half:] = I.cast(imag * c + real * s, Element)
