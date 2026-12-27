"""Chunk-local state-space contraction with a carried state and residual."""
import intentdsl as I

from .._types import Element, State


@I.fn
def _chunk_terms(cb, x, dt, decay, basis, previous, b, chunk, h, group, tokens, length):
    local = I.domain(0, length)
    pos = I.indices(local)
    a = I.cast(decay[b, h, chunk, local], I.f32)
    scale = I.cast(dt[b, h, chunk, local], I.f32)
    coeff = I.cast(cb[b, chunk, group, local, local], I.f32)
    decay_matrix = I.exp(I.minimum(a[:, None] - a[None, :], 0.0))
    weights = I.select(pos[:, None] >= pos[None, :],
                       coeff * decay_matrix * scale[None, :], 0.0)
    values = x[b, tokens, h, :]
    prior = I.matmul(basis[b, tokens, group, :], I.cast(previous[b, chunk, h, :, :], Element),
                     transpose_rhs=True, acc=I.f32)
    initial = prior * I.exp(a[:, None])
    return initial, I.cast(weights, Element), values


@I.kernel(dtype_defaults={"Element": I.bf16, "State": I.f32})
def mamba_chunk_scan(
    cb: I.In[Element, ("B", "C", "G", "S", "S")],
    x: I.In[Element, ("B", "L", "H", "P")],
    dt: I.In[State, ("B", "H", "C", "S")],
    decay: I.In[State, ("B", "H", "C", "S")],
    basis: I.In[Element, ("B", "L", "G", "N")],
    previous: I.In[State, ("B", "C", "H", "P", "N")],
    residual: I.In[State, ("H",)],
    output: I.Out[Element, ("B", "L", "H", "P")],
):
    width = cb.dim(3)
    I.require(cb.dim(2) > 0 and x.dim(2) % cb.dim(2) == 0)
    I.require((cb.dim(1) - 1) * width < x.dim(1) and x.dim(1) <= cb.dim(1) * width)
    for b in I.parallel(x.dim(0)):
        for chunk in I.parallel(cb.dim(1)):
            for h in I.parallel(x.dim(2)):
                group = h // (x.dim(2) // cb.dim(2))
                start = chunk * width
                end = I.minimum(start + width, x.dim(1))
                tokens = I.domain(start, end)
                initial, coeff, values = _chunk_terms(
                    cb, x, dt, decay, basis, previous, b, chunk, h, group, tokens, end - start)
                current = I.matmul(coeff, values, acc=I.f32)
                out = initial + current
                output[b, tokens, h, :] = I.cast(out + I.cast(values, I.f32) * I.cast(residual[h], I.f32), Element)


@I.kernel(dtype_defaults={"Element": I.bf16, "State": I.f32})
def seeded_chunk_scan(
    cb: I.In[Element, ("B", "C", "G", "S", "S")],
    x: I.In[Element, ("B", "L", "H", "P")],
    dt: I.In[State, ("B", "H", "C", "S")],
    decay: I.In[State, ("B", "H", "C", "S")],
    basis: I.In[Element, ("B", "L", "G", "N")],
    previous: I.In[State, ("B", "C", "H", "P", "N")],
    residual: I.In[State, ("H",)],
    output: I.Out[Element, ("B", "L", "H", "P")],
):
    """Use the incoming state as the FP32 seed of the local contraction."""
    width = cb.dim(3)
    I.require(cb.dim(2) > 0 and x.dim(2) % cb.dim(2) == 0)
    I.require((cb.dim(1) - 1) * width < x.dim(1) and x.dim(1) <= cb.dim(1) * width)
    for b in I.parallel(x.dim(0)):
        for chunk in I.parallel(cb.dim(1)):
            for h in I.parallel(x.dim(2)):
                group = h // (x.dim(2) // cb.dim(2))
                start = chunk * width
                end = I.minimum(start + width, x.dim(1))
                tokens = I.domain(start, end)
                initial, coeff, values = _chunk_terms(
                    cb, x, dt, decay, basis, previous, b, chunk, h, group, tokens, end - start)
                out = I.matmul(coeff, values, acc=I.f32, init=initial)
                output[b, tokens, h, :] = I.cast(out + I.cast(values, I.f32) * I.cast(residual[h], I.f32), Element)
