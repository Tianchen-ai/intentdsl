"""A matrix transition with one ordered emission per token."""
import intentdsl as I


@I.fn
def segment_update(q, k, v, pos):
    return I.matmul(k, v, transpose_lhs=True, acc=I.f32)


@I.fn
def compose_updates(first, second):
    return first + second


@I.fn
def apply_update(update, incoming):
    return incoming + update


@I.fn
def emit_segment(q, k, v, pos, incoming):
    scores = I.matmul(q, k, transpose_rhs=True, acc=I.f32)
    causal = I.select(pos[:, None] >= pos[None, :], scores, 0.0)
    return I.matmul(q, incoming, acc=I.f32) + I.matmul(causal, v, acc=I.f32)


@I.kernel
def linear_scan(q: I.In[I.f32, ("B", "T", "D")],
                k: I.In[I.f32, ("B", "T", "D")],
                v: I.In[I.f32, ("B", "T", "V")],
                initial: I.In[I.f32, ("B", "D", "V")],
                out: I.Out[I.f32, ("B", "T", "V")],
                final: I.Out[I.f32, ("B", "D", "V")]):
    positions = I.indices(I.domain(0, q.dim(1)))
    for b in I.parallel(q.dim(0)):
        zero = I.zeros((q.dim(2), v.dim(2)), dtype=I.f32)
        emitted, state = I.region_scan(
            (q[b, :, :], k[b, :, :], v[b, :, :], positions), axis=0,
            summarize=segment_update, combine=compose_updates, identity=zero,
            initial=initial[b, :, :], apply=apply_update, emit=emit_segment,
        )
        out[b, :, :] = emitted
        final[b, :, :] = state


@I.kernel
def linear_attention_scan(q: I.In[I.f32, ("B", "T", "D")],
                          k: I.In[I.f32, ("B", "T", "D")],
                          v: I.In[I.f32, ("B", "T", "V")],
                          out: I.Out[I.f32, ("B", "T", "V")],
                          final: I.Out[I.f32, ("B", "D", "V")]):
    """A complete sequence starts with no incoming history."""
    positions = I.indices(I.domain(0, q.dim(1)))
    for b in I.parallel(q.dim(0)):
        zero = I.zeros((q.dim(2), v.dim(2)), dtype=I.f32)
        emitted, state = I.region_scan(
            (q[b, :, :], k[b, :, :], v[b, :, :], positions), axis=0,
            summarize=segment_update, combine=compose_updates, identity=zero,
            initial=zero, apply=apply_update, emit=emit_segment,
        )
        out[b, :, :] = emitted
        final[b, :, :] = state
