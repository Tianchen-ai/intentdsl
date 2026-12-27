"""Causal indexed attention, with a shared latent key/value gradient."""

import intentdsl as I


@I.kernel
def sparse_gradient_delta(
    out: I.In[I.bf16, ("B", "T", "H", "V")],
    dy: I.In[I.bf16, ("B", "T", "H", "V")],
    delta: I.Out[I.f32, ("B", "T", "H")],
):
    delta[:, :, :] = I.sum(I.cast(out[:, :, :, :], I.f32) * I.cast(dy[:, :, :, :], I.f32), axis=3)


@I.kernel(fast_math=False)
def sparse_gradient_main(
    q: I.In[I.bf16, ("B", "T", "H", "D")],
    kv: I.In[I.bf16, ("B", "K", "G", "D")],
    dy: I.In[I.bf16, ("B", "T", "H", "V")],
    selected: I.In[I.i32, ("B", "T", "G", "P")],
    logs: I.In[I.f32, ("B", "T", "H")],
    delta: I.In[I.f32, ("B", "T", "H")],
    dkv: I.InOut[I.f32, ("B", "K", "G", "D")],
    dq: I.Out[I.bf16, ("B", "T", "H", "D")],
    scale: I.f32,
):
    I.require((q.dim(2) % kv.dim(2) == 0) & (dy.dim(3) <= q.dim(3)))
    group = q.dim(2) // kv.dim(2)
    cols = I.indices(I.domain(0, q.dim(3)))
    for b in I.parallel(q.dim(0)):
        for t in I.parallel(q.dim(1)):
            for g in I.parallel(kv.dim(2)):
                lo, hi = g * group, (g + 1) * group
                query = q[b, t, lo:hi, :]
                ids = I.cast(selected[b, t, g, :], I.index)
                valid = (ids >= 0) & (ids <= t) & (ids < kv.dim(1))
                safe = I.select(valid, ids, 0)
                keys = I.gather(kv, (b, safe[:, None], g, cols[None, :]), True, I.bf16(0))
                heads = lo + I.indices(I.domain(0, group))
                dout = I.gather(
                    dy, (b, t, heads[:, None], cols[None, :]), cols[None, :] < dy.dim(3), I.bf16(0)
                )
                dots = I.matmul(query, keys, transpose_rhs=True, acc=I.f32)
                prob = I.exp2(dots * (scale * I.LOG2E) - logs[b, t, lo:hi, None])
                p = I.select(valid[None, :], prob, 0.0)
                dp = I.matmul(dout, keys, transpose_rhs=True, acc=I.f32)
                ds = I.cast((dp - delta[b, t, lo:hi, None]) * p * scale, I.bf16)
                dq[b, t, lo:hi, :] = I.cast(I.matmul(ds, keys, acc=I.f32), I.bf16)
                dk = I.matmul(ds, query, transpose_lhs=True, acc=I.f32)
                dv = I.matmul(I.cast(p, I.bf16), dout, transpose_lhs=True, acc=I.f32)
                update = I.select(valid[:, None], dk + dv, 0.0)
                I.atomic.rmw(dkv, (b, safe[:, None], g, cols[None, :]), update, op="add")


@I.kernel
def sparse_gradient_store(x: I.In[I.f32, ("B", "K", "G", "D")], y: I.Out[I.bf16, ("B", "K", "G", "D")]):
    y[:, :, :, :] = I.cast(x[:, :, :, :], I.bf16)


@I.program
def sparse_mla_backward(q, kv, dy, selected, out, logs, scale):
    delta = I.workspace(I.f32, (q.dim(0), q.dim(1), q.dim(2)))
    acc = I.workspace(I.f32, (kv.dim(0), kv.dim(1), kv.dim(2), kv.dim(3)))
    dq = I.output(q.dtype, (q.dim(0), q.dim(1), q.dim(2), q.dim(3)))
    dkv = I.output(kv.dtype, (kv.dim(0), kv.dim(1), kv.dim(2), kv.dim(3)))
    I.fill(acc, 0.0)
    sparse_gradient_delta(out, dy, delta)
    sparse_gradient_main(q, kv, dy, selected, logs, delta, acc, dq, scale)
    sparse_gradient_store(acc, dkv)
    return dq, dkv
