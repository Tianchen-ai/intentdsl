import intentdsl as I


@I.kernel
def centered_activation(a: I.In[I.f32, (64, 96)], w: I.In[I.f32, (256, 96)],
                        b: I.In[I.f32, (256,)], scale: I.In[I.f32, (64,)],
                        out: I.Out[I.f32, (64, 256)]):
    v = I.maximum(I.matmul(a, w, transpose_rhs=True, acc=I.f32) + b[None, :], I.f32(0.0))
    mean = I.mean(v, axis=1, keepdims=True, acc=I.f32)
    out[:, :] = (v - mean) * scale[:, None]


@I.kernel
def residual_product(a: I.In[I.f32, (64, 96)], w: I.In[I.f32, (96, 256)],
                     out: I.Out[I.f32, (64, 256)]):
    v = I.einsum("mk,kn->mn", a[:, :], w[:, :], acc=I.f32)
    out[:, :] = v - I.mean(v, axis=0, keepdims=True, acc=I.f32)


@I.kernel
def reduce_only(a: I.In[I.f32, (64, 96)], w: I.In[I.f32, (96, 256)],
                out: I.Out[I.f32, (64,)]):
    v = I.matmul(a, w, acc=I.f32)
    out[:] = I.sum(v, axis=1, acc=I.f32)


@I.kernel
def private_scale(a: I.In[I.f32, (64, 64)], w: I.In[I.f32, (64, 64)],
                  out: I.Out[I.f32, (64, 64)]):
    x = I.buffer((64, 64), I.f32)
    z = I.buffer((64, 64), I.f32)
    scale = I.buffer((64,), I.f32)
    p = I.buffer((64, 64), I.f32)
    x[:, :] = a[:, :]
    z[:, :] = w[:, :]
    for j in I.ordered(8):
        x[:, j] = x[:, j] * I.f32(2.0)
        z[:, j] = z[:, j] * I.f32(0.5)
    scale[:] = I.sum(x[:, :], axis=0, acc=I.f32)
    p[:, :] = x[:, :] + scale[None, :]
    out[:, :] = I.matmul(p[:, :], I.transpose(z[:, :], (1, 0)), acc=I.f32)


@I.kernel
def private_snapshot(a: I.In[I.f32, (32, 32)], b: I.In[I.f32, (32, 32)],
                     out: I.Out[I.f32, (32, 32)]):
    x = I.buffer((32, 32), I.f32)
    y = I.buffer((32, 32), I.f32)
    x[:, :] = a[:, :]
    y[:, :] = x[:, :] + I.f32(1.0)
    x[:, :] = b[:, :]
    out[:, :] = I.matmul(y[:, :], x[:, :], acc=I.f32)


@I.kernel
def weighted_gram(a: I.In[I.f32, (16, 32)], y: I.Out[I.f32, (16, 16)]):
    left = I.buffer((16, 32), I.f32, init=0.0)
    weights = I.buffer((32,), I.f32, init=0.0)
    for k in I.parallel(32):
        x = a[:, k]
        left[:, k] = x * x
        weights[k] = I.sum(x, axis=0, acc=I.f32) * I.f32(0.125)
    y[:, :] = I.matmul(left[:] * weights[None, :], left[:], transpose_rhs=True, acc=I.f32)


@I.kernel
def formed_table_product(x: I.In[I.f32, (128, 96)], w: I.In[I.f32, (96, 64)],
                         y: I.Out[I.f32, (128, 64)]):
    table = I.buffer((128, 96), I.f32, init=-1.)
    for p in I.parallel(128 * 96):
        i = p // 96
        j = p % 96
        table[i, j] = x[i, j] * I.f32(2.0) - I.f32(0.25)
    y[:] = I.matmul(table, w, acc=I.f32)


@I.kernel
def formed_table_gram(x: I.In[I.f32, (128, 96)], y: I.Out[I.f32, (128, 128)]):
    table = I.buffer((128, 96), I.f32, init=0.)
    for p in I.parallel(12288):
        i = p // 96
        j = p % 96
        table[i, j] = I.abs(x[i, j])
    y[:] = I.matmul(table, table, transpose_rhs=True, acc=I.f32)
