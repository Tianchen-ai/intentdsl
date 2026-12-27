import intentdsl as I


@I.kernel
def expand(x: I.In[I.f32, (16, 8)], state: I.InOut[I.f32, (16, 8)],
           y: I.Out[I.f32, (16, 8)]):
    i = I.indices(I.domain(0, 16))
    j = I.indices(I.domain(0, 8))
    tmp = I.buffer((16, 8), I.f32)
    state[:, :] = x[:, :]
    tmp[:, :] = state[i[:, None], j[None, :]] + I.f32(2)
    y[:, :] = tmp[i[:, None], j[None, :]]


@I.program
def fresh_workspace(x):
    state = I.workspace(I.f32, (16, 8))
    y = I.output(I.f32, (16, 8))
    expand(x, state, y)
    return y


@I.kernel
def append_columns(x: I.In[I.f32, (12, 7)], y: I.In[I.f32, (12, 2)],
                   work: I.InOut[I.f32, (12, 9)], out: I.Out[I.f32, (12, 1)]):
    work[:, 7:9] = y[:, :]
    work[:, :7] = x[:, :]
    local = I.buffer((12,), I.f32)
    local[:] = I.sum(work[:, :], axis=1, acc=I.f32)
    out[:, 0] = local


@I.program
def partitioned_workspace(x, y):
    work = I.workspace(I.f32, (12, 9))
    out = I.output(I.f32, (12, 1))
    append_columns(x, y, work, out)
    return out


@I.kernel
def split_rows(x: I.In[I.f32, (2, 5, 7, 13)], work: I.InOut[I.f32, (2, 5, 7, 13)]):
    for r in I.parallel(2 * 5 * 7):
        i = r // (5 * 7)
        rest = r % (5 * 7)
        j = rest // 7
        k = rest % 7
        values = x[i, j, k, :]
        acc = I.zeros((13,), dtype=I.f32)
        for s in I.ordered(3):
            acc = acc + values
        work[i, j, k, :] = acc


@I.kernel
def read_rows(work: I.In[I.f32, (2, 5, 7, 13)], out: I.Out[I.f32, (2, 5, 7, 13)]):
    out[:] = work[:] + I.f32(1.0)


@I.program
def distributed_workspace(x):
    work = I.workspace(I.f32, (2, 5, 7, 13))
    out = I.output(I.f32, (2, 5, 7, 13))
    split_rows(x, work)
    read_rows(work, out)
    return out
