"""Affine indexing, indirect reads and alternative transpose domains."""

import intentdsl as I


@I.kernel
def claim_zero_slots(state: I.InOut[I.i32, ("N",)], previous: I.Out[I.i32, ("N",)]):
    for i in I.parallel(state.dim(0)):
        ticket = I.atomic.compare_exchange(state, i, I.i32(0), I.i32(1))
        previous[i] = ticket.old_value


@I.kernel
def embedding_backward_atomic(ids: I.In[I.i32, ("M",)],
                              dy: I.In[I.f32, ("M", "D")],
                              table: I.InOut[I.f32, ("N", "D")]):
    """Accumulate repeated embedding IDs without assuming uniqueness."""
    rows = ids[:]
    columns = I.indices(I.domain(0, table.dim(1)))
    I.atomic.rmw(table, (rows[:, None], columns[None, :]), dy[:, :], op="add")


@I.kernel
def count_route_pairs(ids: I.In[I.i32, ("T", "K")], counts: I.InOut[I.i32, ("E",)]):
    for token in I.parallel(ids.dim(0)):
        for choice in I.parallel(ids.dim(1)):
            key = I.cast(ids[token, choice], I.index)
            if (key >= 0) & (key < counts.dim(0)):
                I.atomic.rmw(counts, key, I.i32(1), op="add")


@I.kernel
def scaled_index_add_unique(
    destination: I.InOut[I.f16, ("N", "R", "D")],
    indices: I.In[I.i64, ("M",)],
    source: I.In[I.f16, ("M", "R", "D")],
    scaling: I.In[I.f16, ("D",)],
    alpha: I.f32,
):
    """Update distinct destination rows. Indices are unique and in [0,N)."""
    for m in I.parallel(source.dim(0)):
        for r in I.parallel(source.dim(1)):
            for c in I.parallel(source.dim(2)):
                target = I.cast(indices[m], I.index)
                before = I.cast(I.gather(destination, (target, r, c), True, I.f16(0)), I.f32)
                delta = alpha * I.cast(scaling[c], I.f32) * I.cast(source[m, r, c], I.f32)
                I.scatter_unique(destination, (target, r, c), I.cast(before + delta, I.f16), valid=True)


@I.kernel
def alternating_signed_indices(shape_source: I.In[I.f32, ("M", "N")], output: I.Out[I.i32, ("M", "N")]):
    (M, N) = shape_source.shape
    columns = I.domain(0, N)
    for row in I.parallel(M):
        positions = I.cast(I.indices(columns), I.i32)
        negative_positions = -positions
        selected = positions if row % 2 == 0 else negative_positions
        output[row, columns] = selected


@I.kernel
def shifted_row_copy(x: I.In[I.f32, ("M", "N")], output: I.Out[I.f32, ("M", "N")]):
    (M, N) = x.shape
    features = I.domain(0, N)
    for row in I.parallel(M):
        shifted_row = (row + 1) % -M % M
        output[row, features] = x[shifted_row, features]


@I.kernel
def grouped_query_head_add(
    query: I.In[I.f16, ("HQ", "N")], key: I.In[I.f16, ("HK", "N")], output: I.Out[I.f16, ("HQ", "N")]
):
    (HQ, N) = query.shape
    tokens = I.domain(0, N)
    for query_head in I.parallel(HQ):
        key_head = (query_head - 32) // 4 + 8
        output[query_head, tokens] = query[query_head, tokens] + key[key_head, tokens]


@I.kernel
def matrix_transpose_product_domains(x: I.In[I.f16, ("M", "N")], output: I.Out[I.f16, ("N", "M")]):
    (M, N) = x.shape
    rows = I.domain(0, M)
    columns = I.domain(0, N)
    for row in I.parallel(rows):
        for column in I.parallel(columns):
            output[column, row] = x[row, column]


@I.kernel
def matrix_transpose_scalar_domains(x: I.In[I.f16, ("M", "N")], output: I.Out[I.f16, ("N", "M")]):
    (M, N) = x.shape
    for row in I.parallel(M):
        for column in I.parallel(N):
            output[column, row] = x[row, column]


@I.kernel
def roll_forward(x: I.In[I.f16, ("N",)], out: I.Out[I.f16, ("N",)], shift: I.Constexpr[I.index] = 4096):
    for i in I.parallel(x.dim(0)):
        out[i] = x[(i + shift) % x.dim(0)]


@I.kernel
def embedding_i32(
    table: I.In[I.f32, ("V", "D")], indices: I.In[I.i32, ("T",)], output: I.Out[I.f32, ("T", "D")]
):
    for t in I.parallel(indices.dim(0)):
        output[t, :] = table[I.cast(indices[t], I.index), :]


@I.kernel
def scalar_table_lookup(
    labels: I.In[I.i32, ("M",)], table: I.In[I.f32, ("C", "D")], out: I.Out[I.f32, ("M", "D")]
):
    for row in I.parallel(labels.dim(0)):
        label = I.cast(labels[row], I.index)
        out[row, :] = table[label, :]


@I.kernel
def transpose_axes(x: I.In[I.f16, ("M", "N")], out: I.Out[I.f16, ("N", "M")]):
    out[:, :] = I.transpose(x[:, :], (1, 0))
