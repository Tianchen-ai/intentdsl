"""Chunked delta rule via a batched unit lower triangular solve.

The solution has two parts W and U. On entry in state A, the corrected
values are U - W A. Blocks are independent until the state propagation
stage. The last block is padded by uncoupled zero equations.
"""

import intentdsl as I

from .._types import Element


@I.kernel(dtype_defaults={"Element": I.bf16})
def delta_prefix(
    gate: I.In[Element, ("B", "T", "H")],
    prefix: I.Out[I.f32, ("B", "H", "C", "S")],
):
    size = prefix.dim(3)
    for b in I.parallel(gate.dim(0)):
        for h in I.parallel(gate.dim(2)):
            for c in I.parallel(prefix.dim(2)):
                rows = c * size + I.indices(I.domain(0, size))
                x = I.gather(gate, (b, rows, h), rows < gate.dim(1), I.cast(0, Element))
                prefix[b, h, c, :] = I.cumsum(I.cast(x, I.f32), axis=0)


@I.kernel(dtype_defaults={"Element": I.bf16})
def delta_inputs(
    q: I.In[Element, ("B", "T", "H", "K")],
    k: I.In[Element, ("B", "T", "H", "K")],
    queries: I.Out[Element, ("R", "S", "K")],
    keys: I.Out[Element, ("R", "S", "K")],
    scale: I.f32,
):
    for r in I.parallel(keys.dim(0)):
        for i in I.parallel(keys.dim(1)):
            h = r % q.dim(2)
            b = (r // q.dim(2)) % q.dim(0)
            pos = (r // (q.dim(0) * q.dim(2))) * keys.dim(1) + i
            if pos < q.dim(1):
                queries[r, i, :] = I.cast(I.cast(q[b, pos, h, :], I.f32) * scale, Element)
                keys[r, i, :] = k[b, pos, h, :]
            else:
                queries[r, i, :] = I.zeros((q.dim(3),), dtype=Element)
                keys[r, i, :] = I.zeros((q.dim(3),), dtype=Element)


@I.kernel(dtype_defaults={"Element": I.bf16})
def delta_factors(
    gram: I.In[I.f32, ("R", "S", "S")],
    beta: I.In[Element, ("B", "T", "H")],
    prefix: I.In[I.f32, ("B", "H", "C", "S")],
    lower: I.Out[I.f32, ("B", "H", "C", "S", "S")],
):
    I.require(gram.dim(0) == prefix.dim(0) * prefix.dim(1) * prefix.dim(2))
    for b in I.parallel(prefix.dim(0)):
        for h in I.parallel(prefix.dim(1)):
            for c in I.parallel(prefix.dim(2)):
                for i in I.parallel(prefix.dim(3)):
                    r = (c * prefix.dim(0) + b) * prefix.dim(1) + h
                    pos = c * prefix.dim(3) + i
                    j = I.indices(I.domain(0, prefix.dim(3)))
                    strength = I.gather(beta, (b, pos, h), pos < beta.dim(1), I.cast(0, Element))
                    g = prefix[b, h, c, i] - prefix[b, h, c, :]
                    decay = I.exp(I.select(j < i, g, 0.0))
                    lower[b, h, c, i, :] = I.select(
                        j < i, I.cast(strength, I.f32) * gram[r, i, :] * decay, 0.0
                    )


@I.kernel(dtype_defaults={"Element": I.bf16})
def delta_rhs(
    keys: I.In[Element, ("B", "T", "H", "K")],
    values: I.In[Element, ("B", "T", "H", "V")],
    beta: I.In[Element, ("B", "T", "H")],
    entry_weight: I.In[I.f32, ("B", "H", "C", "S")],
    rhs: I.Out[I.f32, ("B", "H", "C", "S", "D")],
):
    size = entry_weight.dim(3)
    split = keys.dim(3)
    I.require(rhs.dim(4) == split + values.dim(3))
    for b in I.parallel(keys.dim(0)):
        for h in I.parallel(keys.dim(2)):
            for c in I.parallel(entry_weight.dim(2)):
                for i in I.parallel(size):
                    t = c * size + i
                    if t < keys.dim(1):
                        w = I.cast(beta[b, t, h], I.f32)
                        key = I.cast(keys[b, t, h, :], I.f32)
                        rhs[b, h, c, i, :split] = w * (key * entry_weight[b, h, c, i])
                        rhs[b, h, c, i, split:] = w * I.cast(values[b, t, h, :], I.f32)
                    else:
                        rhs[b, h, c, i, :] = I.zeros((rhs.dim(4),), dtype=I.f32)


@I.kernel
def unit_lower_solve(
    lower: I.In[I.f32, ("B", "H", "C", "S", "S")],
    rhs: I.InOut[I.f32, ("B", "H", "C", "S", "D")],
):
    # Each column owns a complete forward solve. No two owners read
    # or overwrite the same right-hand side.
    for b in I.parallel(rhs.dim(0)):
        for h in I.parallel(rhs.dim(1)):
            for c in I.parallel(rhs.dim(2)):
                for col in I.parallel(rhs.dim(4)):
                    for row in I.ordered(rhs.dim(3)):
                        prior = I.sum(lower[b, h, c, row, :row] * rhs[b, h, c, :row, col], axis=0)
                        rhs[b, h, c, row, col] = rhs[b, h, c, row, col] - prior


@I.kernel(dtype_defaults={"Element": I.bf16})
def delta_panels(
    queries: I.In[Element, ("R", "S", "K")],
    keys: I.In[Element, ("R", "S", "K")],
    entry_weight: I.In[I.f32, ("B", "H", "C", "S")],
    end_weight: I.In[I.f32, ("B", "H", "C", "S")],
    solved: I.In[I.f32, ("B", "H", "C", "S", "D")],
    w: I.Out[Element, ("C", "B", "H", "S", "K")],
    weighted_query: I.Out[Element, ("C", "B", "H", "S", "K")],
    weighted: I.Out[Element, ("C", "B", "H", "S", "K")],
    values: I.Out[Element, ("C", "B", "H", "S", "V")],
):
    span = entry_weight.dim(3)
    split = keys.dim(2)
    I.require(queries.dim(0) == entry_weight.dim(2) * entry_weight.dim(0) * entry_weight.dim(1))
    I.require(solved.dim(4) == split + values.dim(4))
    for c in I.parallel(w.dim(0)):
        for b in I.parallel(w.dim(1)):
            for h in I.parallel(w.dim(2)):
                for i in I.parallel(w.dim(3)):
                    r = (c * entry_weight.dim(0) + b) * entry_weight.dim(1) + h
                    into = entry_weight[b, h, c, i]
                    out_of = end_weight[b, h, c, i]
                    w[c, b, h, i, :] = I.cast(solved[b, h, c, i, :split], Element)
                    weighted_query[c, b, h, i, :] = I.cast(I.cast(queries[r, i, :], I.f32) * into, Element)
                    weighted[c, b, h, i, :] = I.cast(I.cast(keys[r, i, :], I.f32) * out_of, Element)
                    values[c, b, h, i, :] = I.cast(solved[b, h, c, i, split:], Element)


@I.kernel
def delta_decay(
    prefix: I.In[I.f32, ("B", "H", "C", "S")],
    entry_weight: I.Out[I.f32, ("B", "H", "C", "S")],
    end_weight: I.Out[I.f32, ("B", "H", "C", "S")],
    decay: I.Out[I.f32, ("C", "B", "H")],
):
    # Both the WY right hand side and the inter-block query consume
    # the same prefix exponential. Compute it once over a whole panel.
    for c in I.parallel(prefix.dim(2)):
        for b in I.parallel(prefix.dim(0)):
            for h in I.parallel(prefix.dim(1)):
                last = prefix[b, h, c, prefix.dim(3) - 1]
                g = prefix[b, h, c, :]
                entry_weight[b, h, c, :] = I.exp(g)
                end_weight[b, h, c, :] = I.exp(last - g)
                decay[c, b, h] = I.exp(last)


@I.kernel(dtype_defaults={"Element": I.bf16})
def delta_scores(
    q: I.In[Element, ("R", "S", "K")],
    k: I.In[Element, ("R", "S", "K")],
    scores: I.Out[I.f32, ("R", "S", "S")],
):
    scores[:, :, :] = I.matmul(q[:, :, :], k[:, :, :], transpose_rhs=True, acc=I.f32)


@I.kernel(dtype_defaults={"Element": I.bf16})
def delta_weights(
    scores: I.In[I.f32, ("R", "S", "S")],
    prefix: I.In[I.f32, ("B", "H", "C", "S")],
    weights: I.Out[Element, ("C", "B", "H", "S", "S")],
):
    I.require(scores.dim(0) == prefix.dim(0) * prefix.dim(1) * prefix.dim(2))
    for c in I.parallel(weights.dim(0)):
        for b in I.parallel(weights.dim(1)):
            for h in I.parallel(weights.dim(2)):
                for i in I.parallel(weights.dim(3)):
                    r = (c * prefix.dim(0) + b) * prefix.dim(1) + h
                    j = I.indices(I.domain(0, prefix.dim(3)))
                    g = prefix[b, h, c, i] - prefix[b, h, c, :]
                    decay = I.exp(I.select(j <= i, g, 0.0))
                    weights[c, b, h, i, :] = I.cast(I.select(j <= i, scores[r, i, :] * decay, 0.0), Element)


@I.fn
def unit_lower_inverse(matrix, rows, size):
    # Forward substitution on the identity. Only entries strictly below
    # the diagonal participate, even if the caller passes a dense matrix.
    identity = I.cast(rows[:, None] == rows[None, :], I.f32)
    inverse = identity
    for i in I.ordered(1, size):
        coefficients = I.select(rows < i, matrix[i, :], 0.0)
        correction = I.sum(coefficients[:, None] * inverse, axis=0)
        inverse = I.select((rows == i)[:, None], identity[i, :] - correction, inverse)
    return inverse


@I.kernel(fast_math=True, denormal_fp_math="preserve-sign", dtype_defaults={"Element": I.bf16})
def delta_prepare(
    q: I.In[Element, ("B", "T", "H", "K")],
    k: I.In[Element, ("B", "T", "H", "K")],
    v: I.In[Element, ("B", "T", "H", "V")],
    gate: I.In[Element, ("B", "T", "H")],
    beta: I.In[Element, ("B", "T", "H")],
    w: I.Out[Element, ("C", "B", "H", "S", "K")],
    u: I.Out[Element, ("C", "B", "H", "S", "V")],
    query: I.Out[Element, ("C", "B", "H", "S", "K")],
    weights: I.Out[Element, ("C", "B", "H", "S", "S")],
    keys: I.Out[Element, ("C", "B", "H", "S", "K")],
    decay: I.Out[I.f32, ("C", "B", "H")],
    scale: I.f32,
    bf16_application: I.Constexpr[I.bool] = False,
    beta_first: I.Constexpr[I.bool] = False,
):
    size = w.dim(3)
    for c in I.parallel(w.dim(0)):
        for b in I.parallel(w.dim(1)):
            for h in I.parallel(w.dim(2)):
                i = I.indices(I.domain(0, size))
                t = c * size + i
                valid = t < q.dim(1)
                d = I.indices(I.domain(0, q.dim(3)))
                f = I.indices(I.domain(0, v.dim(3)))
                zero = I.cast(0, Element)
                g = I.gather(gate, (b, t, h), valid, zero)
                strength = I.cast(I.gather(beta, (b, t, h), valid, zero), I.f32)
                prefix = I.cumsum(I.cast(g, I.f32), axis=0)
                into = I.exp(prefix)
                last = prefix[-1]
                decay[c, b, h] = I.exp(last)
                causal = i[:, None] >= i[None, :]
                distance = I.select(causal, prefix[:, None] - prefix[None, :], 0.0)
                attenuation = I.select(causal, I.exp(distance), 0.0)

                key = I.gather(k, (b, t[:, None], h, d[None, :]), valid[:, None], zero)
                gram = I.matmul(key, key, transpose_rhs=True, acc=I.f32)
                coupling = (strength[:, None] * gram) * attenuation
                # Inversion always stays in FP32. The optional author
                # variant rounds the inverse and both fully formed RHS
                # inputs at the original BF16 matrix boundaries.
                inverse = unit_lower_inverse(coupling, i, size)
                value = I.gather(v, (b, t[:, None], h, f[None, :]), valid[:, None], zero)
                if beta_first:
                    weighted_key = I.cast(key, I.f32) * strength[:, None]
                    key_input = weighted_key * into[:, None]
                else:
                    wk = I.cast(key, I.f32) * into[:, None]
                    key_input = strength[:, None] * wk
                value_input = strength[:, None] * I.cast(value, I.f32)
                if bf16_application:
                    application = I.cast(inverse, I.bf16)
                    rhs = I.cast(key_input, I.bf16)
                    rhs_v = I.cast(value_input, I.bf16)
                else:
                    application = inverse
                    rhs = key_input
                    rhs_v = value_input
                w[c, b, h, :, :] = I.cast(I.matmul(application, rhs, acc=I.f32), Element)
                u[c, b, h, :, :] = I.cast(I.matmul(application, rhs_v, acc=I.f32), Element)

                x = I.gather(q, (b, t[:, None], h, d[None, :]), valid[:, None], zero)
                scaled = I.cast(I.cast(x, I.f32) * scale, Element)
                scores = I.matmul(scaled, key, transpose_rhs=True, acc=I.f32)
                weights[c, b, h, :, :] = I.cast(scores * attenuation, Element)
                query[c, b, h, :, :] = I.cast(I.cast(scaled, I.f32) * into[:, None], Element)
                keys[c, b, h, :, :] = I.cast(I.cast(key, I.f32) * I.exp(last - prefix)[:, None], Element)


@I.kernel(dtype_defaults={"Element": I.bf16})
def delta_recurrence(
    w: I.In[Element, ("C", "B", "H", "S", "K")],
    u: I.In[Element, ("C", "B", "H", "S", "V")],
    q: I.In[Element, ("C", "B", "H", "S", "K")],
    weights: I.In[Element, ("C", "B", "H", "S", "S")],
    keys: I.In[Element, ("C", "B", "H", "S", "K")],
    decay: I.In[I.f32, ("C", "B", "H")],
    output: I.Out[Element, ("B", "T", "H", "V")],
    final: I.Out[I.f32, ("B", "H", "K", "V")],
):
    for b in I.parallel(w.dim(1)):
        for h in I.parallel(w.dim(2)):
            state = I.zeros((w.dim(4), u.dim(4)), dtype=I.f32)
            for c in I.ordered(w.dim(0)):
                entry = I.cast(state, Element)
                projected = I.matmul(w[c, b, h, :, :], entry, acc=I.f32)
                values = I.cast(I.cast(u[c, b, h, :, :], I.f32) - projected, Element)
                inter = I.matmul(q[c, b, h, :, :], entry, acc=I.f32)
                intra = I.matmul(weights[c, b, h, :, :], values, acc=I.f32)
                pos = c * w.dim(3) + I.indices(I.domain(0, w.dim(3)))
                col = I.indices(I.domain(0, u.dim(4)))
                I.scatter_unique(
                    output, (b, pos[:, None], h, col[None, :]),
                    I.cast(inter + intra, Element), valid=(pos < output.dim(1))[:, None],
                )
                update = I.matmul(keys[c, b, h, :, :], values, transpose_lhs=True, acc=I.f32)
                state = state * decay[c, b, h] + update
            final[b, h, :, :] = state


@I.kernel(dtype_defaults={"Element": I.bf16})
def delta_output(
    tiles: I.In[Element, ("C", "B", "H", "S", "V")],
    output: I.Out[Element, ("B", "T", "H", "V")],
):
    span = tiles.dim(3)
    I.require(tiles.dim(0) == (output.dim(1) + span - 1) // span)
    for b in I.parallel(output.dim(0)):
        for t in I.parallel(output.dim(1)):
            for h in I.parallel(output.dim(2)):
                output[b, t, h, :] = tiles[t // span, b, h, t % span, :]


@I.program
def chunk_gated_delta(q, k, v, gate, beta, scale, span: I.Constexpr[I.index] = 64,
                      bf16_application: I.Constexpr[I.bool] = False,
                      beta_first: I.Constexpr[I.bool] = False):
    I.require(span > 0)
    count = I.ceildiv(q.dim(1), span)
    decay = I.workspace(I.f32, (count, q.dim(0), q.dim(2)))
    w = I.workspace(q.dtype, (count, q.dim(0), q.dim(2), span, q.dim(3)))
    weighted_query = I.workspace(q.dtype, w.shape)
    weighted_key = I.workspace(k.dtype, w.shape)
    u = I.workspace(v.dtype, (count, v.dim(0), v.dim(2), span, v.dim(3)))
    weights = I.workspace(q.dtype, (count, q.dim(0), q.dim(2), span, span))
    delta_prepare(q, k, v, gate, beta, w, u, weighted_query, weights, weighted_key, decay,
                  scale, bf16_application, beta_first)

    # One ordered recurrence owns the state for the whole sequence.
    output = I.output(v.dtype, v.shape)
    final = I.output(I.f32, (q.dim(0), q.dim(2), q.dim(3), v.dim(3)))
    delta_recurrence(w, u, weighted_query, weights, weighted_key, decay, output, final)
    return output, final
