"""Run-length encoding and length-weighted two-level ragged reductions."""

import intentdsl as I


@I.kernel
def unique_consecutive(
    values: I.In[I.i32, ("B", "N")],
    unique: I.Out[I.i32, ("B", "N")],
    inverse: I.Out[I.i32, ("B", "N")],
    counts: I.Out[I.i32, ("B",)],
    lengths: I.InOut[I.i32, ("B", "N")],
):
    for b in I.parallel(values.dim(0)):
        unique[b, :] = I.i32(0)
        previous = I.i32(0)
        group = I.i32(-1)
        for i in I.ordered(values.dim(1)):
            value = values[b, i]
            if (i == 0) | (previous != value):
                group = group + I.i32(1)
                unique[b, I.cast(group, I.index)] = value
            pos = I.cast(group, I.index)
            lengths[b, pos] = lengths[b, pos] + I.i32(1)
            inverse[b, i] = group
            previous = value
        counts[b] = group + I.i32(1)


@I.kernel
def nested_means(
    docs: I.In[I.i32, ("D1",)],
    offsets: I.In[I.i32, ("S1",)],
    x: I.In[I.f32, ("T", "F")],
    sentences: I.Out[I.f32, ("S", "F")],
    documents: I.Out[I.f32, ("D", "F")],
):
    for doc in I.parallel(documents.dim(0)):
        for f in I.parallel(x.dim(1)):
            start = I.cast(docs[doc], I.index)
            end = I.cast(docs[doc + 1], I.index)
            total = I.f32(0)
            for s in I.ordered(start, end):
                lo = I.cast(offsets[s], I.index)
                hi = I.cast(offsets[s + 1], I.index)
                part = I.sum(x[lo:hi, f], axis=0)
                mean = part / I.cast(I.maximum(hi - lo, 1), I.f32)
                I.scatter_unique(sentences, (s, f), mean, valid=True)
                total = total + part
            n = offsets[end] - offsets[start]
            documents[doc, f] = total / I.cast(I.maximum(n, 1), I.f32)


@I.program
def nested_jagged_mean_pool(docs, offsets, x):
    sentences = I.output(x.dtype, (offsets.dim(0) - 1, x.dim(1)))
    documents = I.output(x.dtype, (docs.dim(0) - 1, x.dim(1)))
    nested_means(docs, offsets, x, sentences, documents)
    return sentences, documents


@I.kernel
def indexed_means(
    docs: I.In[I.i32, ("D1",)],
    offsets: I.In[I.i32, ("S1",)],
    sentence_order: I.In[I.i32, ("S",)],
    token_order: I.In[I.i32, ("T",)],
    x: I.In[I.f32, ("T", "F")],
    sentences: I.Out[I.f32, ("S", "F")],
    documents: I.Out[I.f32, ("D", "F")],
):
    """The sentence order is a permutation. Repeated token indices are legal."""
    for doc in I.parallel(documents.dim(0)):
        for f in I.parallel(x.dim(1)):
            start = I.cast(docs[doc], I.index)
            end = I.cast(docs[doc + 1], I.index)
            total = I.f32(0)
            tokens = I.i32(0)
            for p in I.ordered(start, end):
                s = I.cast(sentence_order[p], I.index)
                lo = I.cast(offsets[s], I.index)
                hi = I.cast(offsets[s + 1], I.index)
                source = I.gather(x, (token_order[lo:hi], f), True, I.f32(0))
                part = I.sum(source, axis=0)
                mean = part / I.cast(I.maximum(hi - lo, 1), I.f32)
                I.scatter_unique(sentences, (s, f), mean, valid=True)
                total = total + part
                tokens = tokens + I.cast(hi - lo, I.i32)
            documents[doc, f] = total / I.cast(I.maximum(tokens, 1), I.f32)


@I.program
def nested_jagged_mean_pool_indexed(docs, offsets, sentence_order, token_order, x):
    sentences = I.output(x.dtype, (offsets.dim(0) - 1, x.dim(1)))
    documents = I.output(x.dtype, (docs.dim(0) - 1, x.dim(1)))
    indexed_means(docs, offsets, sentence_order, token_order, x, sentences, documents)
    return sentences, documents


@I.kernel
def sentence_means(
    offsets: I.In[I.i32, ("S1",)],
    values: I.In[I.f32, ("T", "F")],
    sums: I.Out[I.f32, ("S", "F")],
    means: I.Out[I.f32, ("S", "F")],
):
    for s in I.parallel(sums.dim(0)):
        lo = I.cast(offsets[s], I.index)
        hi = I.cast(offsets[s + 1], I.index)
        total = I.sum(values[lo:hi, :], axis=0)
        sums[s, :] = total
        means[s, :] = total / I.cast(I.maximum(hi-lo, 1), I.f32)


@I.kernel
def document_means(
    docs: I.In[I.i32, ("D1",)],
    offsets: I.In[I.i32, ("S1",)],
    sums: I.In[I.f32, ("S", "F")],
    means: I.Out[I.f32, ("D", "F")],
):
    for d in I.parallel(means.dim(0)):
        lo = I.cast(docs[d], I.index)
        hi = I.cast(docs[d + 1], I.index)
        n = offsets[hi] - offsets[lo]
        means[d, :] = I.sum(sums[lo:hi, :], axis=0) / I.cast(I.maximum(n, 1), I.f32)


@I.program
def nested_jagged_mean_pool_split(docs, offsets, values):
    sums = I.workspace(values.dtype, (offsets.dim(0) - 1, values.dim(1)))
    sentences = I.output(values.dtype, (offsets.dim(0) - 1, values.dim(1)))
    documents = I.output(values.dtype, (docs.dim(0) - 1, values.dim(1)))
    sentence_means(offsets, values, sums, sentences)
    document_means(docs, offsets, sums, documents)
    return sentences, documents
