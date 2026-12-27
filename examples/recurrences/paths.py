"""Ordered dynamic programs with bounded private storage."""
import intentdsl as I


@I.kernel
def _best_paths(
    emissions: I.In[I.f32, ("B", "T", "N")],
    transitions: I.In[I.f32, ("N", "N")],
    predecessor: I.Out[I.i32, ("B", "T", "N")],
    score: I.Out[I.f32, ("B",)],
):
    # Index zero holds the best ending state. Subsequent entries point
    # from each destination to the first maximizing predecessor.
    batches, length, states = emissions.shape
    for batch in I.parallel(batches):
        previous = emissions[batch, 0, :]
        for t in I.ordered(1, length):
            best, source = I.arg_reduce.max(previous[:, None] + transitions[:, :], axis=0)
            predecessor[batch, t, :] = I.cast(source, I.i32)
            previous = best + emissions[batch, t, :]
        final, last = I.arg_reduce.max(previous, axis=0)
        score[batch] = final
        predecessor[batch, 0, :] = I.full((states,), I.cast(last, I.i32), dtype=I.i32)


@I.kernel
def _trace_paths(
    predecessor: I.In[I.i32, ("B", "T", "N")], path: I.Out[I.i32, ("B", "T")],
):
    length = predecessor.dim(1)
    for batch in I.parallel(predecessor.dim(0)):
        state = predecessor[batch, 0, 0]
        path[batch, length - 1] = state
        for step in I.ordered(1, length):
            time = length - step
            state = predecessor[batch, time, I.cast(state, I.index)]
            path[batch, time - 1] = state


@I.program
def viterbi_decode(emissions, transitions):
    I.require((emissions.dim(1) > 0) & (emissions.dim(2) > 0))
    predecessor = I.workspace(I.i32, emissions.shape)
    score = I.output(I.f32, (emissions.dim(0),))
    path = I.output(I.i32, (emissions.dim(0), emissions.dim(1)))
    _best_paths(emissions, transitions, predecessor, score)
    _trace_paths(predecessor, path)
    return path, score


@I.kernel
def smith_waterman_score(
    query: I.In[I.i32, ("B", "M")],
    reference: I.In[I.i32, ("B", "N")],
    output: I.Out[I.i32, ("B",)],
):
    # Update one row in place. The old upper-left entry is carried by diagonal.
    width = reference.dim(1)
    for b in I.parallel(query.dim(0)):
        line = I.buffer((width + 1,), I.i32, init=0)
        best = I.cast(0, I.i32)
        for i in I.ordered(query.dim(1)):
            diagonal = I.cast(0, I.i32)
            left = I.cast(0, I.i32)
            for j in I.ordered(width):
                above = line[j + 1]
                delta = I.select(query[b, i] == reference[b, j], I.i32(2), I.i32(-1))
                match = diagonal + delta
                gap = I.maximum(above, left) - 1
                left = I.maximum(I.i32(0), I.maximum(match, gap))
                diagonal = above
                line[j + 1] = left
                best = I.maximum(best, left)
        output[b] = best
