"""Ordered prefixes of integer queue transitions.

Inputs have nonnegative initial levels and all intermediate additions fit
in i32. For bounded queues 0 <= initial <= capacity <= 2^30-1. The upper
identity must act on every admissible row, including the empty prefix.
"""
import intentdsl as I


@I.fn
def combine_moments(a, b):
    # The right suffix discards the incoming totals if it contains a reset.
    return I.record(open=a.open * b.open, first=b.open * a.first + b.first,
                    second=b.open * a.second + b.second)


@I.kernel
def segmented_moments(
    x: I.In[I.i32, ("B", "T")],
    keep: I.In[I.i32, ("B", "T")],
    sums: I.Out[I.i32, ("B", "T")],
    squares: I.Out[I.i32, ("B", "T")],
):
    """A zero bit resets before the sample. Prefix sums and squares fit i32."""
    for row in I.parallel(x.dim(0)):
        events = x[row, :]
        prefixes = I.scan(
            I.record(open=keep[row, :], first=events, second=events * events),
            axis=0, identity=I.record(open=I.i32(1), first=I.i32(0), second=I.i32(0)),
            combine=combine_moments,
        )
        sums[row, :] = prefixes.first
        squares[row, :] = prefixes.second


@I.fn
def append_transition(left, right):
    # A segment acts by q -> max(q + delta, floor).
    return I.record(delta=left.delta + right.delta,
                    floor=I.maximum(left.floor + right.delta, right.floor))


@I.kernel
def backlog(arrivals: I.In[I.i32, ("B", "T")], initial: I.In[I.i32, ("B",)],
            levels: I.Out[I.i32, ("B", "T")]):
    for row in I.parallel(arrivals.dim(0)):
        delta = arrivals[row, :]
        zero = I.i32(0)
        prefix = I.scan(I.record(delta=delta, floor=I.maximum(delta, zero)), axis=0,
                        identity=I.record(delta=zero, floor=zero), combine=append_transition)
        levels[row, :] = I.maximum(initial[row] + prefix.delta, prefix.floor)


@I.fn
def compose_interval(left, right):
    # Clipping both translated endpoints is necessary after overflow.
    return I.record(
        delta=left.delta + right.delta,
        lower=I.minimum(I.maximum(left.lower + right.delta, right.lower), right.upper),
        upper=I.minimum(I.maximum(left.upper + right.delta, right.lower), right.upper),
    )


@I.kernel
def bounded_queue(arrivals: I.In[I.i32, ("B", "T")], initial: I.In[I.i32, ("B",)],
                  capacity: I.In[I.i32, ("B",)], levels: I.Out[I.i32, ("B", "T")]):
    for row in I.parallel(arrivals.dim(0)):
        delta = arrivals[row, :]
        zero, upper = I.i32(0), I.i32(1073741823)
        cap = capacity[row]
        event = I.record(delta=delta, lower=I.minimum(I.maximum(delta, zero), cap),
                         upper=I.minimum(I.maximum(delta + upper, zero), cap))
        empty = I.record(delta=zero, lower=zero, upper=upper)
        prefix = I.scan(event, axis=0, identity=empty, combine=compose_interval)
        levels[row, :] = I.minimum(I.maximum(initial[row] + prefix.delta, prefix.lower), prefix.upper)


@I.fn
def append_streams(a, b):
    return I.record(
        da=a.da + b.da, fa=I.maximum(a.fa + b.da, b.fa),
        db=a.db + b.db, fb=I.maximum(a.fb + b.db, b.fb),
        dc=a.dc + b.dc, fc=I.maximum(a.fc + b.dc, b.fc),
    )


@I.kernel
def parallel_queues(arrivals: I.In[I.i32, ("B", "T")],
                    initial: I.In[I.i32, ("B",)],
                    first: I.Out[I.i32, ("B", "T")],
                    second: I.Out[I.i32, ("B", "T")],
                    third: I.Out[I.i32, ("B", "T")]):
    """Publish three queues driven by one event stream and different service rates."""
    for row in I.parallel(arrivals.dim(0)):
        a = arrivals[row, :]
        b, c = a - I.i32(2), I.i32(1) - a
        z = I.i32(0)
        event = I.record(da=a, fa=I.maximum(a, z), db=b, fb=I.maximum(b, z), dc=c, fc=I.maximum(c, z))
        empty = I.record(da=z, fa=z, db=z, fb=z, dc=z, fc=z)
        prefix = I.scan(event, axis=0, combine=append_streams, identity=empty)
        start = initial[row]
        first[row, :] = I.maximum(prefix.da + start, prefix.fa)
        second[row, :] = I.maximum(prefix.db + start + I.i32(5), prefix.fb)
        third[row, :] = I.maximum(prefix.dc + start + I.i32(11), prefix.fc)
