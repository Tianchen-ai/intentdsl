"""Online attention with a per-head sink logit."""
import intentdsl as I
from .online import merge, summarize


@I.kernel
def online_sink_prefill(
    q: I.In[I.bf16, ("B", "HQ", "Q", "D")],
    k: I.In[I.bf16, ("B", "HK", "K", "D")],
    v: I.In[I.bf16, ("B", "HK", "K", "V")],
    sinks: I.In[I.bf16, ("HQ",)],
    out: I.Out[I.bf16, ("B", "HQ", "Q", "V")],
    scale: I.f32,
):
    """Merge one zero-valued key per query head into a causal K/V summary."""
    I.require(k.dim(1) > 0 and q.dim(1) % k.dim(1) == 0)
    group = q.dim(1) // k.dim(1)
    rows = I.indices(I.domain(0, q.dim(2)))
    keys = I.indices(I.domain(0, k.dim(2)))
    for b in I.parallel(q.dim(0)):
        for h in I.parallel(q.dim(1)):
            source = h // group
            zero = I.zeros((q.dim(2),), dtype=I.f32)
            empty = I.record(
                valid=I.full((q.dim(2),), False, dtype=I.bool),
                maximum=zero, denominator=zero,
                accumulator=I.zeros((q.dim(2), v.dim(3)), dtype=I.f32),
            )
            state = I.region_fold(
                (k[b, source, :, :], v[b, source, :, :], keys), axis=0,
                summarize=summarize, combine=merge, identity=empty, normalized=True,
                operands=(q[b, h, :, :], rows, scale),
            )
            sink = I.cast(sinks[h], I.f32) * I.LOG2E
            peak = I.select(state.valid, I.max_num(state.maximum, sink), sink)
            offset = I.select(state.valid, state.maximum, peak) - peak
            data_scale = I.select(
                state.valid, I.exp2(offset, approximate=True, flush_to_zero=True), 0.0,
            )
            sink_scale = I.exp2(sink - peak, approximate=True, flush_to_zero=True)
            mass = data_scale * state.denominator + sink_scale
            value = data_scale[:, None] * state.accumulator
            out[b, h, :, :] = I.cast(
                I.fdiv(value, mass[:, None], approximate=True, flush_to_zero=True),
                I.bf16,
            )
