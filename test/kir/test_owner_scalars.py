"""Uniform scalar captures in tiled matrix reductions."""

import json
import pytest

import intentdsl as I
from examples.attention.online import merge, summarize
from examples.attention.sink import online_sink_prefill
from test_interval_folds import profile
from test_segmented_programs import specialize


@I.kernel
def per_batch_gain(
    q: I.In[I.bf16, ("B", "H", "Q", "D")],
    k: I.In[I.bf16, ("B", "H", "K", "D")],
    v: I.In[I.bf16, ("B", "H", "K", "V")],
    gain: I.In[I.f32, ("B",)],
    y: I.Out[I.bf16, ("B", "H", "Q", "V")],
):
    rows = I.indices(I.domain(0, q.dim(2)))
    keys = I.indices(I.domain(0, k.dim(2)))
    for b in I.parallel(q.dim(0)):
        for h in I.parallel(q.dim(1)):
            zero = I.zeros((q.dim(2),), dtype=I.f32)
            empty = I.record(
                valid=I.full((q.dim(2),), False, dtype=I.bool),
                maximum=zero, denominator=zero,
                accumulator=I.zeros((q.dim(2), v.dim(3)), dtype=I.f32),
            )
            state = I.region_fold(
                (k[b, h, :, :], v[b, h, :, :], keys), axis=0,
                summarize=summarize, combine=merge, identity=empty, normalized=True,
                operands=(q[b, h, :, :], rows, gain[b]),
            )
            mass = I.select(state.valid, state.denominator, 1.0)
            y[b, h, :, :] = I.cast(state.accumulator / mass[:, None], I.bf16)


def shapes(sink=True):
    b, h, kv, n, m, d, v = 2, 6, 2 if sink else 6, 137, 139, 64, 32
    return [(b, h, n, d), (b, kv, m, d), (b, kv, m, v), (h if sink else b,),
            (b, h, n, v)] + ([None] if sink else [])


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("sm", [90, 120])
@pytest.mark.parametrize("sink", [False, True])
def test_scalar_is_uniform_across_segments(target, sm, sink):
    kernel = online_sink_prefill if sink else per_batch_gain
    cc, ir = specialize(target, kernel, shapes(sink))
    with cc.derive(profile(target, sm)) as c:
        stage = c.compile(ir, exit=target, through="block@segments", text=True)
        source = json.loads(c.compile_runtime(ir, exit=target)[0])["source"]
    assert b"block.joint_moment" in stage
    assert source.count(".dot(" if target == "triton" else ".mma(") >= 2
    access = "tl.load(v3+" if target == "triton" else "ct.gather(v3,"
    assert source.count(access) == 1
    # Scalar epilogues never convert matrix panels to element-wise gathers.
    if target == "cutile":
        assert source.count("ct.gather(") == 1
        assert "ct.scatter(" not in source and "ct.store(" in source


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("reason", [
    "alias", "unknown", "unproved_stride", "wrong_extent", "wrong_index", "strict",
])
def test_scalar_capture_proof_is_required(target, reason):
    cc, ir = specialize(target, online_sink_prefill, shapes())
    cfg = profile(target)
    args = cc.configuration["exits"][target]["options"]["arguments"]
    options = cfg["exits"][target]["options"]
    if reason == "alias":
        args[3]["alias_group"] = args[4]["alias_group"]
    elif reason == "unknown":
        args[3]["alias_group"] = -1
    elif reason == "unproved_stride":
        args[3]["strides"][0] = -1
    elif reason == "wrong_extent":
        args[3]["shape"][0] -= 1
    elif reason == "wrong_index":
        # Change the scalar index normalizer to select h + H for h == 0.
        prefix, layout, suffix = ir.partition(b'layout = "i"')
        before, marker, tail = prefix.rpartition(b'opcode = "lt"')
        assert marker and layout
        ir = before + b'opcode = "le"' + tail + layout + suffix
    else:
        options["fpmath_mode"] = "strict"
    options["arguments"] = args
    with cc.derive(cfg) as c:
        stage = c.compile(ir, exit=target, through="block@segments", text=True)
    assert b"block.joint_moment" not in stage


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("sink", [False, True])
def test_scalar_capture_tail_and_owner_axes(target, sink):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile" if target == "cutile" else "triton")
    dims = shapes(sink)
    rng = torch.Generator().manual_seed(608)
    q, k, v = [(torch.randn(s, generator=rng) * .5).to("cuda", torch.bfloat16)
               for s in dims[:3]]
    scale = .125
    if sink:
        bias = torch.tensor([-9., 0., 1., 2., 5., 9.], dtype=q.dtype, device="cuda")
        args = (q, k, v, bias, scale)
        k, v = (x.repeat_interleave(3, dim=1) for x in (k, v))
    else:
        gains = torch.tensor([.125, -.25], device="cuda")
        args = (q, k, v, gains)
        scale = gains[:, None, None, None].double()
    scores = q.double() @ k.double().mT * scale
    scores.masked_fill_(torch.ones_like(scores, dtype=torch.bool).triu(1), -torch.inf)
    if sink:
        extra = bias[None, :, None, None].double().expand(*scores.shape[:-1], 1)
        scores = torch.cat([scores, extra], dim=-1)
    expected = scores.softmax(-1)[..., :v.size(2)] @ v.double()
    y = torch.full(dims[4], torch.nan, device="cuda", dtype=q.dtype)
    kernel = I.jit(online_sink_prefill if sink else per_batch_gain, backend=target)
    kernel.prepare(*args, outputs=(y,)).execute()
    torch.testing.assert_close(y, expected.to(y.dtype), atol=.005, rtol=.02)
