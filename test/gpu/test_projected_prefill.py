"""Independent score and value operands in a causal member traversal."""

import json

import intentdsl as I
import pytest

from compiler_profiles import profile, segment_config, specialize
from examples import online_latent_prefill
from examples.attention.online import summarize, merge


@I.kernel
def fixed_key_bank(
    q: I.In[I.f16, ("B", "H", "Q", "D")],
    k: I.In[I.f16, ("B", "G", "S", "D")],
    v: I.In[I.f16, ("B", "H", "S", "D")],
    y: I.Out[I.f16, ("B", "H", "Q", "D")],
    scale: I.f32,
):
    cols = I.indices(I.domain(0, k.dim(2)))
    rows = I.indices(I.domain(0, q.dim(2)))
    for b in I.parallel(q.dim(0)):
        for h in I.parallel(q.dim(1)):
            zero = I.zeros((q.dim(2),), dtype=I.f32)
            empty = I.record(
                valid=I.full((q.dim(2),), False, dtype=I.bool),
                maximum=zero, denominator=zero,
                accumulator=I.zeros((q.dim(2), v.dim(3)), dtype=I.f32),
            )
            state = I.region_fold(
                (k[b, 0, :, :], v[b, h, :, :], cols), axis=0,
                summarize=summarize, combine=merge, identity=empty, normalized=True,
                operands=(q[b, h, :, :], rows, scale),
            )
            mass = I.select(state.valid, state.denominator, 1.0)
            y[b, h, :, :] = I.cast(state.accumulator / mass[:, None], I.f16)


@pytest.mark.parametrize("target", ["cutile", "triton"])
def test_singleton_read_is_distinct_from_constant_index_into_larger_bank(target):
    q = (2, 6, 257, 64)
    v = (2, 6, 195, 64)
    for keys in (1, 2):
        dims = [q, (2, keys, 195, 64), v, q, None]
        cc, ir = specialize(target, fixed_key_bank, dims)
        _, report = cc.compile(ir, exit=target, explain=True)
        paired = any(d["family"].endswith("::segment-partition") for d in report["decisions"])
        assert paired == (keys == 1)


def render(target, sm=90, *, fixed=None, pitch=64, tile=None):
    q, k = (1, 128, 2048, 128), (1, 1, 2048, 128)
    dims = [q, q[:-1] + (64,), k, k[:-1] + (64,), k, q, None]
    cc, ir = specialize(target, online_latent_prefill, dims)
    cfg = profile(target, sm)
    if tile:
        cfg["nodes"] = segment_config(target, tile)["nodes"]
    opts = cfg["exits"][target]["options"]
    args = cc.configuration["exits"][target]["options"]["arguments"]
    args[3]["strides"] = [2048 * pitch, 2048 * pitch, pitch, 1]
    opts["arguments"] = args
    if fixed is not None:
        opts["fixed_segment_views"] = fixed
    with cc.derive(cfg) as c:
        source, explanation = c.compile(ir, exit=target, explain=True)
    selected, = [e["details"] for e in explanation["events"]
                 if e["action"] == "candidate" and e["details"]["selected"]]
    return json.loads(source), selected


@pytest.mark.parametrize("target", ["cutile", "triton"])
@pytest.mark.parametrize("sm", [90, 120])
def test_two_logit_projections_and_a_disjoint_value_panel(target, sm):
    native, selected = render(target, sm)
    src = native["source"]
    assert "pre_stage" not in native
    assert src.count("ct.mma(" if target == "cutile" else "tl.dot(") == 6
    assert src.count(" in range(") == 2
    assert "ct.gather(" not in src and "ct.scatter(" not in src
    m, n = map(int, selected["candidate"].split("x"))
    terms = {k: v["value"] for k, v in selected["terms"].items()}
    assert terms["operand_panels"] == 2 * (m * 192 + n * 320)
    assert terms["peak_live"] == max(terms["score_live"], terms["normalize_live"],
                                     terms["accumulate_live"])
    if sm == 90:
        assert (m, n) == (128, 64)
        assert terms["score_live"] == m * (128 + 3) + n * 192 // 2 + m * n * 3


def test_multiple_projection_pitch_and_explicit_view_controls():
    assert "static_stride_dims=" in render("cutile")[0]["source"]
    assert "static_stride_dims=" not in render("cutile", fixed=False)[0]["source"]
    assert "static_stride_dims=" not in render("cutile", pitch=65)[0]["source"]


@pytest.mark.parametrize("target", ["cutile", "triton"])
@pytest.mark.parametrize("heads", [1, 2])
def test_grouped_content_and_shared_angle_use_independent_head_coordinates(target, heads):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    rng = torch.Generator().manual_seed(147)

    def sample(*dims):
        return (torch.randn(dims, generator=rng) * 0.25).to("cuda", torch.float16)

    q, qr = sample(2, 6, 97, 64), sample(2, 6, 97, 32)
    k, kr, v = sample(2, heads, 131, 64), sample(2, 1, 131, 32), sample(2, heads, 131, 16)
    out = torch.empty((2, 6, 97, 16), device="cuda", dtype=torch.float16)
    call = I.jit(online_latent_prefill, backend=target, configuration=segment_config(target, "64x32"))
    call.prepare(q, qr, k, kr, v, .25, outputs=(out,)).execute()
    cols = torch.arange(131, device="cuda")
    rows = torch.arange(97, device="cuda")
    score = (q.double() @ k.double().repeat_interleave(6 // heads, dim=1).mT +
             qr.double() @ kr.double().mT) * .25
    p = score.masked_fill(rows[:, None] < cols[None, :], -float("inf")).softmax(-1)
    expected = p @ v.double().repeat_interleave(6 // heads, dim=1)
    torch.testing.assert_close(out.double(), expected, rtol=.004, atol=.001)
