"""Memory stages and shared views preserve the two reduction levels."""

import json

import intentdsl as I
import pytest

from compiler_profiles import profile, specialize
from examples.attention.backward import key_value_grad, output_inner_product, query_grad


def lower(target, paired, sm=120, tma=True):
    q, k = (2, 8, 1024, 64), (2, 2, 1024, 64)
    s = q[:-1]
    dims = [q, k, k, q, s, s] + ([k, k] if paired else [q]) + [None]
    cc, _ = specialize(target, output_inner_product, dims)
    kernel = key_value_grad if paired else query_grad
    ir = I.canonical_ir(kernel, dimensions=dict(B=2, HQ=8, HK=2, Q=1024, K=1024, D=64, V=64))
    cfg = profile(target, sm)
    cfg["exits"][target]["options"]["allow_tma"] = tma
    with cc.derive(cfg) as c:
        return json.loads(c.compile_runtime(ir, exit=target)[0])


@pytest.mark.parametrize("paired", [True, False])
@pytest.mark.parametrize("sm", [90, 120])
def test_ordered_group_boundary_is_independent_of_native_staging(paired, sm):
    triton = lower("triton", paired, sm)
    cutile = lower("cutile", paired, sm)
    indexed = lower("cutile", paired, sm, tma=False)
    assert "allow_tma=True" not in indexed["source"]
    assert "allow_tma=True" in cutile["source"] and "latency=4" in cutile["source"]
    assert "static_stride_dims=" in cutile["source"]
    assert cutile["grid"] == indexed["grid"]
    assert {x["native"]["num_worker_warps"] for x in cutile["rows"]} == {4, 8}
    assert {x["native"]["num_warps"] for x in triton["rows"]} == {4, 8}
    assert {x["native"]["num_stages"] for x in triton["rows"]} == {1, 2, 3}
    for src, dot in [(cutile["source"], "ct.mma("), (triton["source"], "tl.dot(")]:
        assert src.count(dot) == 3 + paired
        assert src.count(" in range(") == 1 + paired


@pytest.mark.parametrize("target", ["cutile", "triton"])
@pytest.mark.parametrize("paired", [True, False])
def test_gradient_panels_match_independent_causal_scores_for_all_rows(target, paired):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    rng = torch.Generator().manual_seed(167)

    def sample(*shape):
        return (torch.randn(shape, generator=rng) * .25).to("cuda", torch.float16)

    q, k = sample(2, 8, 192, 64), sample(2, 2, 128, 64)
    dy, v = sample(2, 8, 192, 32), sample(2, 2, 128, 32)
    scale = .125
    keys = k.double().repeat_interleave(4, dim=1)
    values = v.double().repeat_interleave(4, dim=1)
    masked = (q.double() @ keys.mT * scale).masked_fill(
        torch.arange(192, device="cuda")[:, None] < torch.arange(128, device="cuda"), -torch.inf
    )
    lse = masked.logsumexp(dim=3).float()
    probabilities = (masked - lse.double()[..., None]).exp()
    delta = sample(2, 8, 192).float()
    grad = (probabilities * (dy.double() @ values.mT - delta.double()[..., None])).half().double()
    if paired:
        key = ((grad.mT @ q.double()).reshape(2, 2, 4, 128, 64).sum(2) * scale).half()
        value = ((probabilities.half().double().mT @ dy.double()).reshape(2, 2, 4, 128, 32).sum(2)).half()
        expected = (key, value)
    else:
        expected = ((grad @ keys * scale).half(),)
    outputs = tuple(torch.empty_like(t) for t in expected)
    program = I.jit(key_value_grad if paired else query_grad, backend=target)
    call = program.prepare(q, k, v, dy, lse, delta, scale, outputs=outputs)
    for row in call.artifact.data["rows"]:
        for tensor in outputs:
            tensor.fill_(torch.nan)
        call.bind_row(row["id"]).execute()
        for actual, ref in zip(outputs, expected):
            torch.testing.assert_close(actual, ref, rtol=.01, atol=.001)
