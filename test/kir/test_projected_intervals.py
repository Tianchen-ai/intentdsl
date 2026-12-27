"""Clipping, shifted panels and score lifetime with a nontrailing sequence axis."""
import json
import math

import pytest

import intentdsl as I
from compiler_profiles import profile, specialize
from examples.attention.context import sink_partials


def compile_interval(target, n, sm=90, *, span=256, cache_bytes=50 << 20, **options):
    parts = math.ceil(n / span)
    q = (32, 32, 128)
    kv = (32, n, 8, 128)
    args = [q, kv, kv, (32,), (1,), (32, 32, parts), (32, 32, parts, 128), None]
    compiler, _ = specialize(target, sink_partials, args)
    cfg = profile(target, sm)
    cfg["exits"][target]["options"].update(registers=65536, l2_cache_bytes=cache_bytes, **options)
    return compiler.derive(cfg), I.canonical_ir(sink_partials, span=span)


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("sm", [90, 120])
def test_complete_intervals_share_the_pre_normalization_product(target, sm):
    compiler, ir = compile_interval(target, 8192, sm)
    with compiler as c:
        realized = c.compile(ir, exit=target, through="block@realized", text=True)
        assert realized.count(b"block.shifted_token_axis = 1") == 3
        normalized = c.compile(ir, exit=target, through="block@normalized", text=True)
        assert b"block.retain_dense_scores" in normalized
        module, info = c.compile(ir, exit=target, explain=True)
        src = json.loads(module)["source"]
        selected, = (r["details"] for r in info["events"] if r["action"] == "candidate"
                      and r["details"].get("selected") and r["details"]["candidate"].startswith("pair-"))
        terms = selected["terms"]
        assert terms["retained_score_words"]["value"] == 16 * 256
        assert terms["shared_panel_read_bytes"]["value"] == 2 * 32 * 8192 * 8 * 128 * 2
        width = int(normalized.split(b"block.token_span = ")[1].split()[0])
        if sm == 90:
            assert width == 256
        assert src.count("tl.dot(" if target == "triton" else "ct.mma(") == 2 * (256 // width)
        if target == "cutile":
            assert src.count("ct.load(v1,") == src.count("ct.load(v2,") == 256 // width
            assert f"shape=(1,{width},1,128)" in src
        elif sm == 90:
            data = json.loads(module)
            assert sorted(d["slot"] for d in data["host_descriptors"]) == [1, 2]
            assert all(d["block_shape"] == [1, width, 1, 128] for d in data["host_descriptors"])
            assert src.count(".load([") == 2
            assert {r["native"]["num_stages"] for r in data["rows"]} == {1}
            assert {r["native"]["num_warps"] for r in data["rows"]} == {4, 8}
        elif width == 256:
            assert src.count("cache_modifier='.cg'") == 2
        corrupted = realized.replace(b"block.shifted_token_axis = 1", b"block.shifted_token_axis = 2", 1)
        with pytest.raises(I.CompilationError):
            c.compile(corrupted, exit=target, after="block@realized")


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("n", [8191, 8193])
def test_last_owner_does_not_inherit_the_nominal_span(target, n):
    compiler, ir = compile_interval(target, n)
    with compiler as c:
        normalized = c.compile(ir, exit=target, through="block@normalized", text=True)
        assert b"block.retain_dense_scores" not in normalized
        assert b"block.shifted_token_axis" not in normalized
        assert b"arith.select" in normalized


@pytest.mark.parametrize("options", [
    dict(host_descriptors=False), dict(allow_tma=False), dict(matrix_descriptors=False),
    dict(dynamic_shared_per_block=101376),
])
def test_direct_stream_survives_when_descriptors_do_not_fit(options):
    compiler, ir = compile_interval("triton", 8192, **options)
    with compiler as c:
        data = json.loads(c.compile(ir, exit="triton"))
        assert "host_descriptors" not in data
        src = data["source"]
        assert ".load([" not in src
        parts = 2 if "dynamic_shared_per_block" in options else 1
        assert src.count("tl.load(v1+") == src.count("tl.load(v2+") == parts
        assert src.count("tl.dot(") == 2 * parts
        if parts == 1:
            assert src.count("cache_modifier='.cg'") == 2


def test_descriptor_budget_is_checked_again_on_resume():
    compiler, ir = compile_interval("triton", 8192)
    with compiler as c:
        code = c.compile(ir, exit="triton", through="triton@callable", text=True)
        assert code.count(b'"triton_src.desc_read"') == 2
        # The segment start is already a scalar, even for a shifted
        # interval. No collective over all members should materialize it.
        assert not any(b"tile_reduce" in line and b"tensor<256xi64>" in line
                       for line in code.splitlines())
    smaller, _ = compile_interval("triton", 8192, dynamic_shared_per_block=101376)
    with smaller as c, pytest.raises(I.CompilationError):
        c.compile(code, exit="triton", after="triton@callable")


def test_stream_load_cannot_also_request_eviction():
    compiler, ir = compile_interval("triton", 8192, host_descriptors=False)
    with compiler as c:
        code = c.compile(ir, exit="triton", through="triton@callable", text=True)
        assert code.count(b"triton_src.stream_input") == 2
        both = code.replace(b"triton_src.stream_input",
                            b'eviction_policy = "evict_first", triton_src.stream_input', 1)
        with pytest.raises(I.CompilationError, match="eviction policy"):
            c.compile(both, exit="triton", after="triton@callable")


def test_a_small_whole_view_does_not_bypass_the_cache():
    compiler, ir = compile_interval("triton", 512)
    with compiler as c:
        assert "cache_modifier='.cg'" not in json.loads(c.compile(ir, exit="triton"))["source"]


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("tokens", [512, 513])
def test_shifted_axis_with_a_dynamic_mask_and_a_singleton_tail(target, tokens):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    rng = torch.Generator().manual_seed(811)

    def inputs(*shape):
        return (torch.randn(*shape, generator=rng) * .25).bfloat16().cuda()

    q, k, v = inputs(2, 8, 128), inputs(2, tokens, 2, 128), inputs(2, tokens, 2, 128)
    sinks = inputs(8)
    parts = math.ceil(tokens / 256)
    run = I.jit(sink_partials, backend=target)
    for last in (0, 135, tokens - 1):
        logs = torch.empty((2, 8, parts), dtype=torch.float32, device=q.device)
        out = torch.empty((2, 8, parts, 128), dtype=q.dtype, device=q.device)
        bound = torch.tensor([last], dtype=torch.int32, device=q.device)
        run(q, k, v, sinks, bound, .125, 256, outputs=(logs, out))
        for split in range(parts):
            lo, hi = split * 256, min(tokens, (split + 1) * 256)
            rows = k[:, lo:hi].transpose(1, 2).repeat_interleave(4, dim=1)
            values = v[:, lo:hi].transpose(1, 2).repeat_interleave(4, dim=1)
            scores = torch.einsum("bhd,bhnd->bhn", q.double(), rows.double()) * .125
            scores.masked_fill_(torch.arange(lo, hi, device=q.device) > last, -torch.inf)
            bias = sinks.double().expand(2, 8) if not split else torch.full_like(scores[..., 0], -torch.inf)
            joined = torch.cat((scores, bias[..., None]), dim=-1)
            ref = torch.logsumexp(joined, -1) / math.log(2.)
            weights = joined.softmax(-1)[..., :-1].nan_to_num()
            expected = torch.einsum("bhn,bhnd->bhd", weights, values.double())
            torch.testing.assert_close(logs[:, :, split], ref.float(), atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(out[:, :, split].float(), expected.float(), atol=.003, rtol=.01)
