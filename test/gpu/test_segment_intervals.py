"""Parallel complete intervals preserve the original ordered record combine."""
import json

import intentdsl as I
import pytest

from compiler_profiles import profile, segment_config, specialize
from examples import online_latent_decode
from examples.attention.statistics import _power_merge


@I.fn
def weights(key, payload, query, scale):
    score = I.matmul(query, key, transpose_rhs=True, acc=I.f32) * (scale * I.LOG2E)
    member = I.full(score.shape, True, dtype=I.bool)
    valid = I.any(member, axis=1)
    masked = I.select(member, score, -I.inf)
    maximum = I.reduce(masked, axis=1, combine=I.max_num, init=-I.inf)
    peak = I.select(valid, maximum, 0.0)
    p = I.select(member, I.exp2(masked - peak[:, None], approximate=True, flush_to_zero=True), 0.0)
    weighted = I.matmul(I.cast(p, I.f16), payload, acc=I.f32)
    return I.record(peak=peak, valid=valid, mass=I.sum(p, axis=1), second=I.sum(p * p, axis=1),
                    numerator=I.select(valid[:, None], weighted, 0.0))


@I.kernel
def weighted_outputs(
    q: I.In[I.f16, ("B", "H", "D")],
    k: I.In[I.f16, ("B", "N", "D")],
    v: I.In[I.f16, ("B", "N", "V")],
    y: I.Out[I.f16, ("B", "H", "V")],
    power: I.Out[I.f32, ("B", "H")],
    scale: I.f32,
):
    for b in I.parallel(q.dim(0)):
        zero = I.zeros((q.dim(1),), dtype=I.f32)
        empty = I.record(peak=zero, valid=I.full((q.dim(1),), False, dtype=I.bool),
                         mass=zero, second=zero,
                         numerator=I.zeros((q.dim(1), v.dim(2)), dtype=I.f32))
        rec = I.region_fold((k[b, :, :], v[b, :, :]), axis=0, summarize=weights,
                            combine=_power_merge, identity=empty, normalized=True,
                            operands=(q[b, :, :], scale))
        d = I.select(rec.valid, rec.mass, 1.0)
        y[b, :, :] = I.cast(rec.numerator / d[:, None], I.f16)
        power[b, :] = rec.second / (d * d)


def lower(target, sm, *, n=8192, workers=None, cache=50 << 20, enabled=True, extra=False):
    dims = [(8, 64, 512), (8, 64, 64), (8, n, 512), (8, n, 64), (8, 64, 512), None]
    if extra:
        dims = [(4, 64, 64), (4, n, 64), (4, n, 128), (4, 64, 128), (4, 64), None]
    cc, ir = specialize(target, weighted_outputs if extra else online_latent_decode, dims)
    cfg = profile(target, sm)
    cfg["nodes"] = segment_config(target, "16x64" if extra else None,
                                   **{"parallel-segments": enabled})["nodes"]
    opts = cfg["exits"][target]["options"]
    opts["l2_cache_bytes"] = cache
    if workers is not None:
        opts["sm_count"] = workers
    with cc.derive(cfg) as c:
        blob, report = c.compile(ir, exit=target, explain=True)
    selected, = [e["details"] for e in report["events"]
                 if e["action"] == "candidate" and e["details"]["selected"]]
    return json.loads(blob), selected


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("sm", [90, 120])
def test_physical_grid_and_exchange_match_resource_decision(target, sm):
    pkg, choice = lower(target, sm)
    rows, span = map(int, choice["candidate"].split("x"))
    assert span == (64 if sm == 90 else 32)
    plan = pkg["pre_stage"]
    blocks, parts, z = plan["grid"]
    assert z == 1 and blocks * rows == 512 and parts > 1
    assert pkg["grid"][0] * pkg["rows"][0]["rows"] == 512
    assert plan["workspace"] == {"dtype": "f32", "shape": [512 * parts * 515]}
    terms = {k: v["value"] for k, v in choice["terms"].items()}
    assert terms["partial_blocks"] == blocks * parts
    assert terms["merge_blocks"] == pkg["grid"][0]
    assert terms["workspace"] == plan["workspace"]["shape"][0] * 4
    assert terms["extra_traffic"] > 2 * terms["workspace"]
    assert 0 < terms["shared_member_bytes"] < terms["bytes"]
    head, tail = pkg["source"].split("def kernel(")
    assert "def segment_partials(" in head and " in range(1," in tail
    product = "ct.mma(" if target == "cutile" else "tl.dot("
    assert head.count(product) == 3 and product not in tail
    assert "ct.gather(" not in pkg["source"] and "ct.scatter(" not in pkg["source"]


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("kw", [dict(n=8191), dict(n=256), dict(workers=8),
                                dict(cache=0), dict(cache=65536), dict(enabled=False)])
def test_no_auxiliary_launch_without_full_intervals_or_resources(target, kw):
    pkg, choice = lower(target, 90, **kw)
    assert "pre_stage" not in pkg and "intervals" not in choice["terms"]


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_higher_moment_and_independent_payload(target):
    pkg, _ = lower(target, 90, extra=True)
    plan = pkg["pre_stage"]
    assert plan["workspace"]["shape"] == [4 * 64 * plan["grid"][1] * (128 + 4)]


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_interval_exchange_matches_both_outputs_on_device(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    if torch.cuda.get_device_capability()[0] not in (9, 12):
        pytest.skip("requires a target with interval launches")
    rng = torch.Generator().manual_seed(311)

    def sample(*dims):
        return torch.randn(dims, generator=rng).to("cuda", torch.float16)

    q, k, v = sample(4, 64, 64), sample(4, 8192, 64), sample(4, 8192, 128)
    y, power = torch.empty_like(v[:, :64]).contiguous(), torch.empty((4, 64), device="cuda")
    op = I.jit(weighted_outputs, backend=target, configuration=segment_config(target, "16x64"))
    prepared = op.prepare(q, k, v, .125, outputs=(y, power))
    for _ in range(2):
        prepared.execute()
        p = ((q.double() @ k.double().mT) * .125).softmax(-1)
        torch.testing.assert_close(y.double(), p @ v.double(), rtol=.004, atol=.0005)
        torch.testing.assert_close(power.double(), (p * p).sum(-1), rtol=2e-5, atol=1e-8)
        k[:, :2048].mul_(-1)
    assert [rid for rid, *_ in prepared.native_images()][0] == "pre_stage"
    # Reuse the same bound storage after changing the inputs. A replay
    # that captures just the merge would read stale producer output.
    v.neg_()
    replay = prepared.sequence_launch()
    assert replay is not None
    prepared.sequence_replay((replay,), (q, k, v, y, power))()
    p = ((q.double() @ k.double().mT) * .125).softmax(-1)
    torch.testing.assert_close(y.double(), p @ v.double(), rtol=.004, atol=.0005)
    torch.testing.assert_close(power.double(), (p * p).sum(-1), rtol=2e-5, atol=1e-8)
