"""Independent score projections inside a normalized region fold."""
import math
import os
import shutil

import pytest

import intentdsl as I
from examples.attention.online import online_latent_decode
from test_segmented_programs import specialize


def specialize_fold(n=256):
    return specialize("mojo", online_latent_decode, [
        (2, 8, 32), (2, 8, 16), (2, n, 32), (2, n, 16), (2, 8, 32), None])


def config(join, width=64):
    return {"nodes": {"cpu": {"optimizations": {
        "levels/execution/cpu::join-projected-moments": join}}},
        "exits": {"mojo": {"options": {"segment_width": width}}}}


@pytest.mark.parametrize("joint", [False, True])
def test_score_projections_reuse_the_payload_and_honor_cut(joint):
    base, src = specialize_fold()
    with base.derive(config(joint)) as cc:
        ir = cc.compile(src, exit="mojo", through="cpu@panels", text=True)
        assert b"cpu.segment_terms = 2" in ir
        assert b"cpu.score_panel = array<i64: 8, 64>" in ir
        assert ir.count(b"memref.load %arg2[") == 1
        assert ir.count(b'"cpu.panel_matmul"') == 3
        assert ir.count(b"accumulate = true") == int(joint)
        assert b"k = 32" in ir and b"k = 16" in ir
        vectors = cc.compile(src, exit="mojo", through="cpu@vectorized", text=True)
        assert vectors.count(b"cpu.register_transpose") == 2
        assert b"cpu.transpose_columns" not in vectors
        cc.compile(src, exit="mojo")


@pytest.mark.parametrize("reason", ["nonmember", "alias", "stride", "strict", "uneven", "override"])
def test_requires_complete_aligned_membership(reason):
    base, src = specialize_fold(250 if reason == "uneven" else 256)
    cfg = config(True, 48 if reason == "override" else 64)
    if reason == "nonmember":
        before, marker, rest = src.partition(b'"kir.region_fold"')
        changed = rest.replace(b"value = true", b"value = false", 1)
        assert changed != rest
        src = before + marker + changed
    if reason == "strict":
        src = src.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
    if reason in ("alias", "stride"):
        args = base.configuration["exits"]["mojo"]["options"]["arguments"]
        if reason == "alias":
            args[4]["alias_group"] = args[2]["alias_group"]
        else:
            args[3]["strides"][0] += 1
        cfg["exits"]["mojo"]["options"]["arguments"] = args
    with base.derive(cfg) as cc:
        ir = cc.compile(src, exit="mojo", through="cpu@panels", text=True)
        assert b"cpu.segment_terms" not in ir


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("joined", [False, True])
def test_change_of_origin_separate_rounding_and_nonfinite_lane(joined):
    torch = pytest.importorskip("torch")
    q = torch.ones((2, 8, 32), dtype=torch.float16)
    qr = torch.ones((2, 8, 16), dtype=torch.float16)
    q[:, :, 2:] = 0
    qr[:, :, 1:] = 0
    qr[:, 1::2, 0] = -1
    rng = torch.Generator().manual_seed(123)
    k = torch.randint(-2, 3, (2, 256, 32), generator=rng).half()
    kr = torch.zeros((2, 256, 16), dtype=k.dtype)
    kr[:, :, 0] = torch.tensor([2, 7, -2, 5]).repeat_interleave(64)
    k[0, 65, 3] = torch.nan
    # q[3] is zero, but 0 * NaN is observable in the score as well.
    got = I.jit(online_latent_decode, backend="mojo", configuration=config(joined))(
        q, qr, k, kr, math.log(2))
    assert got[0].isnan().all()
    score = q[1].float() @ k[1].float().T + qr[1].float() @ kr[1].float().T
    peak = mass = acc = None
    for dots, block in zip(score.split(64, -1), k[1].float().split(64)):
        local = dots.amax(-1, keepdim=True)
        merged = local if peak is None else torch.maximum(peak, local)
        base = merged if joined else local
        prob = (dots - base).exp2()
        new_mass = prob.sum(-1, keepdim=True)
        new_acc = prob.half().float() @ block
        if peak is None:
            mass, acc = new_mass, new_acc
        else:
            a, b = (peak - merged).exp2(), (base - merged).exp2()
            mass, acc = a * mass + b * new_mass, a * acc + b * new_acc
        peak = merged
    torch.testing.assert_close(got[1], (acc / mass).half(), atol=0, rtol=0)
