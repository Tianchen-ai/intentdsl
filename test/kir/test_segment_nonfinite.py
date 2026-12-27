"""Distinguish an excluded member from a visible nonfinite score."""

import re
import os
import shutil

import pytest

import intentdsl as I
from examples.attention.statistics import attention_entropy, attention_power, attention_statistics
from rvv_support import require_backend
from test_segment_products import guarded_updates, segment_config, specialize


PROGRAMS = (attention_statistics, attention_entropy, attention_power)


@pytest.mark.parametrize("target", ["mojo", "triton", "cutile"])
def test_membership_is_not_a_finite_peak_assumption(target):
    torch = pytest.importorskip("torch")
    if target != "mojo" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if target == "mojo":
        if not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
            pytest.skip("requires Mojo")
    else:
        require_backend(target)
    device = "cpu" if target == "mojo" else "cuda"
    q = torch.ones(1, 2, 129, 64, device=device, dtype=torch.float16)
    k, v = torch.zeros_like(q), torch.ones_like(q)
    k[:, 0, :, 0] = -torch.inf
    f = I.jit(attention_power, backend=target)
    guarded = f(q, k, v, .125)
    included = f(q, k, v, .125, by_members=True)
    for x, y in zip(guarded, included, strict=True):
        assert torch.count_nonzero(x[:, 0]) == 0
        assert torch.isnan(y[:, 0]).all()
        torch.testing.assert_close(x[:, 1], y[:, 1])
    # Toggle the same prepared signature back to the original semantic choice.
    restored = f(q, k, v, .125, by_members=False)
    for x in restored:
        assert torch.count_nonzero(x[:, 0]) == 0


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("kernel", PROGRAMS)
def test_peak_validity_and_centered_terms_survive_joint_moments(target, kernel):
    shape = (1, 8, 96, 32)
    fields = 3 if kernel is attention_statistics else 1
    cc, ir = specialize(target, kernel, [shape] * 4 + [shape[:-1]] * fields + [None])
    with cc.derive(segment_config(target, "32x32")) as c:
        stage = c.compile(ir, exit=target, through="block@segments", text=True)
    assert b"block.joint_moment" in stage and b"block.prefix_split" in stage
    assert stage.count(b"arith.cmpf ogt") == 2
    assert guarded_updates(stage) == 2
    # The diagonal uses the same absolute membership predicate to zero
    # both the centered coordinate and the weight, independently of peak.
    masked = re.search(
        rb"(%\w+) = arith.select (%\w+), .*\n\s*(%\w+) = math.exp2 \1 .*\n"
        rb"(?:.*\n){0,4}?\s*(%\w+) = arith.select \2, \3, ", stage,
    )
    assert masked
    if kernel is not attention_power:
        assert b"block.translated_reductions = 1" in stage
        assert b"arith.mulf " + masked[4] + b", " + masked[1] + b" : " in stage


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("kernel", PROGRAMS)
@pytest.mark.parametrize("width,bounded,joint", [
    (32, False, False), (32, False, True), (32, True, True), (128, True, True),
])
def test_visible_nonfinite_and_absent_segments(target, kernel, width, bounded, joint):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    require_backend(target)
    if width == 128 and torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("the full 128x128 panel needs SM90 resources")
    end = 2 * width
    q = torch.zeros((1, 8, 3 * width, width), dtype=torch.float16, device="cuda")
    q[..., 0] = 1
    k = torch.zeros_like(q)
    v = torch.ones_like(q)
    k[:, 0, :, 0] = -torch.inf
    k[:, 1, width:end, 0] = -torch.inf
    k[:, 2, :width, 0] = torch.nan
    k[:, 3, width:end, 0] = torch.nan
    v[:, 4, end:] = torch.nan
    k[:, 5, :width, 0] = -torch.inf
    k[:, 6, :, 0] = torch.nan
    cfg = segment_config(target, f"{width}x{width}", **{"bound-segments": bounded, "joint-moment": joint})
    got = I.jit(kernel, backend=target, configuration=cfg)(q, k, v, 1.0)

    # Each finite member has score zero. Negative infinity contributes
    # zero mass but 0 * (-inf) poisons the moment, including across an
    # invalid segment whose authored merge coefficient is zero.
    row = torch.arange(1, 3 * width + 1, dtype=torch.float32, device=q.device)
    count = row.repeat(1, 8, 1)
    count[:, 0] = 0
    count[:, 1] -= (row - width).clamp(0, width)
    count[:, 5] = (row - width).clamp_min(0)
    count[:, 2] = torch.nan
    count[:, 3, width:] = torch.nan
    count[:, 6] = torch.nan
    y = torch.ones_like(q)
    y[:, 0] = 0
    y[:, 2, :width] = 0
    y[:, 2, width:] = torch.nan
    y[:, 3, width:] = torch.nan
    y[:, 4, end:] = torch.nan
    y[:, 5, :width] = 0
    y[:, 6] = 0
    entropy = count.log()
    entropy[:, 0] = torch.nan
    entropy[:, 1, width:] = torch.nan
    entropy[:, 5] = torch.nan
    pair = torch.where(count == 0, 0., 1. / count)
    refs = (entropy, pair, pair.square()) if kernel is attention_statistics else (
        entropy if kernel is attention_entropy else pair,
    )
    torch.testing.assert_close(got[0], y, equal_nan=True, rtol=0, atol=0)
    for actual, expected in zip(got[1:], refs, strict=True):
        torch.testing.assert_close(actual, expected, equal_nan=True, rtol=2.e-6, atol=2.e-6)
