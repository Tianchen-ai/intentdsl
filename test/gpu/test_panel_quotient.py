"""Row-shared division on fully materialized member reductions."""
from dataclasses import replace
import json

import pytest

import intentdsl as I
from compiler_profiles import profile, segment_config, specialize
from examples import attention_statistics, interval_mass


def panel(target, fn, fields, *, sm=90, enabled=True, strict=False):
    dims = (1, 8, 1024, 64)
    shapes = [dims] * 4 + [dims[:-1]] * fields + [None] * (3 if fields == 4 else 1)
    cc, _ = specialize(target, fn, shapes)
    ir = I.canonical_ir(fn, by_members=True)
    options = profile(target, sm)
    options["exits"][target]["options"].update(
        registers=65536, wide_broadcast_division=enabled)
    if strict:
        options["exits"][target]["options"]["fpmath_mode"] = "strict"
    with cc.derive(options) as driver:
        program = json.loads(driver.compile(ir, exit=target))
        stage = driver.compile(ir, exit=target, through="block@segments", text=True)
    return stage, program["source"]


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("fn,fields", [(attention_statistics, 3), (interval_mass, 4)])
def test_publication_keeps_rn32_and_does_not_rewrite_scalar_statistics(target, fn, fields):
    stage, source = panel(target, fn, fields)
    divisions = [line for line in stage.splitlines() if b"arith.divf " in line]
    assert sum(b"xf64>" in line for line in divisions) == 1
    assert sum(b"xf32>" in line for line in divisions) == fields
    assert any(b"xf64> to tensor<" in line and b"xf32>" in line
               for line in stage.splitlines() if b"arith.truncf " in line)
    if target == "triton":
        assert source.count("libdevice.div_rn(") == 1
    else:
        assert "ct.float64" in source and "ct.RoundingMode.RN" in source
    for config in (dict(sm=120), dict(enabled=False), dict(strict=True)):
        stage, _ = panel(target, fn, fields, **config)
        assert b"xf64>" not in stage


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("dtype", [b"f32", b"bf16"])
def test_f32_subnormal_ties_require_the_original_quotient(target, dtype):
    src = attention_statistics.source
    modified = src.replace(b"out: I.Out[I.f16,", b"out: I.Out[I." + dtype + b",")
    modified = modified.replace(b"/ z[:, None], I.f16)", b"/ z[:, None], I." + dtype + b")")
    assert modified != src
    stage, _ = panel(target, replace(attention_statistics, source=modified), 3)
    assert b"xf64>" not in stage
    assert any(b"xf32>" in line and line.count(b"x") >= 2
               for line in stage.splitlines() if b"arith.divf " in line)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_same_launch_preserves_statistics_and_output_on_device(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("requires SM90")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    rng = torch.Generator().manual_seed(71)
    q, k, v = [torch.randn((1, 2, 513, 64), dtype=torch.float16, generator=rng)
               for _ in range(3)]
    # All visible keys tie in one head. Hit narrow-output midpoints, signs
    # of zero, tiny magnitudes, and invalid payloads in the partial tile.
    q[:, 0] = 0
    v[:, 0, :, :8] = torch.tensor([0., -0., 2.**-24, -2.**-24, 65504., -65504., 1., -1.])
    v[0, 0, 512, 8:11] = torch.tensor([torch.nan, torch.inf, -torch.inf])
    inputs = tuple(t.cuda() for t in (q, k, v))

    def run(enabled):
        cfg = segment_config(target, "64x64")
        cfg["exits"][target]["options"]["wide_broadcast_division"] = enabled
        bound = I.jit(attention_statistics, backend=target, configuration=cfg,
                      tuning=False).prepare(*inputs, .125, True)
        assert ("float64" in bound.artifact.data["source"]) == enabled
        bound.execute()
        return bound.result()

    for a, b in zip(run(False), run(True), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)
        integer = torch.int16 if a.dtype == torch.float16 else torch.int32
        mask = ~a.isnan()
        assert torch.equal(a.view(integer)[mask], b.view(integer)[mask])
