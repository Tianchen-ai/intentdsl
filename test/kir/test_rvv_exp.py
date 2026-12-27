"""Native exp is a map over FP32 tiles. It grants no freedom to permute a fold."""
import json

import numpy as np
import pytest

import intentdsl as I
from compiler_profiles import specialize
from examples import natural_attention_fold
from rvv_support import require_rvv
from test_weight_exp import pointwise_exp, pointwise_exp2


def compile_fold(**options):
    cc, src = specialize("rvv", natural_attention_fold, [(1, 97, 32)] * 4 + [None])
    opts = dict(vector_bits=128, vector_registers=32, l1_cache_bytes=65536,
                max_lmul_eighths=32, segment_width=16)
    opts.update(options)
    return cc.derive({"exits": {"rvv": {"options": opts}}}), src


@pytest.mark.parametrize("packet", [False, True])
@pytest.mark.parametrize("native", [False, True])
def test_packet_map_and_exponential_are_independent(packet, native):
    compiler, src = compile_fold(packet_exp=packet, exp_u10=native)
    with compiler as cc:
        cpu = cc.compile(src, exit="rvv", through="cpu@vectorized", text=True)
        assert (b"vector<16xf32>" in next((line for line in cpu.splitlines()
                if b"math.exp " in line and b"vector<" in line), b"")) == packet
        assert b"vector.reduction" not in cpu
        assert b"cpu.score_panel = array<i64: 16, 16>" in cpu
        rvv = cc.compile(src, exit="rvv", through="rvv@realized", text=True)
        assert (b"rvv_host.task_exp_u10" in rvv) == (packet and native)
        assert rvv.count(b'"rvv_host.task_panel_matmul"') == 2
        code = json.loads(cc.compile(src, exit="rvv"))["source"]
        assert ("intent_expf_u10_m4(" in code) == (packet and native)
        assert "expf(" in code  # clipped suffix and per-row rescaling


@pytest.mark.parametrize("bits,regs,maximum,expected", [
    (128, 32, 32, 4), (256, 32, 32, 2), (128, 16, 32, 2), (128, 32, 8, 1),
    (128, 8, 8, None), (128, 32, 4, None),
])
def test_exp_packet_budget(bits, regs, maximum, expected):
    compiler, src = compile_fold(vector_bits=bits, vector_registers=regs,
                                 max_lmul_eighths=maximum)
    with compiler as cc:
        native = cc.compile(src, exit="rvv", through="rvv@realized", text=True)
        selected = [line for line in native.splitlines() if b"task_exp_u10" in line]
        if expected is None:
            assert not selected
        else:
            assert len(selected) == 1
            assert f"lmul = {expected} :".encode() in selected[0]


def test_replay_exp_requires_available_group_and_bound_contract():
    compiler, src = compile_fold(vector_registers=16)
    with compiler as cc:
        rvv = cc.compile(src, exit="rvv", through="rvv@realized", text=True)
        line, = [s for s in rvv.splitlines() if b"task_exp_u10" in s]
        assert b"lmul = 2 " in line
        resumed = json.loads(cc.compile(rvv, exit="rvv", after="rvv@realized"))
        assert "intent_expf_u10_m2(" in resumed["source"]
        for bad, reason in [
            (line.replace(b"lmul = 2 ", b"lmul = 3 "), "exponential LMUL"),
            (line.replace(b"lmul = 2 ", b"lmul = 4 "), "register budget"),
            (line.replace(b"intent.implementation", b"other.binding"), "missing RVV exponential"),
        ]:
            assert bad != line
            with pytest.raises(I.CompilationError, match=reason):
                cc.compile(rvv.replace(line, bad), exit="rvv", after="rvv@realized")
    disabled, _ = compile_fold(exp_u10=False, vector_registers=16)
    with disabled, pytest.raises(I.CompilationError, match="unavailable|disabled"):
        disabled.compile(rvv, exit="rvv", after="rvv@realized")


@pytest.mark.parametrize("fn", [pointwise_exp, pointwise_exp2])
@pytest.mark.parametrize("strict", [False, True])
def test_pointwise_map_preserves_strict_and_base2(fn, strict):
    cc, src = specialize("rvv", fn, [(131,)] * 2)
    if strict:
        src = src.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
        assert b"kir.strict_numerics" in src
    with cc:
        ir = cc.compile(src, exit="rvv", through="rvv@realized", text=True)
        assert (b"task_exp_u10" in ir) == (not strict and fn is pointwise_exp)


def test_native_rounding_boundaries_nonfinite_and_tail():
    require_rvv()
    grid = np.arange(-151, 146, dtype="d")
    boundary = ((grid + 0.5) * np.log(2.0)).astype("f")
    x = np.concatenate([boundary, np.nextafter(boundary, np.float32(-np.inf)),
                        np.nextafter(boundary, np.float32(np.inf)),
                        np.array([np.nan, np.inf, -np.inf, -0., 0., -104., -103., -90.,
                                  -87.33654, 88.72283, 88.72284, 100.], dtype="f")])
    with np.errstate(over="ignore"):
        expected = np.exp(x.astype("d")).astype("f")
    got = I.jit(pointwise_exp, backend="rvv").run(x)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(expected))
    np.testing.assert_array_equal(np.isposinf(got), np.isposinf(expected))
    np.testing.assert_array_equal(got == 0, expected == 0)
    assert not np.signbit(got[~np.isnan(expected)]).any()
    finite = np.isfinite(expected)
    np.testing.assert_array_max_ulp(got[finite], expected[finite], 1)


@pytest.mark.parametrize("length", [17, 49, 128])
def test_native_prefix_and_partial_last_row(length):
    require_rvv()
    rng = np.random.default_rng(4321)
    q, k, v = [rng.normal(size=(1, length, 32)).astype("f") for _ in range(3)]
    q[0, 0] = 0
    k[0, 1] = k[0, 0]
    scale = float(32**-.5)
    score = (q.astype("d") @ k.astype("d").swapaxes(-1, -2)) * scale
    score[:, np.triu(np.ones((length, length), bool), 1)] = -np.inf
    weights = np.exp(score - score.max(-1, keepdims=True))
    expected = (weights / weights.sum(-1, keepdims=True)) @ v.astype("d")
    for enabled in (False, True):
        options = dict(segment_width=16, exp_u10=enabled, packet_exp=True)
        cfg = {"exits": {"rvv": {"options": options}}}
        got = I.jit(natural_attention_fold, backend="rvv", configuration=cfg).run(q, k, v, scale)
        np.testing.assert_allclose(got, expected, atol=2e-4, rtol=1e-5)
