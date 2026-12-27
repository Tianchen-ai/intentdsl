"""Multiple independent score contractions, clamped prefixes and split logs."""
import os
import shutil

import numpy as np
import pytest

import intentdsl as I
from examples.attention.context import (
    absorbed_mla_decode, absorbed_mla_prefill, context_partials, mla_prefill,
)
from test_segmented_programs import specialize


def program(kind, rows=64, k=128, d=32, r=16):
    a, b = (2, rows, 4, d), (2, k, d)
    if kind == "split":
        return context_partials, [(2, rows, d), (2, rows, r), b, (2, k, r),
                                  (2, rows, k//64), (2, rows, k//64, d)]
    if kind == "causal":
        return absorbed_mla_prefill, [a, (2, rows, 4, r), b, (2, k, r), a]
    if kind == "dense":
        return absorbed_mla_decode, [(2, rows, d), (2, rows, r), b, (2, k, r), (2, rows, d)]
    q = (2, 4, rows, d)
    kv = (2, 2, k, d)
    return mla_prefill, [q, (2, 4, rows, r), kv, (2, 1, k, r), kv, q]


@pytest.mark.parametrize("kind", ["causal", "dense", "grouped", "split"])
def test_terms_are_separate_and_rounded_before_contraction(kind):
    fn, shapes = program(kind, k=1024)
    cc, src = specialize("mojo", fn, [*shapes, None])
    if kind == "split":
        src = I.canonical_ir(fn, span=64)
    with cc:
        ir = cc.compile(src, exit="mojo", through="cpu@formed", text=True)
        assert b"cpu.score_terms = 2" in ir
        assert ir.count(b'"cpu.panel_matmul"') == 3
        assert b"arith.truncf" in ir and b"math.exp2" in ir
        if kind == "split":
            assert b"log2" in ir
        cc.compile(src, exit="mojo")


@pytest.mark.parametrize("reason", ["strict", "different-mask", "short-k", "wrong-owner", "alias"])
def test_score_fusion_requires_a_common_domain_and_distinct_outputs(reason):
    import math

    fn, shapes = program("causal", k=127 if reason == "short-k" else 128)
    views = [dict(shape=list(s), strides=[math.prod(s[i+1:]) for i in range(len(s))],
                  alias_group=j) for j, s in enumerate(shapes)]
    if reason == "alias":
        views[-1]["alias_group"] = views[0]["alias_group"]
    cfg = {"exits": {"mojo": {"options": {
        "arguments": [*views, None], "workers": 8, "vector_bits": 512,
        "vector_registers": 32, "calibration": "x86"}}}}
    with I.Compiler(configuration=cfg) as cc:
        src = I.canonical_ir(fn)
        if reason == "strict":
            src = src.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
        elif reason == "different-mask":
            assert b'opcode = "ge"' in src
            src = src.replace(b'opcode = "ge"', b'opcode = "gt"')
        elif reason == "wrong-owner":
            import re
            ir = cc.compile(src, exit="mojo", through="cpu@panels", text=True)
            bad = re.sub(rb'("kir.view_store"\(%\w+, %\w+, )(%\w+), %\w+\)',
                         rb'\1\2, \2)', ir)
            assert ir != bad
            formed = cc.compile(bad, exit="mojo", after="cpu@panels",
                                through="cpu@formed", text=True)
            assert b"cpu.score_terms" not in formed
            return
        formed = cc.compile(src, exit="mojo", through="cpu@formed", text=True)
        assert b"cpu.score_terms" not in formed


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("kind", ["causal", "dense", "grouped", "split"])
def test_multi_projection_consistency(kind):
    fn, shapes = program(kind)
    rng = np.random.default_rng(713)
    data = [(rng.normal(size=s) / 4).astype("e") for s in shapes]
    c = .125
    if kind == "grouped":
        q, qr, k, kr, v, _ = data
        query, pos = q, qr
        keys, values = [np.repeat(x, 2, axis=1) for x in (k, v)]
        bias = kr
        args = [q, qr, k, kr, v, c]
    else:
        q, qr, k, kr, *_ = data
        args = [q, qr, k, kr, c]
        if kind == "causal":
            query, pos = [x.transpose(0, 2, 1, 3) for x in (q, qr)]
            keys, bias = k[:, None], kr[:, None]
        elif kind == "split":
            query, pos = q[:, None], qr[:, None]
            keys, bias = [x.reshape(2, 2, 64, x.shape[-1]) for x in (k, kr)]
        else:
            query, pos, keys, bias = q, qr, k, kr
        values = keys
    batched = lambda x: x.astype("f").swapaxes(-2, -1)
    dots = query.astype("f") @ batched(keys) + pos.astype("f") @ batched(bias)
    scores = dots * (c * np.float32(np.log2(np.e)))
    if kind in ("causal", "grouped"):
        scores = np.where(np.arange(scores.shape[-2])[:, None] >= np.arange(scores.shape[-1]),
                          scores, -np.inf)
    peak = scores.max(axis=-1)
    w = np.exp2(scores - peak[..., None])
    mass = w.sum(axis=-1)
    ref = ((w.astype("e").astype("f") @ values.astype("f")) / mass[..., None]).astype("e")
    kernel = I.jit(fn, backend="mojo")
    if kind == "split":
        logs, result = np.empty(shapes[-2], "f"), np.empty(shapes[-1], "e")
        kernel.prepare(*args, span=64, outputs=(logs, result)).execute()
        np.testing.assert_allclose(logs, (peak + np.log2(mass)).transpose(0, 2, 1),
                                   atol=3e-6, rtol=3e-6)
    else:
        result = kernel(*args)
    if kind in ("split", "causal"):
        ref = ref.transpose(0, 2, 1, 3)
    np.testing.assert_allclose(result, ref, atol=1e-4, rtol=2e-3)
    if kind == "grouped":
        # Masking scores cannot suppress the author's explicit 0 * infinity.
        v[0, 0, -1, 2] = np.inf
        invalid = kernel(*args)
        assert np.isnan(invalid[0, :2, :, 2]).all()
        np.testing.assert_array_equal(invalid[1], result[1])
