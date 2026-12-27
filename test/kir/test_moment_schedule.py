"""A moments switch must change the horizontal reduction, not its inputs."""
import json
import math
import re

import pytest

import examples
import intentdsl as I
from test_elementwise_lowering import compiler, target_options


def bindings(x=(32, 64, 4096)):
    c = (x[1],)
    return [dict(shape=list(s), strides=[math.prod(s[j+1:]) for j in range(len(s))],
                 alias_group=i) for i, s in enumerate([x, c, c, c, c, x, c, c])] + [None, None]


def test_moment_panels_bound_the_temporary_working_set():
    ir = I.canonical_ir(examples.batch_norm_training)
    opts = {**target_options("bangc"), "arguments": bindings()}
    arms = []
    for enabled in (True, False):
        flags = {"levels/execution/block::partial-moments": enabled}
        cfg = {"exits": {"bangc": {"options": opts}},
               "nodes": {"block": {"optimizations": flags}}}
        with compiler().derive(cfg) as cc:
            dsa = cc.compile(ir, exit="bangc", through="dsa@supplied", text=True).decode()
            source = json.loads(cc.compile(ir, exit="bangc"))["source"]
        (panel,) = [s for s in dsa.splitlines() if '"dsa.moment_panel"' in s]
        assert "memref<131072xf16" in panel and "memref<16384xf32" in panel
        assert ("%true" if enabled else "%false") in panel
        assert "dsa.strided_transfer" in dsa and "= welford_panel(" in source
        arms.append(panel.replace("%true", "%flag").replace("%false", "%flag"))
    assert arms[0] == arms[1]


@pytest.mark.parametrize("enabled,registers,streams", [
    (True, 32, 8), (True, 24, 4), (True, 16, 1), (False, 32, 1),
])
def test_moment_chains_preserve_the_horizontal_control(enabled, registers, streams):
    options = dict(target_options("mojo"), arguments=bindings(), partial_moments=enabled,
                   vector_bits=512, vector_registers=registers)
    ir = I.canonical_ir(examples.batch_norm_training)
    with compiler().derive({"exits": {"mojo": {"options": options}}}) as cc:
        vectors = cc.compile(ir, exit="mojo", through="cpu@vectorized", text=True)
        if streams == 1:
            assert b"cpu.record_chains" not in vectors
        else:
            assert f"cpu.record_chains = {streams}".encode() in vectors
            # A single scalar count and two FP32 packets per stream.
            body = vectors.decode().split("iter_args(", 1)[1].split("cpu.record_chains", 1)[0]
            assert re.search(r"-> \(i32, vector<16xf32>", body)
            assert body.count("arith.divf") == 1
            assert re.search(r"arith.divf .* : f32", body)


@pytest.mark.parametrize("backend", ["mojo", "rvv", "triton", "cutile"])
@pytest.mark.parametrize("enabled", [True, False])
def test_horizontal_moment_position(backend, enabled):
    options = target_options(backend)
    options.update(arguments=bindings())
    nodes = {}
    gpu = backend in {"triton", "cutile"}
    if gpu:
        nodes["block"] = {"optimizations": {"levels/execution/block::partial-moments": enabled}}
    else:
        options.update(partial_moments=enabled)
    config = {"exits": {backend: {"options": options}}, "nodes": nodes}
    ir = I.canonical_ir(examples.batch_norm_training)
    with compiler().derive(config) as cc:
        if gpu:
            obj, _ = cc.compile_runtime(ir, exit=backend)
            source = json.loads(obj)["source"]
            if backend == "cutile":
                choices = {r["native"].get("num_worker_warps") for r in json.loads(obj)["rows"]}
                assert {4, 8} <= choices
            (collect,) = [s for s in source.splitlines() if ".reduce((" in s and "merge_moments" in s]
            loop = next(s for s in source.splitlines() if re.search("in range[(]0,131072,", s))
        else:
            legal = cc.compile(ir, exit=backend, through=backend + "@legal", text=True).decode()
            collect = next(s for s in legal.splitlines() if "vector.shuffle" in s)
            loop = next(s for s in legal.splitlines() if "scf.for " in s and "iter_args" in s)
            assert ("vector<" in loop) == enabled
    assert (len(collect) - len(collect.lstrip()) == len(loop) - len(loop.lstrip())) == enabled


@pytest.mark.parametrize("b,t,expected", [(3, 2048, 8), (5, 113, 1), (3, 16, 1), (1, 544, 2)])
def test_partial_chains_cover_only_complete_rounds(b, t, expected):
    options = dict(target_options("mojo"), arguments=bindings((b, 7, t)), partial_moments=True,
                   vector_bits=512, vector_registers=32)
    ir = I.canonical_ir(examples.batch_norm_training)
    with compiler().derive({"exits": {"mojo": {"options": options}}}) as cc:
        loops = cc.compile(ir, exit="mojo", through="cpu@vectorized", text=True)
        found = re.search(rb"cpu.record_chains = ([0-9]+)", loops)
        assert (int(found[1]) if found else 1) == expected
        if t == 113:
            assert b"vector.create_mask" in loops and b"vector.shuffle" in loops


def test_uniform_moments_do_not_override_strict_source_order():
    options = dict(target_options("mojo"), arguments=bindings(), partial_moments=True,
                   vector_bits=512, vector_registers=32)
    ir = I.canonical_ir(examples.batch_norm_training)
    strict = ir.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
    with compiler().derive({"exits": {"mojo": {"options": options}}}) as cc:
        loops = cc.compile(strict, exit="mojo", through="cpu@vectorized", text=True)
        assert b"cpu.record_chains" not in loops


@pytest.mark.parametrize("batch,length", [(8, 1024), (3, 1031)])
def test_training_state_with_large_center_and_an_incomplete_strip(batch, length):
    import os
    import shutil
    import numpy as np
    if not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
        pytest.skip("requires a Mojo toolchain")
    rng = np.random.default_rng(411)
    x = rng.normal(size=(batch, 9, length)).astype("f2")
    x[:, 0] = 0
    x[:, 1] += 512
    x[:, 2] = -1.5
    x[:, 3, 0] = np.nan
    weight, bias, ma, va = rng.normal(size=(4, 9)).astype("f")
    va[:] = np.abs(va)
    m0, v0 = ma.copy(), va.copy()
    y, mean, inv, m, v = I.jit(examples.batch_norm, backend="mojo", tuning=False)(
        x, weight, bias, ma, va, 1.e-5, 0.125
    )
    ref = x.astype(np.float64)
    center = ref.mean(axis=(0, 2))
    spread = ref.var(axis=(0, 2))
    scale = 1 / np.sqrt(spread + 1.e-5)
    eps = dict(equal_nan=True, rtol=2.e-5, atol=1.e-4)
    np.testing.assert_allclose(mean, center, **eps)
    np.testing.assert_allclose(inv, scale, **eps)
    np.testing.assert_allclose(m, 0.875 * m0 + 0.125 * center, **eps)
    np.testing.assert_allclose(v, 0.875 * v0 + 0.125 * ref.var(axis=(0, 2), ddof=1), **eps)
    expected = (ref - center[None, :, None]) * scale[None, :, None] * weight[None, :, None]
    np.testing.assert_allclose(y, expected + bias[None, :, None], equal_nan=True,
                               rtol=1.e-3, atol=1.e-3)
