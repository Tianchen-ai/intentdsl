"""Coalescing independent columns preserves the ordered state and its emissions."""

import json
import math
import shutil

import numpy as np
import pytest

import intentdsl as I
from examples import causal_linear_attention
from rvv_support import require_rvv, vector_options


@I.kernel
def seeded_projection(
    u: I.In[I.f32, ("B", "G", "T", "K")],
    v: I.In[I.f32, ("B", "G", "T", "N")],
    z: I.In[I.f32, ("B", "G", "T", "K")],
    y: I.Out[I.f32, ("B", "G", "T", "N")],
    last: I.Out[I.f32, ("B", "G", "K", "N")],
):
    for outer in I.parallel(u.dim(0)):
        for group in I.parallel(v.dim(1)):
            for j in I.parallel(v.dim(3)):
                s = I.full((u.dim(3),), -0.125, dtype=I.f32)
                for i in I.ordered(u.dim(2)):
                    s = s + u[outer, group, i, :] * v[outer, group, i, j]
                    y[outer, group, i, j] = I.sum(z[outer, group, i, :] * s, axis=0)
                last[outer, group, :, j] = s


@I.kernel
def lagged_projection(
    q: I.In[I.f32, ("B", "S", "K")],
    k: I.In[I.f32, ("B", "S", "K")],
    v: I.In[I.f32, ("B", "S", "V")],
    out: I.Out[I.f32, ("B", "S", "V")],
    final: I.Out[I.f32, ("B", "K", "V")],
):
    for group in I.parallel(q.dim(0)):
        for j in I.parallel(v.dim(2)):
            s = I.zeros((q.dim(2),), dtype=I.f32)
            for t in I.ordered(q.dim(1)):
                out[group, t, j] = I.sum(q[group, t, :] * s, axis=0)
                s = s + k[group, t, :] * v[group, t, j]
            final[group, :, j] = s


def emit(backend, kernel, alias=False, strided=False, **options):
    grouped = kernel is seeded_projection
    batch = (2, 3) if grouped else (4,)
    q, v, state = (*batch, 17, 32), (*batch, 17, 64), (*batch, 32, 64)
    shapes = [q, v, q, v, state] if grouped else [q, q, v, v, state]
    views = [dict(shape=list(s), alias_group=i, strides=[math.prod(s[j+1:]) for j in range(len(s))])
             for i, s in enumerate(shapes)]
    if alias:
        views[-1]["alias_group"] = views[0]["alias_group"]
    if strided:
        views[1]["strides"] = [2*x for x in views[1]["strides"]]
    machine = vector_options() if backend == "rvv" else dict(workers=8, vector_bits=512, calibration="x86")
    machine.update(arguments=views, **options)
    with I.Compiler(configuration={"exits": {backend: {"options": machine}}}) as cc:
        src = I.canonical_ir(kernel)
        formed = cc.compile(src, exit=backend, through="cpu@formed", text=True)
        code = json.loads(cc.compile(src, exit=backend))["source"]
    return formed, code


@pytest.mark.parametrize("backend", ["mojo", "rvv"])
@pytest.mark.parametrize("kernel", [causal_linear_attention, seeded_projection])
def test_unfused_rank_update_and_projection(backend, kernel):
    ir, code = emit(backend, kernel)
    assert ir.count(b'"cpu.panel_matmul"') == ir.count(b"cpu.separate_product") == 2
    assert b"cpu.resident_columns" in ir
    if backend == "rvv":
        assert "__riscv_vfadd_vv_f32m4" in code and "__riscv_vfmul_vf_f32m4" in code
        assert "__riscv_vfmacc_vf" not in code
    else:
        assert "fma(" not in code


@pytest.mark.parametrize("opts", [dict(alias=True), dict(strided=True), dict(panel_products=False)])
def test_no_coalescing_without_a_legal_binding(opts):
    ir, _ = emit("rvv", causal_linear_attention, **opts)
    assert b"cpu.separate_product" not in ir


def test_no_crossing_the_emission_point():
    ir, _ = emit("rvv", lagged_projection)
    assert b"cpu.separate_product" not in ir


@pytest.mark.parametrize("backend", ["mojo", "rvv"])
@pytest.mark.parametrize("kernel", [causal_linear_attention, seeded_projection])
def test_prefixes_and_final_state_match_separately_rounded_operations(backend, kernel):
    if backend == "rvv":
        require_rvv()
    elif not shutil.which("mojo"):
        pytest.skip("requires Mojo")
    rng = np.random.default_rng(922)
    grouped = kernel is seeded_projection
    batch = (2, 3) if grouped else (4,)
    k, v, q = [rng.normal(size=(*batch, 17, n)).astype("f") for n in (19, 32, 19)]
    s = np.full((*batch, 19, 32), -0.125 if grouped else 0., dtype="f")
    out = np.empty_like(v)
    for t in range(17):
        s += k[..., t, :, None] * v[..., t, None, :]
        y = np.zeros((*batch, 32), dtype="f")
        for r in range(19):
            y += q[..., t, r, None] * s[..., r, :]
        out[..., t, :] = y
    args = (k, v, q) if grouped else (q, k, v)
    emitted, last = I.jit(kernel, backend=backend)(*args)
    np.testing.assert_array_equal(last, s)
    np.testing.assert_array_equal(emitted, out)
