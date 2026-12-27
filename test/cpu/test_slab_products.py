"""Disjoint and grouped views feeding a private contraction graph."""
import json
import math
import os
import shutil

import numpy as np
import pytest

import intentdsl as I
from examples import mamba_chunk_scan, mamba_chunk_state
from rvv_support import require_rvv, vector_options


@I.kernel
def shared_rhs(
    x: I.In[I.f32, ("L", "H", "K")],
    y: I.In[I.f32, ("C", "G", "K", "N")],
    out: I.Out[I.f32, ("L", "H", "N")],
):
    width = x.dim(0) // y.dim(0)
    for c in I.parallel(y.dim(0)):
        for h in I.parallel(x.dim(1)):
            start = c * width
            g = h // (x.dim(1) // y.dim(1))
            a = x[start:start + width, h, :]
            out[start:start + width, h, :] = I.matmul(a, y[c, g, :, :], acc=I.f32)


def spec(backend, fn, *, tail=0, group=2, alias=False, stride=False, state="f16", **overrides):
    x = (2, 3*32 - tail, 4, 32)
    basis = (2, x[1], group, 16)
    dt, prior = (2, 4, 3, 32), (2, 3, 4, 32, 16)
    if fn is shared_rhs:
        shapes = [x[1:], (3, group, 32, 16), (x[1], 4, 16)]
        root = I.canonical_ir(fn)
    else:
        root = I.canonical_ir(fn, dimensions={"Element": "f16", "State": state})
        if fn is mamba_chunk_scan:
            shapes = [(2, 3, group, 32, 32), x, dt, dt, basis, prior, (4,), x]
        else:
            shapes = [basis, x, dt, dt, prior]
    views = [dict(shape=list(s), alias_group=i, strides=[math.prod(s[j+1:]) for j in range(len(s))])
             for i, s in enumerate(shapes)]
    if alias:
        views[-1]["alias_group"] = 1
    if stride:
        views[1]["strides"] = [2 * d for d in views[1]["strides"]]
    options = vector_options() if backend == "rvv" else dict(workers=8, vector_bits=512, calibration="x86")
    options.update(arguments=views, **overrides)
    return I.Compiler(configuration={"exits": {backend: {"options": options}}}), root


@pytest.mark.parametrize("backend", ["mojo", "rvv"])
@pytest.mark.parametrize("fn", [mamba_chunk_scan, mamba_chunk_state, shared_rhs])
def test_complete_partition(backend, fn):
    cc, root = spec(backend, fn)
    with cc:
        formed = cc.compile(root, exit=backend, through="cpu@formed", text=True)
        assert b"cpu.disjoint_slabs" in formed and b"cpu.block_inverse" not in formed
        assert formed.count(b'"cpu.panel_matmul"') == (2 if fn is mamba_chunk_scan else 1)
        code = json.loads(cc.compile(root, exit=backend))["source"]
        if fn is not shared_rhs and backend == "mojo":
            assert "min_ieee(" not in code and "llvm.minimum" in code


@pytest.mark.parametrize("opts", [dict(tail=1), dict(alias=True), dict(stride=True),
                                  dict(group=3), dict(panel_products=False)])
def test_no_rectangularization_without_proof(opts):
    # The scan author separately rejects nonintegral grouping up front.
    # This neighbor tests the compiler proof without the author's require.
    cc, root = spec("rvv", shared_rhs if "group" in opts else mamba_chunk_scan, **opts)
    with cc:
        ir = cc.compile(root, exit="rvv", through="cpu@formed", text=True)
    assert b"cpu.disjoint_slabs" not in ir


def test_private_product_cannot_override_no_contract():
    cc, root = spec("mojo", shared_rhs)
    with cc:
        src = cc.compile(root, exit="mojo", through="cpu@buffers", text=True)
        strict = src.replace(b'kir.fp_contract = "on"', b'kir.fp_contract = "off"')
        assert strict != src
        ir = cc.compile(strict, exit="mojo", after="cpu@buffers", through="cpu@vectorized", text=True)
    assert b"cpu.ordered_panel" in ir and b"vector.fma" not in ir


@pytest.mark.parametrize("state", ["f16", "f32"])
def test_score_plane_computed_once_with_per_lane_math(state):
    cc, root = spec("mojo", mamba_chunk_scan, state=state)
    with cc:
        ir = cc.compile(root, exit="mojo", through="cpu@vectorized", text=True)
    assert b"cpu.private_bytes" in ir and b"vector.fma" in ir
    assert ir.count(b"math.exp") == 2
    for line in ir.splitlines():
        if b"math.exp" in line or b"arith.minimumf" in line:
            assert b"vector<16xf32>" in line


def test_insufficient_private_capacity_keeps_original_iteration_space():
    cc, root = spec("mojo", mamba_chunk_scan, l2_cache_bytes=8192)
    with cc:
        ir = cc.compile(root, exit="mojo", through="cpu@formed", text=True)
    assert b"cpu.disjoint_slabs" not in ir


@pytest.mark.parametrize("backend", ["mojo", "rvv"])
@pytest.mark.parametrize("fn", [shared_rhs, mamba_chunk_scan, mamba_chunk_state])
def test_private_execution(backend, fn):
    if backend == "rvv":
        require_rvv()
    elif not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    rng = np.random.default_rng(2239)

    def data(*shape):
        return (rng.normal(size=shape) * .2).astype(np.float16)

    b, c, g, h, s, p, n = 2, 3, 2, 4, 16, 32, 16
    x = data(b, c*s, h, p)
    dt, a = data(b, h, c, s), data(b, h, c, s)
    basis = data(b, c*s, g, n)
    key = basis.reshape(b, c, s, g, n).repeat(2, axis=3).transpose(0, 1, 3, 2, 4)
    v = x.reshape(b, c, s, h, p).transpose(0, 1, 3, 2, 4)
    d, scale = [z.transpose(0, 2, 1, 3).astype("f") for z in (a, dt)]
    if fn is shared_rhs:
        rhs = data(c, g, p, n).astype("f")
        expected = (v[0].astype("f") @ rhs.repeat(2, axis=1)).transpose(0, 2, 1, 3).reshape(c*s, h, n)
        args = (x[0].astype("f"), rhs)
    elif fn is mamba_chunk_state:
        coeff = (np.exp(np.minimum(d[..., -1:] - d, 0)) * scale).astype("e")
        expected = (v.swapaxes(-2, -1).astype("f") @ (key * coeff[..., None]).astype("f")).astype("e")
        args = (basis, x, dt, a)
    else:
        cb, prev, r = data(b, c, g, s, s), data(b, c, h, p, n), data(h)
        # Upper-triangle NaNs must disappear with the explicit author select.
        upper = np.triu_indices(s, k=1)
        cb[..., upper[0], upper[1]] = np.nan
        diff = np.minimum(d[..., None] - d[..., None, :], 0)
        weights = np.tril(cb.repeat(2, axis=2).astype("f") * np.exp(diff) * scale[..., None, :])
        carried = key.astype("f") @ prev.swapaxes(-2, -1).astype("f")
        y = carried * np.exp(d[..., None]) + weights.astype("e").astype("f") @ v.astype("f")
        y += v.astype("f") * r.astype("f")[:, None, None]
        expected = y.transpose(0, 1, 3, 2, 4).reshape(x.shape).astype("e")
        args = (cb, x, dt, a, basis, prev, r)
    result = I.jit(fn, backend=backend)(*args)
    np.testing.assert_allclose(result, expected, atol=1e-6 if fn is shared_rhs else 2e-4, rtol=2e-3)
