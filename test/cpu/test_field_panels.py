"""The same normalized field DAG drives irregular CPU and vector panels."""

import math
import shutil

import numpy as np
import pytest

import intentdsl as I
from examples.attention.statistics import attention_entropy, attention_power, attention_statistics
from rvv_support import require_rvv, vector_options


def module(backend, fn, fields, rows, members):
    q, k = (2, 4, rows, 64), (2, 4, members, 64)
    shapes = [q, k, k, q] + [q[:-1]] * fields
    views = [dict(shape=list(s), alias_group=i, strides=[math.prod(s[j+1:]) for j in range(len(s))])
             for i, s in enumerate(shapes)] + [None]
    machine = vector_options() if backend == "rvv" else dict(
        vector_bits=512, workers=8, calibration="x86", vector_registers=32)
    machine.update(arguments=views, l1_cache_bytes=49152, l2_cache_bytes=2097152)
    cc = I.Compiler(configuration={"exits": {backend: {"options": machine}}})
    return cc, I.canonical_ir(fn)


@pytest.mark.parametrize("backend", ["mojo", "rvv"])
@pytest.mark.parametrize("fn,fields", [(attention_statistics, 3), (attention_power, 1), (attention_entropy, 1)])
@pytest.mark.parametrize("rows,members", [(257, 257), (35, 257), (35, 17), (1024, 1024)])
def test_closed_field_maps_reuse_both_products(backend, fn, fields, rows, members):
    cc, src = module(backend, fn, fields, rows, members)
    ir = cc.compile(src, exit=backend, through="cpu@vectorized", text=True)
    assert b"shared.product_fields" in ir
    assert ir.count(b"cpu.register_panel") == 2
    assert b"cpu.score_panel" in ir
    if backend == "rvv":
        assert ir.count(b'"cpu.panel_matmul"') == 2
    else:
        assert ir.count(b"vector.reduction <add>") == fields + 1
    assert (b"cpu.clipped_owner_tail" in ir) == (rows % 8 != 0)
    cc.compile(ir, exit=backend, after="cpu@vectorized")


@pytest.mark.parametrize("backend", ["mojo", "rvv"])
def test_owner_grid_requires_a_clipped_publication(backend):
    cc, src = module(backend, attention_statistics, 3, 257, 257)
    ir = cc.compile(src, exit=backend, through="cpu@vectorized", text=True)
    for before, after in (
        (b"cpu.clipped_publication", b"cpu.unverified"),
        (b"cpu.owner_pitch =", b"cpu.unverified ="),
        (b"arith.minsi", b"arith.maxsi"),
    ):
        bad = ir.replace(before, after)
        assert bad != ir
        with pytest.raises(I.CompilationError, match="clipped"):
            cc.compile(bad, exit=backend, after="cpu@vectorized")


def require(backend):
    if backend == "rvv":
        require_rvv()
    elif not shutil.which("mojo"):
        pytest.skip("requires Mojo")


@pytest.mark.parametrize("backend", ["mojo", "rvv"])
@pytest.mark.parametrize("rows,members", [(35, 17), (17, 35), (257, 257)])
def test_all_rows_and_fields_including_nonempty_tail(backend, rows, members):
    require(backend)
    rng = np.random.default_rng(521)
    q, k, v = [rng.normal(size=(2, 2, n, 32)).astype("f2") for n in (rows, members, members)]
    q[..., 0] = 3
    k[..., 16:, 0] += 5
    out = I.jit(attention_statistics, backend=backend)(q, k, v, 0.125)
    raw = (q.astype("d") @ k.astype("d").swapaxes(-1, -2)) * 0.125
    support = np.arange(members)[None, :] <= np.arange(rows)[:, None]
    raw = np.where(support, raw, -np.inf)
    mass = np.exp(raw - raw.max(axis=-1, keepdims=True))
    p = mass / mass.sum(axis=-1, keepdims=True)
    entropy = -(p * np.log(np.where(support, p, 1.))).sum(-1)
    np.testing.assert_allclose(out[0], p @ v.astype("d"), rtol=.002, atol=.002)
    for actual, expected in zip(out[1:], (entropy, (p*p).sum(-1), (p**3).sum(-1)), strict=True):
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("backend", ["mojo", "rvv"])
@pytest.mark.parametrize("joined", [False, True])
def test_invisible_product_cannot_replace_a_valid_accumulator(backend, joined):
    require(backend)
    q = np.ones((1, 2, 33, 32), dtype="f2")
    k = np.zeros_like(q)
    v = np.ones_like(q)
    k[:, 0, 16:, 0] = -np.inf
    v[:, 0, 16:, :] = np.nan
    k[:, 1, :, 0] = -np.inf
    v[:, 1, :, :] = np.nan
    cfg = {
        "exits": {backend: {"options": {"segment_width": 16}}},
        "nodes": {"cpu": {"optimizations": {
            "levels/execution/cpu::join-projected-moments": joined}}},
    }
    kernel = I.jit(attention_statistics, backend=backend, configuration=cfg)
    y, h, p, t = kernel(q, k, v, .125)
    np.testing.assert_array_equal(y[:, 0], 1)
    count = np.minimum(np.arange(33) + 1, 16)
    # Unlike the selected numerator, a visible zero times -Inf survives
    # as NaN in the unguarded centered field, including the invalid head.
    np.testing.assert_allclose(h[0, 0, :16], np.log(count[:16]), atol=2e-5, rtol=2e-5)
    assert np.isnan(h[0, 0, 16:]).all() and np.isnan(h[:, 1]).all()
    for field, expected in ((p, 1/count), (t, 1/count**2)):
        np.testing.assert_allclose(field[0, 0], expected, atol=2e-5, rtol=2e-5)
    for field in (y, p, t):
        np.testing.assert_array_equal(field[:, 1], 0)

    # An invalid first segment can nevertheless have a NaN mass. The
    # next valid segment must observe it through the old operand of add.
    k[:, :, :16, 0] = -np.inf
    k[:, :, 0, 0] = np.nan
    k[:, :, 16:, 0] = 0
    v.fill(1)
    y, h, p, t = kernel(q, k, v, .125)
    np.testing.assert_array_equal(y[:, :, :16], 0)
    assert np.isnan(y[:, :, 16:]).all()
    for field in (h, p, t):
        assert np.isnan(field).all()
