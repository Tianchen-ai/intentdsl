"""Indexed contractions keep the ordinal, accumulate only selected rows."""

import json
import math
import os
import shutil

import numpy as np
import pytest

import intentdsl as I
from examples import sparse_2to4_gemm


def planned(m=8192, k=8192, n=14336, **overrides):
    shapes = [(m, k//2), (m, k//16), (k, n), (m, n)]
    views = [dict(shape=list(s), strides=[math.prod(s[1:]), 1], alias_group=i)
             for i, s in enumerate(shapes)]
    options = dict(workers=8, vector_bits=512, vector_registers=32, calibration="x86",
                   l1_cache_bytes=49152, l2_cache_bytes=2097152, arguments=views)
    options.update(overrides)
    cc = I.Compiler(configuration={"exits": {"mojo": {"options": options}}})
    return cc, I.canonical_ir(sparse_2to4_gemm)


def test_indexed_packet_and_caches():
    cc, src = planned()
    ir = cc.compile(src, exit="mojo", through="cpu@vectorized", text=True)
    assert b"cpu.indexed_register_panel = array<i64: 256, 16, 256, 16>" in ir
    assert b"cpu.owners = 8192 " in ir
    assert ir.count(b"vector.fma") == 16
    assert b"memref<4096xi32>" in ir and b"memref<8192xf32>" in ir
    assert b"memref<131072xf32>" in ir
    pkg = json.loads(cc.compile(src, exit="mojo"))
    assert "fma(" in pkg["source"]
    assert "unsafe_load[width=16]" in pkg["source"]


@pytest.mark.parametrize("limits,shape", [
    ({"l1_cache_bytes": 24576}, (256, 16, 128, 16)),
    ({"l2_cache_bytes": 524288}, (128, 16, 256, 16)),
    ({"m": 512}, (64, 16, 256, 16)),
    ({"vector_registers": 16}, (256, 32, 128, 16)),
])
def test_indexed_batches_respect_working_set_and_worker_parallelism(limits, shape):
    cc, src = planned(**limits)
    ir = cc.compile(src, exit="mojo", through="cpu@vectorized", text=True)
    assert ("cpu.indexed_register_panel = array<i64: " + ", ".join(map(str, shape)) + ">").encode() in ir


@pytest.mark.parametrize("permission", ["strict", "off", "multiply", "add"])
def test_indexed_product_requires_both_permissions(permission):
    cc, src = planned()
    buf = cc.compile(src, exit="mojo", through="cpu@buffers", text=True)
    if permission == "strict":
        buf2 = buf.replace(b'kir.fp_contract = "on"', b'kir.fp_contract = "on", kir.strict_numerics')
    elif permission == "off":
        buf2 = buf.replace(b'kir.fp_contract = "on"', b'kir.fp_contract = "off"')
    else:
        op = b"arith.mulf" if permission == "multiply" else b"arith.addf"
        buf2 = b"\n".join(line.replace(b" fastmath<contract>", b"") if op in line else line
                          for line in buf.split(b"\n"))
    assert buf2 != buf
    vec = cc.compile(buf2, exit="mojo", after="cpu@buffers", through="cpu@vectorized", text=True)
    assert b"vector.fma" not in vec
    assert vec.count(b"arith.addf") == vec.count(b"arith.mulf") == 8


def test_index_rejects_a_relative_position_outside_the_local_window():
    cc, src = planned()
    ir = cc.compile(src, exit="mojo", through="cpu@buffers", text=True)
    unsafe = ir.replace(b" 3 : i32", b" 7 : i32")
    assert unsafe != ir
    lower = cc.compile(unsafe, exit="mojo", after="cpu@buffers",
                       through="cpu@vectorized", text=True)
    assert b"cpu.indexed_register_panel" not in lower


@pytest.mark.parametrize("options", [
    {"n": 129}, {"m": 5}, {"pack_projections": False}, {"panel_products": False},
    {"l1_cache_bytes": 512}, {"l2_cache_bytes": 2048},
])
def test_incomplete_or_unavailable_tiles_stay_on_the_original_reduction(options):
    cc, src = planned(**options)
    ir = cc.compile(src, exit="mojo", through="cpu@vectorized", text=True)
    assert b"cpu.indexed_register_panel" not in ir


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("m,k,n", [(32, 128, 128), (64, 192, 256), (32, 64, 48), (2048, 64, 512)])
def test_selected_member_order_and_poisoned_unselected_rows(m, k, n):
    rng = np.random.default_rng(1307)
    a = rng.normal(size=(m, k//2)).astype("f2")
    b = rng.normal(size=(k, n)).astype("f2")
    # Pick distinct offsets with different high bits. Every other group
    # leaves the last member inactive in every row.
    pos = rng.random((m, k//4, 4)).argsort(-1)[..., :2].copy()
    pos[:, ::2, :] = [0, 2]
    b[3::8] = np.inf
    b[1::8] = np.nan
    # Extreme finite products are still exactly representable after widening.
    smallest = np.nextafter(np.float16(0), np.float16(1))
    a[0] = 0
    a[0, :2] = [smallest, np.finfo(np.float16).max]
    b[0, :2] = [smallest, 0]
    b[2, :2] = [0, np.finfo(np.float16).max]
    meta = (pos[..., 0] + pos[..., 1]*4).reshape(m, k//16, 4)
    meta = (meta << (4*np.arange(4))).sum(-1).astype("i2")
    expected = np.zeros((m, n), "f")
    for j in range(k//2):
        pick = 4 * (j//2) + pos[:, j//2, j % 2]
        expected += a[:, j, None].astype("f") * b[pick].astype("f")
    out = I.jit(sparse_2to4_gemm, backend="mojo")(a, meta, b)
    np.testing.assert_array_equal(out, expected)
    assert out[0, 0] == 2.**-48
