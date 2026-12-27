"""A selected occurrence is a logical member, including repeated table entries."""
from dataclasses import replace
import math
import os
import shutil

import numpy as np
import pytest

import intentdsl as I
from compiler_profiles import specialize
from examples.attention.paged import paged_online_partials
from examples.attention.selected import selected_block_partials, online_block_sparse_gqa_decode


def panels(kernel=selected_block_partials, *, backend="mojo", strict=False, alias=False,
           width=None, phase="cpu@panels", **options):
    shapes = [(8, 32, 128), (8, 8192, 8, 128), (8, 8192, 8, 96), (8, 8, 128),
              (8,), (5,), (8, 32, 4), (8, 32, 4, 96), None]
    cc, ir = specialize(backend, kernel, shapes)
    if strict:
        ir = ir.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
    opts = cc.configuration["exits"][backend]["options"]
    opts.update(options)
    if alias:
        opts["arguments"][6]["alias_group"] = opts["arguments"][3]["alias_group"]
    if width:
        opts["segment_width"] = width
    with cc.derive({"exits": {backend: {"options": opts}}}) as target:
        return target.compile(ir, exit=backend, through=phase, text=True)


@pytest.mark.parametrize("backend", ["mojo", "rvv"])
def test_only_one_lookup_feeds_membership_and_both_gathers(backend):
    stage = panels(backend=backend)
    assert b"cpu.score_panel = array<i64: 4, 32>" in stage
    assert stage.count(b"memref.load %arg3[") == 1
    assert stage.count(b"memref.load %arg1[") == stage.count(b"memref.load %arg2[") == 1
    assert stage.count(b'"cpu.panel_matmul"') == stage.count(b"kir.disjoint_write") == 2
    if backend == "mojo":
        assert b"cpu.score_panel = array<i64: 4, 64>" in panels(width=64)
    for config in (dict(strict=True), dict(alias=True)):
        assert b"cpu.segment_terms" not in panels(backend=backend, **config)


def test_private_budget_includes_separately_aligned_flags_and_row_history():
    # Q, K, its transpose, V, scores, accumulator, three row vectors and
    # two masks. Each short vector occupies its own 64-byte slot.
    budget = 4 * (4 * 128 + 2 * 32 * 128 + 32 * 96 + 4 * 32 + 4 * 96) + 5 * 64
    for limit, rows in [(budget, 4), (budget - 1, 2)]:
        ir = panels(backend="rvv", width=32, private_stack_bytes=limit)
        assert f"cpu.score_panel = array<i64: {rows}, 32>".encode() in ir
    for options in (dict(private_stack_bytes=4096), dict(panel_products=False)):
        assert b"cpu.segment_terms" not in panels(backend="rvv", **options)


@pytest.mark.parametrize("bits,lmul", [(128, 4), (256, 2), (256, 1)])
def test_indexed_products_reach_the_bounded_rvv_register_kernel(bits, lmul):
    ir = panels(backend="rvv", vector_bits=bits, max_lmul_eighths=8 * lmul, phase="cpu@vectorized")
    assert ir.count(f"cpu.register_panel = array<i64: 4, {lmul}>".encode()) == 2


@pytest.mark.parametrize("before,after", [
    (b"pos >= 0", b"pos > 0"),
    (b"pos < k.dim(1)", b"pos <= k.dim(1)"),
    (b"live[:, None], I.f16(0)", b"live[:, None], I.f16(1)"),
    (b"live[:, None], I.f16(0)", b"True, I.f16(0)"),
    (b"normalized=True", b"normalized=False"),
    (b"start + i // block), True", b"start + i // block), i > 0"),
])
def test_unproved_membership_cannot_be_used_for_the_two_payloads(before, after):
    kernel = selected_block_partials
    assert before in kernel.source
    edited = replace(kernel, source=kernel.source.replace(before, after, 1))
    assert b"cpu.segment_terms" not in panels(edited)


def require_host(backend):
    if backend == "rvv":
        from rvv_support import require_rvv
        require_rvv()
    elif not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")


@pytest.mark.parametrize("backend", ["mojo", "rvv"])
def test_indirect_pages_do_not_read_beyond_live_slots(backend):
    require_host(backend)
    gen = np.random.default_rng(488)
    query = gen.normal(size=(1, 4, 64)).astype(np.float16)
    keys = gen.normal(size=(6, 16, 1, 64)).astype(np.float16)
    payload = gen.normal(size=(6, 16, 1, 32)).astype(np.float16)
    table = np.array([2, 1, 1, 0, 3, 5], dtype=np.int32)
    keys[5, 7:] = payload[5, 7:] = np.nan
    offsets = np.array([0, 6], dtype=np.int32)
    lengths = np.array([87], dtype=np.int32)
    cuts = np.array([0, 2, 2, 6], dtype=np.int32)
    logs = np.full((1, 4, 3), np.nan, dtype=np.float32)
    parts = np.full((1, 4, 3, 32), np.nan, dtype=np.float32)
    fn = I.jit(paged_online_partials, backend=backend)
    fn.prepare(query, keys, payload, offsets, table, lengths, cuts, .125,
               outputs=(logs, parts)).execute()
    assert np.isneginf(logs[:, :, 1]).all()
    assert (parts[:, :, 1] == 0).all()
    for slot, lo, hi in [(0, 0, 32), (2, 32, 87)]:
        k, v = (x[table].reshape(96, -1)[lo:hi].astype(np.float64) for x in (keys, payload))
        scores = query[0].astype(np.float64) @ k.T * .125
        normalizer = np.logaddexp.reduce(scores, axis=-1)
        value = np.exp(scores - normalizer[:, None]) @ v
        np.testing.assert_allclose(logs[0, :, slot], normalizer / math.log(2), atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(parts[0, :, slot], value, atol=.001, rtol=.002)


@pytest.mark.parametrize("backend", ["mojo", "rvv"])
@pytest.mark.parametrize("joint,width", [(False, 16), (True, 32), (True, 64)])
def test_empty_panels_duplicate_blocks_and_nonfinite_padding(backend, joint, width):
    require_host(backend)
    gen = np.random.default_rng(661)

    def sample(*shape):
        return (gen.normal(size=shape) * .35).astype(np.float16)
    q = sample(2, 8, 64)
    k, v = sample(2, 89, 2, 64), sample(2, 89, 2, 32)
    # The first five selected slots for group 0 are holes. Blocks 2
    # and 5 are repeated. The last physical block is incomplete.
    selected = np.array([
        [[-1, -4, 12, 13, -1, 2, 2, 5, 5, 0], [0, 1, 5, 0, -1, 6, 3, 2, 0, 5]],
        [[0] * 10, [1] * 10]], dtype=np.int32)
    cuts = np.array([0, 0, 8, 10], dtype=np.int32)
    lengths = np.array([87, 0], dtype=np.int32)
    for x in (k, v):
        x[0, 87:] = np.nan
        x[1] = np.inf
    args = (q, k, v, selected, lengths, cuts, 0.125, 16)
    opts = {"exits": {backend: {"options": {"segment_width": width}}},
            "nodes": {"cpu": {"optimizations": {
                "levels/execution/cpu::join-projected-moments": joint}}}}
    logs = np.full((2, 8, 3), np.nan, dtype=np.float32)
    parts = np.full((2, 8, 3, 32), np.nan, dtype=np.float32)
    fn = I.jit(selected_block_partials, backend=backend, configuration=opts)
    fn.prepare(*args, outputs=(logs, parts)).execute()
    full = I.jit(online_block_sparse_gqa_decode, backend=backend, configuration=opts)(*args)
    for batch in range(2):
        for group in range(2):
            heads = slice(group * 4, group * 4 + 4)
            query = q[batch, heads].astype(np.float64)
            for part, (start, end) in enumerate([(0, 0), (0, 8), (8, 10), (0, 10)]):
                ids = selected[batch, group, start:end].astype(np.int64)
                tokens = (ids[:, None] * 16 + np.arange(16)).flatten()
                pos = tokens[(tokens >= 0) & (tokens < lengths[batch])]
                actual = full[batch, heads] if part == 3 else parts[batch, heads, part]
                if not len(pos):
                    assert np.count_nonzero(actual) == 0
                    if part != 3:
                        assert np.isneginf(logs[batch, heads, part]).all()
                    continue
                scores = query @ k[batch, pos, group].astype(np.float64).T * .125
                lse = np.logaddexp.reduce(scores, axis=1)
                expected = np.exp(scores - lse[:, None]) @ v[batch, pos, group].astype(np.float64)
                np.testing.assert_allclose(actual, expected, atol=.0005, rtol=.002)
                if part != 3:
                    np.testing.assert_allclose(logs[batch, heads, part], lse / math.log(2),
                                               atol=2e-5, rtol=2e-5)
