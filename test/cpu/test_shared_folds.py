"""Publication dependencies and bounded score reuse on indirect rows."""
import math
import os
import shutil
from dataclasses import replace

import numpy as np
import pytest

import intentdsl as I
from examples.attention.forward import paged_partials


def options(cache=49152):
    return dict(l1_cache_bytes=cache, l2_cache_bytes=2097152, workers=8,
                vector_bits=512, vector_registers=32, calibration="x86")


def lower(stage, *, cache=49152, alias=False, separate=False, altered=False):
    shapes = [(16, 32, 128), (8192, 16, 8, 128), (8192, 16, 8, 128),
              (17,), (8192,), (16,), (129,), (16, 32, 8), (16, 32, 8, 128), None]
    args = [dict(shape=list(s), strides=[math.prod(s[i + 1:]) for i in range(len(s))],
                 alias_group=j) if s else None for j, s in enumerate(shapes)]
    if alias:
        args[8]["alias_group"] = args[1]["alias_group"]
    config = {"exits": {"mojo": {"options": dict(options(cache), arguments=args)}}}
    if separate:
        config["nodes"] = {"cpu": {"optimizations": {
            "levels/execution/cpu::share-row-reductions": False}}}
    fn = paged_partials
    if altered:
        # The second projection references a different source through the same page table.
        src = fn.source.replace(
            b"lse[b, h, s] = logs[0]",
            b"other = _scores(q[b, h, None, :], vp, scale * I.LOG2E)\n"
            b"                _, extra = _base2_attention(other, True, kp)\n"
            b"                lse[b, h, s] = extra[0]")
        assert src != fn.source
        fn = replace(fn, source=src)
    with I.Compiler(configuration=config) as cc:
        return cc.compile(I.canonical_ir(fn), exit="mojo", through="cpu@" + stage, text=True)


def test_only_an_identical_component_of_an_immutable_fold_is_shared():
    shared = lower("formed")
    assert shared.count(b"scf.for ") == 2
    assert shared.count(b"math.exp2 ") == 1
    for change in [dict(separate=True), dict(altered=True), dict(alias=True)]:
        # Different projections can have different inner loop nests.
        assert lower("formed", **change).count(b"math.exp2 ") == 2


def test_packet_window_is_private_and_bounded():
    ir = lower("vectorized")
    assert b'role = "cached_dots"' in ir
    assert b'elements = 6144 : i64, role = "cached_dots"' in ir
    assert ir.count(b"arith.constant 1520 : index") == 2
    assert ir.count(b"scf.if ") >= 2
    transfers = [line for line in ir.splitlines() if b"memref<6144xf32>" in line]
    assert sum(b"vector.transfer_read" in line for line in transfers) == 4
    assert sum(b"vector.transfer_write" in line for line in transfers) == 4
    assert b'role = "cached_dots"' not in lower("vectorized", cache=256)
    assert b'role = "cached_dots"' not in lower("vectorized", alias=True)


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
def test_irregular_pages_with_cache_misses_empty_and_partial_intervals():
    rng = np.random.default_rng(561)
    b, h, heads, d, pages, width = 8, 16, 4, 64, 148, 16
    q = rng.normal(size=(b, h, d)).astype("f2")
    k, v = rng.normal(size=(2, b * pages, width, heads, d)).astype("f2")
    starts = np.arange(b + 1, dtype="i") * pages
    table = rng.permutation(b * pages).astype("i")
    lengths = np.full(b, pages * width - 5, dtype="i")
    cuts = (starts[:-1, None] + np.array([0, 106, 106, 118], dtype="i")).reshape(-1)
    cuts = np.append(cuts, starts[-1])
    logs = np.empty((b, h, 4), "f")
    parts = np.empty((b, h, 4, d), "f")
    scale = 1 / math.sqrt(d)
    config = {"exits": {"mojo": {"options": options()}}}
    I.jit(paged_partials, backend="mojo", configuration=config)(
        q, k, v, starts, table, lengths, cuts, scale, outputs=(logs, parts))
    for i in range(b):
        for s in range(4):
            start, stop = cuts[4*i+s:4*i+s+2]
            n = max(0, min((stop - start)*width, lengths[i] - (start - starts[i])*width))
            if n == 0:
                assert np.all(np.isneginf(logs[i, :, s]))
                np.testing.assert_array_equal(parts[i, :, s], 0)
                continue
            ids = table[start:stop]
            keys, values = [x[ids].reshape(-1, heads, d)[:n].astype("d") for x in (k, v)]
            group = q[i].astype("d").reshape(heads, h // heads, d)
            scores = np.einsum("hrd,thd->hrt", group, keys) * scale
            maximum = scores.max(-1)
            weights = np.exp(scores - maximum[..., None])
            mass = weights.sum(-1)
            ref = np.einsum("hrt,thd->hrd", weights.astype("f2").astype("d"), values)
            np.testing.assert_allclose(parts[i, :, s], (ref / mass[..., None]).reshape(h, d),
                                       rtol=0.001, atol=0.00012)
            np.testing.assert_allclose(logs[i, :, s], ((maximum + np.log(mass)) / math.log(2)).ravel(),
                                       rtol=1.e-5, atol=1.e-5)
