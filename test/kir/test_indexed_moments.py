"""Grouped contractions over a dynamic or masked indirect member domain."""

import json
import math

import pytest

import intentdsl as I
from examples.attention.decode import paged_gqa_decode_attention
from examples.attention.layouts import native_sparse_attention
from test_segmented_programs import specialize


def context(backend, masked):
    if masked:
        q = (2, 4096, 32, 128)
        k = (2, 4096, 4, 128)
        shapes = [q, k, k, (*k[:3], 64), q, None]
        dims = dict(B=2, T=4096, HQ=32, D=128, K=4096, HK=4, V=128, P=64)
        kernel = native_sparse_attention
    else:
        q = (8, 32, 128)
        k = (919, 64, 8, 128)
        shapes = [q, k, k, (9,), (919,), (8,), q, None]
        dims = dict(B=8, HQ=32, D=128, P=919, PS=64, HK=8, V=128, BP=9, Slots=919)
        kernel = paged_gqa_decode_attention
    compiler, _ = specialize(backend, kernel, shapes)
    source = I.canonical_ir(kernel, dimensions=dims)
    return compiler, source.replace(kernel.name.encode(), b"indirect_pair")


@pytest.mark.parametrize("backend", ["mojo", "rvv"])
@pytest.mark.parametrize("masked", [True, False])
def test_member_projection_is_shared_across_query_owners(backend, masked):
    compiler, source = context(backend, masked)
    formed = compiler.compile(source, exit=backend, through="cpu@formed", text=True)
    assert b"cpu.resident_columns" in formed
    assert 2 <= formed.count(b'"cpu.panel_matmul"') <= 3
    assert b"arith.maxnumf" in formed
    assert b"arith.truncf" in formed and b"arith.extf" in formed
    assert b"kir.gather" not in formed
    compiled = json.loads(compiler.compile(source, exit=backend))
    assert len(compiled["source"]) < 180000


def test_off_contract_dot_has_no_fma():
    compiler, source = context("mojo", True)
    formed = compiler.compile(source, exit="mojo", through="cpu@panels", text=True)
    off = formed.replace(b'kir.fp_contract = "on"', b'kir.fp_contract = "off"')
    assert off != formed
    after = compiler.compile(off, exit="mojo", after="cpu@panels", through="cpu@vectorized", text=True)
    assert b"cpu.ordered_panel" in after and b"vector.fma" not in after


def test_different_mask_fill_does_not_drop_invalid_values():
    compiler, source = context("mojo", True)
    original = compiler.compile(source, exit="mojo", through="cpu@panels", text=True)
    changed = original.replace(b"value = 0.000000e+00 : f16", b"value = 1.000000e+00 : f16")
    assert changed != original
    formed = compiler.compile(changed, exit="mojo", after="cpu@panels", through="cpu@formed", text=True)
    assert b"cpu.resident_columns" not in formed


def reference(torch, q, k, v):
    if len(k) == 0:
        return q.new_zeros(q.size(0), v.size(-1))
    groups = q.size(0) // k.size(1)
    scores = torch.einsum("hgd,lhd->hgl", q.float().unflatten(0, (-1, groups)), k.float())
    weights = (scores - scores.amax(-1, keepdim=True)).exp2()
    products = torch.einsum("hgl,lhv->hgv", weights.half().float(), v.float())
    return (products / weights.sum(-1, keepdim=True)).flatten(0, 1).half()


def test_mask_compaction_preserves_repeats_causal_cut_empty_and_poison():
    torch = pytest.importorskip("torch")
    rng = torch.Generator().manual_seed(712)
    q = torch.ones(1, 72, 6, 1, dtype=torch.float16)
    k = torch.randint(-3, 3, (1, 69, 2, 1), generator=rng).half() / 2
    v = torch.randint(-2, 3, (1, 69, 2, 5), generator=rng).half()
    k[:, 48:64] = v[:, 48:64] = torch.nan
    ids = torch.tensor([-1, 2, 0, 0, 4, 1, 99], dtype=torch.int32)
    selected = ids.expand(1, 72, 2, -1).clone()
    selected[:, :3] = -1
    expected = torch.zeros(*q.shape[:-1], 5, dtype=q.dtype)
    for row in range(3, 72):
        pos = (ids[:, None] * 16 + torch.arange(16)).flatten()
        pos = pos[(pos >= 0) & (pos <= row) & (pos < k.size(1))]
        expected[0, row] = reference(torch, q[0, row], k[0, pos], v[0, pos])
    got = I.jit(native_sparse_attention, backend="mojo")(q, k, v, selected, math.log(2), 16)
    torch.testing.assert_close(got, expected, rtol=0., atol=0.)


def test_page_projection_respects_offsets_repeated_pages_and_partial_last_tile():
    torch = pytest.importorskip("torch")
    rng = torch.Generator().manual_seed(713)
    q = torch.ones(3, 8, 1, dtype=torch.float16)
    k = torch.randint(-3, 3, (6, 17, 2, 1), generator=rng).half() / 2
    v = torch.randint(-2, 3, (6, 17, 2, 5), generator=rng).half()
    offsets = torch.tensor([0, 0, 3, 7], dtype=torch.int32)
    pages = torch.tensor([4, 2, 4, 0, 1, 5, 3], dtype=torch.int32)
    lengths = torch.tensor([0, 39, 65], dtype=torch.int32)
    expected = []
    for i, count in enumerate(lengths):
        table = pages[offsets[i]:offsets[i+1]].long()
        a, b = [x[table].flatten(0, 1)[:count] for x in (k, v)]
        expected.append(reference(torch, q[i], a, b))
    got = I.jit(paged_gqa_decode_attention, backend="mojo")(q, k, v, offsets, pages, lengths, math.log(2))
    torch.testing.assert_close(got, torch.stack(expected), atol=0., rtol=0.)


def test_dynamic_limit_above_score_cache_recomputes_last_tile():
    torch = pytest.importorskip("torch")
    # A complete FP32 score matrix here exceeds one MiB per worker. The
    # last live member determines the peak and is the sole nonzero value.
    pages = 257
    length = pages * 16 - 1
    q = torch.ones((1, 64, 1), dtype=torch.float16)
    k = torch.zeros((pages, 16, 1, 1), dtype=torch.float16)
    v = torch.zeros_like(k)
    ids = torch.arange(pages, dtype=torch.int32)
    offsets = torch.tensor([0, pages], dtype=torch.int32)
    lengths = torch.tensor([length], dtype=torch.int32)
    k[-1, -2] = 1
    v[-1, -2] = 16
    k[-1, -1] = v[-1, -1] = torch.nan
    got = I.jit(paged_gqa_decode_attention, backend="mojo")(q, k, v, offsets, ids, lengths, math.log(2))
    expected = torch.full_like(q, 32 / (length + 1))
    torch.testing.assert_close(got, expected, atol=0., rtol=0.)
