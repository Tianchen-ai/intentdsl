"""Projection, empty intervals and ownership of indexed multi-product folds."""
import math
import os
import shutil

import pytest

import intentdsl as I
from examples.attention.paged import paged_latent_fold, paged_latent_summaries
from examples.attention.forward import merge_splits
from examples.attention.context import online_context_partials, online_splitk_mla_decode
from test_segmented_programs import specialize


def shapes(split, group=32):
    b, h = 3, group * 2
    rows = [(b, h, 64), (b, h, 32), (13, 7, 2, 64), (13, 7, 2, 32),
            (b + 1,), (39,), (b,)]
    return rows + ([(b, h, 3), (b, h, 3, 64)] if split else [(b, h, 64)]) + [None]


@pytest.mark.parametrize("split", [True, False])
def test_multisource_fold_reuses_existing_local_contract(split):
    fn = paged_latent_summaries if split else paged_latent_fold
    base, src = specialize("mojo", fn, shapes(split))
    with base.derive({"exits": {"mojo": {"options": {"segment_width": 32}}}}) as cc:
        panel = cc.compile(src, exit="mojo", through="cpu@panels", text=True)
        assert b"cpu.segment_terms = 2" in panel and b"cpu.score_panel = array<i64: 32, 32>" in panel
        assert panel.count(b"kir.disjoint_write") == (2 if split else 1)
        assert b"scf.if" in panel and b"memref.load %arg5" in panel
        assert (b"math.exp " if split else b"math.exp2 ") in panel
        code = cc.compile(src, exit="mojo", through="cpu@vectorized", text=True)
        assert code.count(b"cpu.register_panel") == 3
        assert b"cpu.lane_sum" not in code


@pytest.mark.parametrize("change", [
    "alias", "overlap", "strided_feature", "padded_output", "strict", "predicate", "off", "log-base",
])
def test_unproved_index_or_normalizer_cannot_be_bypassed(change):
    base, src = specialize("mojo", paged_latent_summaries, shapes(True))
    opts = base.configuration["exits"]["mojo"]["options"]
    args = opts["arguments"]
    if change == "alias":
        args[7]["alias_group"] = args[4]["alias_group"]
    elif change == "overlap":
        args[3]["strides"][0] -= 1
    elif change == "strided_feature":
        args[3]["strides"] = [2 * v for v in args[3]["strides"]]
    elif change == "padded_output":
        args[7]["strides"][0] += 1
    elif change == "off":
        opts["panel_products"] = False
    else:
        old, new = {
            "strict": (b"kir.structured", b"kir.structured, kir.strict_numerics"),
            "predicate": (b'opcode = "le"', b'opcode = "lt"'),
            "log-base": (b'opcode = "log"', b'opcode = "log2"'),
        }[change]
        assert old in src
        src = src.replace(old, new)
    with base.derive({"exits": {"mojo": {"options": opts}}}) as cc:
        assert b"cpu.segment_terms" not in cc.compile(src, exit="mojo", through="cpu@panels", text=True)


def test_indexed_rotary_pages_can_have_a_gap_between_pages():
    base, src = specialize("mojo", paged_latent_summaries, shapes(True))
    opts = base.configuration["exits"]["mojo"]["options"]
    opts["arguments"][3]["strides"][0] += 1
    with base.derive({"exits": {"mojo": {"options": opts}}}) as cc:
        panel = cc.compile(src, exit="mojo", through="cpu@panels", text=True)
        assert b"cpu.segment_terms = 2" in panel and b"cpu.score_panel" in panel


def test_indexed_owners_share_only_with_spare_private_cache():
    base, src = specialize("mojo", paged_latent_fold, shapes(False, 128))
    for cache, rows in [(2097152, 128), (1048576, 64)]:
        opts = {"l2_cache_bytes": cache, "segment_width": 128}
        with base.derive({"exits": {"mojo": {"options": opts}}}) as cc:
            ir = cc.compile(src, exit="mojo", through="cpu@panels", text=True)
            assert f"cpu.score_panel = array<i64: {rows}, 128>".encode() in ir


@pytest.mark.parametrize("n", [1024, 955])
def test_contiguous_split_preserves_the_logarithm_and_logical_extent(n):
    shapes = [(2, 16, 64), (2, 16, 32), (2, n, 64), (2, n, 32),
              (2, 16, 2), (2, 16, 2, 64), None]
    cc, src = specialize("mojo", online_context_partials, shapes)
    with cc:
        ir = cc.compile(src, exit="mojo", through="cpu@vectorized", text=True)
        assert b"cpu.segment_terms = 2" in ir and ir.count(b"cpu.register_panel") == 3
        wrong = src.replace(b'opcode = "log2"', b'opcode = "log"')
        assert wrong != src
        assert b"cpu.segment_terms" not in cc.compile(wrong, exit="mojo", through="cpu@panels", text=True)


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
def test_online_split_merges_base_two_logs_across_partial_intervals():
    torch = pytest.importorskip("torch")
    gen = torch.Generator().manual_seed(213)
    def rand(n, d):
        return (torch.randn(2, n, d, generator=gen) * 0.5).half()
    q, qr, k, kr = rand(16, 64), rand(16, 32), rand(955, 64), rand(955, 32)
    k[:, 512:] += 1.
    scale = 1. / math.sqrt(96)
    logs = torch.empty(2, 16, 2)
    values = torch.empty(2, 16, 2, 64, dtype=q.dtype)
    I.jit(online_context_partials, backend="mojo").prepare(
        q, qr, k, kr, scale, 512, outputs=(logs, values)).execute()
    scores = (q.double() @ k.double().mT + qr.double() @ kr.double().mT) * scale
    for i, chunk in enumerate(scores.split(512, dim=-1)):
        ref = chunk.logsumexp(-1) / math.log(2)
        torch.testing.assert_close(logs[:, :, i], ref.float(), atol=2e-5, rtol=1e-5)
        ref = chunk.softmax(-1) @ k[:, i*512:(i+1)*512].double()
        torch.testing.assert_close(values[:, :, i].float(), ref.float(), atol=1.e-3, rtol=1.e-3)
    whole = I.jit(online_splitk_mla_decode, backend="mojo")(q, qr, k, kr, scale)
    torch.testing.assert_close(whole.float(), (scores.softmax(-1) @ k.double()).float(),
                               atol=1.e-3, rtol=1.e-3)


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("split,joint,padded", [
    (True, True, False), (False, True, False), (True, False, False), (False, False, False),
    (True, True, True), (False, False, True),
])
def test_grouped_pages_and_full_precision_mass(split, joint, padded):
    torch = pytest.importorskip("torch")
    gen = torch.Generator().manual_seed(123)
    def rand(*s):
        return (torch.randn(*s, generator=gen) * 0.2).half()
    q, qr = rand(3, 64, 64), rand(3, 64, 32)
    k, kr = rand(13, 7, 2, 64), rand(13, 7, 2, 32)
    if padded:
        # A vector packet stays contiguous. Use a different, odd pitch for
        # the rotary operand and poison every element outside the view.
        backing = torch.full((13, 7 * 2 * 32 + 1), torch.nan, dtype=kr.dtype)
        pages = backing[:, :-1].view_as(kr)
        pages.copy_(kr)
        kr = pages
        assert kr.stride() == (449, 64, 32, 1)
    lengths = torch.tensor([0, 5, 211], dtype=torch.int32)
    # Every lane beyond the logical length may be poison. A repeated
    # physical page can be read at independent logical positions.
    table = torch.tensor([3] + [i % 11 for i in range(30)] + [12], dtype=torch.int32)
    offsets = torch.tensor([0, 0, 1, 32], dtype=torch.int32)
    k[12, 1:] = kr[12, 1:] = torch.nan
    opts = {"nodes": {"cpu": {"optimizations": {"levels/execution/cpu::join-projected-moments": joint}}},
            "exits": {"mojo": {"options": {"segment_width": 32}}}}
    args = (q, qr, k, kr, offsets, table, lengths)
    scale = 1 / math.sqrt(96)
    s = 3 if split else 1
    if split:
        logs = torch.empty((3, 64, s))
        partial = torch.empty((3, 64, s, 64))
        I.jit(paged_latent_summaries, backend="mojo", configuration=opts).prepare(
            *args, scale, outputs=(logs, partial)).execute()
        out = I.jit(merge_splits, backend="mojo")(partial, logs)
        assert torch.count_nonzero(out[0]) == 0
        assert torch.isfinite(out[1:]).all()
        reference = (logs[1:].softmax(2)[..., None] * partial[1:]).sum(2)
        torch.testing.assert_close(out[1:].float(), reference, atol=2e-4, rtol=6e-4)
    else:
        out = I.jit(paged_latent_fold, backend="mojo", configuration=opts)(*args, scale)
        partial = out[:, :, None, :]
    for i, length in enumerate(lengths.tolist()):
        part = (length + s - 1) // s
        for j in range(s):
            first = j * part
            end = min(length, first + part)
            if first >= end:
                assert torch.count_nonzero(partial[i, :, j]) == 0
                if split:
                    assert torch.isneginf(logs[i, :, j]).all()
                continue
            t = torch.arange(first, end)
            page = table[offsets[i] + t // 7].long()
            keys = k[page, t % 7].repeat_interleave(32, dim=1).float()
            rotary = kr[page, t % 7].repeat_interleave(32, dim=1).float()
            score = ((q[i].float() * keys).sum(-1) + (qr[i].float() * rotary).sum(-1)) * scale
            expected = (score.softmax(0)[..., None] * keys).sum(0)
            torch.testing.assert_close(partial[i, :, j].float(), expected, atol=3e-4, rtol=6e-4)
            if split:
                torch.testing.assert_close(logs[i, :, j], score.logsumexp(0), atol=2e-6, rtol=2e-6)
