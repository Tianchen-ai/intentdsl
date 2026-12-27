"""Dynamic window legality and coordinate proofs for ordered segmented products."""
import os
import re
import shutil

import pytest

import intentdsl as I
from examples import interval_grouped_causal, interval_paired_block_fold, paired_block_fold
from test_segmented_programs import specialize


@pytest.mark.parametrize("fn,shapes", [
    (interval_grouped_causal,
     [(29184, 32, 128), (29184, 8, 128), (29184, 8, 64), (8,), (9,), (29184, 32, 64), None]),
    (interval_paired_block_fold, [(14848, 16, 128)] * 3 + [(5,), (14848, 16, 128), None]),
    (paired_block_fold, [(2, 4096, 16, 128)] * 4 + [None]),
])
def test_interval_panels_share_the_normalization_and_private_products(fn, shapes):
    cc, source = specialize("mojo", fn, shapes)
    assert b'"kir.region_fold"' in source
    ir = cc.compile(source, exit="mojo", through="cpu@formed", text=True)
    if fn is interval_grouped_causal:
        assert ir.count(b'"cpu.panel_matmul"') == 4
        assert ir.count(b"accumulate = true") == 1
        vector = cc.compile(source, exit="mojo", through="cpu@vectorized", text=True)
        assert b"vector.shuffle" in vector and b"math.exp2" in vector
        assert b"vector.reduction <maxnumf>" in vector and b"vector.reduction <add>" in vector
        assert ir.count(b"kir.permutable_reduction") == 2
        ordered = ir.replace(b"kir.permutable_reduction, ", b"")
        assert ordered != ir
        unpermuted = cc.compile(ordered, exit="mojo", after="cpu@formed",
                                through="cpu@vectorized", text=True)
        assert b"vector.reduction <add>" not in unpermuted
        assert b"vector.reduction <maxnumf>" not in unpermuted
    else:
        assert ir.count(b'"cpu.panel_matmul"') == 2
    assert b"cpu.interval_panel" in ir and b"cpu.score_panel" in ir
    for a, b in [(b"normalized = true", b"normalized = false"),
                 (b'"preserve-sign"', b'"ieee"')]:
        other = source.replace(a, b)
        assert source != other
        # The generic projection remains available, but the specialized
        # joint update cannot borrow the permission from the positive test.
        plain = cc.compile(other, exit="mojo", through="cpu@panels", text=True)
        assert b"cpu.interval_panel" not in plain


@pytest.mark.parametrize("options,rows", [
    ({}, 64), ({"interval_phase_tiles": False}, 16), ({"segment_width": 32}, 16),
    ({"l2_cache_bytes": 196608}, 32),
    ({"l2_cache_bytes": 131072}, 16), ({"l1_cache_bytes": 32768}, 8),
])
def test_interval_tiles_separate_hot_prefix_from_total_private_capacity(options, rows):
    shapes = [(29184, 32, 128), (29184, 8, 128), (29184, 8, 128), (8,), (9,),
              (29184, 32, 128), None]
    cc, src = specialize("mojo", interval_grouped_causal, shapes)
    opts = dict(vector_bits=512, vector_registers=32, workers=8,
                l1_cache_bytes=49152, l2_cache_bytes=2097152, calibration="x86")
    opts.update(options)
    with cc.derive({"exits": {"mojo": {"options": opts}}}) as kernel:
        ir = kernel.compile(src, exit="mojo", through="cpu@formed", text=True)
        assert f"cpu.score_panel = array<i64: {rows}, 32>".encode() in ir
        diagonals = 2 if rows == 64 else 0
        assert ir.count(b"accumulate = true") == 1 + diagonals
        assert ir.count(b"diagonal = true") == diagonals
        # The trailing QK, normalization and PV start at the same row.
        assert ir.count(b"row_origin = 32 : i64") == (3 if diagonals else 0)
        packets = options.get("interval_phase_tiles", True)
        assert (b'"cpu.panel_moment"' in ir) == packets
        vectors = kernel.compile(ir, exit="mojo", after="cpu@formed",
                                 through="cpu@vectorized", text=True)
        assert b'"cpu.panel_moment"' not in vectors
        assert (b"cpu.complete_packet_moment" in vectors) == packets
        assert vectors.count(b"cpu.diagonal_packet_moment") == diagonals
        assert kernel.compile(vectors, exit="mojo", after="cpu@vectorized")


def test_diagonal_moment_requires_an_aligned_in_bounds_suffix():
    q, kv = (4096, 4, 128), (4096, 2, 128)
    cc, src = specialize("mojo", interval_grouped_causal, [q, kv, kv, (1,), (2,), q, None])
    opts = dict(vector_bits=512, vector_registers=32, workers=8, l1_cache_bytes=49152,
                l2_cache_bytes=2097152, calibration="x86")
    with cc.derive({"exits": {"mojo": {"options": opts}}}) as kernel:
        ir = kernel.compile(src, exit="mojo", through="cpu@formed", text=True)
        tail, = [line for line in ir.splitlines() if b'"cpu.panel_moment"' in line
                 and b"row_origin = 32" in line]
        for broken in (tail.replace(b"diagonal = true", b"diagonal = false"),
                       tail.replace(b"row_origin = 32", b"row_origin = 31"),
                       tail.replace(b"row_origin = 32", b"row_origin = 64"),
                       tail.replace(b"row_origin = 32", b"row_origin = -32"),
                       tail.replace(b"rows = 32", b"rows = 31"),
                       tail.replace(b"rows = 32", b"rows = 9223372036854775807")):
            assert broken != tail
            with pytest.raises(I.CompilationError):
                kernel.compile(ir.replace(tail, broken), exit="mojo", after="cpu@formed")


@pytest.mark.parametrize("total,expected", [(2048, 32), (2112, 64)])
def test_grouping_uses_mean_length_only_for_planning(total, expected):
    q, kv = (total, 4, 128), (total, 2, 128)
    cc, src = specialize("mojo", interval_grouped_causal, [q, kv, kv, (1,), (2,), q, None])
    opts = dict(vector_bits=512, vector_registers=32, workers=8, l1_cache_bytes=49152,
                l2_cache_bytes=2097152, calibration="x86")
    with cc.derive({"exits": {"mojo": {"options": opts}}}) as kernel:
        formed = kernel.compile(src, exit="mojo", through="cpu@formed", text=True)
        assert f"cpu.score_panel = array<i64: {expected}, 32>".encode() in formed


def test_interval_moment_rechecks_private_state_shape_and_grants():
    q, kv = (512, 4, 64), (512, 2, 64)
    cc, src = specialize("mojo", interval_grouped_causal, [q, kv, kv, (2,), (3,), q, None])
    opts = dict(vector_bits=512, vector_registers=32, workers=8, l1_cache_bytes=49152,
                l2_cache_bytes=2097152, calibration="x86")
    with cc.derive({"exits": {"mojo": {"options": opts}}}) as kernel:
        ir = kernel.compile(src, exit="mojo", through="cpu@formed", text=True)
        op, = [line for line in ir.splitlines() if b'"cpu.panel_moment"' in line]
        _, peak, mass, _, _ = re.search(rb'\(([^)]+)\)', op)[1].split(b", ")
        for mutation in (
            ir.replace(op, op.replace(mass, peak)),
            ir.replace(op, op.replace(b"kir.permutable_reduction", b"unrelated")),
            ir.replace(op, op.replace(b"kir.reassociate", b"unrelated")),
            ir.replace(op, op.replace(b"preserve-sign", b"ieee")),
            ir.replace(op, op.replace(b"afn", b"none")),
            ir.replace(op, op.replace(b"width = 32", b"width = 64")),
            ir.replace(op, op.replace(b"width = 32", b"width = 29")),
            ir.replace(b'kir.normalization = "online-eligible"', b'kir.strict_numerics'),
        ):
            assert mutation != ir
            with pytest.raises(I.CompilationError):
                kernel.compile(mutation, exit="mojo", after="cpu@formed")


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("fn,depth,values", [
    (interval_grouped_causal, 16, 11), (interval_paired_block_fold, 16, 11),
    (interval_grouped_causal, 128, 128), (interval_grouped_causal, 64, 128),
])
def test_same_storage_with_different_bounds_zero_length_and_partial_panels(fn, depth, values):
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(127)
    grouped = fn is interval_grouped_causal
    h = 2 if grouped else 4
    args = [torch.randn(83, heads, d, generator=generator).half()
            for heads, d in ((4, depth), (h, depth), (h, values))]
    q, k, v = args
    kernel = I.jit(fn, backend="mojo")
    for lengths in ([64, 0, 19], [1, 35, 47]):
        offsets = torch.tensor([0, *lengths]).cumsum(0, dtype=torch.int32)
        params = (torch.tensor(lengths, dtype=torch.int32), offsets, .25) if grouped else (offsets, .25, 8)
        result = kernel(*args, *params)
        expected = []
        for lo, size in zip(offsets.tolist(), lengths):
            if not size:
                continue
            j = torch.arange(size)
            half = size // 2
            right = j >= half
            block = (j - right.long() * half) // 8
            eq = block[:, None] == block[None, :]
            allowed = (j[:, None] >= j[None, :]) if grouped else torch.where(
                right[None, :], (block[:, None] > block[None, :]) | (right[:, None] & eq),
                (~right[:, None]) & eq,
            )
            words = [x[lo:lo + size].transpose(0, 1).double().repeat_interleave(4 // x.size(1), 0)
                     for x in (q, k, v)]
            ref = torch.nn.functional.scaled_dot_product_attention(*words, attn_mask=allowed, scale=.25)
            expected.append(ref.transpose(0, 1).half())
        torch.testing.assert_close(result, torch.cat(expected), atol=.002, rtol=.003)


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
def test_inactive_rows_and_empty_intervals_cannot_observe_nan_payloads():
    torch = pytest.importorskip("torch")
    # The initial interval ends inside the hardware packet. The second
    # interval is empty. Only the third interval owns the poisoned row.
    q = torch.zeros(97, 4, 16, dtype=torch.float16)
    k = torch.zeros(97, 2, 16, dtype=torch.float16)
    v = torch.ones_like(k)
    v[-1].fill_(float("nan"))
    lengths = torch.tensor([65, 0, 32], dtype=torch.int32)
    cuts = torch.tensor([0, 65, 65, 97], dtype=torch.int32)
    result = I.jit(interval_grouped_causal, backend="mojo")(q, k, v, lengths, cuts, .25)
    torch.testing.assert_close(result[:65], torch.ones_like(result[:65]), atol=0, rtol=0)
    assert torch.isnan(result[-1]).all()


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
def test_paired_query_groups_preserve_partial_and_empty_intervals():
    torch = pytest.importorskip("torch")
    total = 3 * 2112
    rng = torch.Generator().manual_seed(852)
    q, k = [torch.randn(total, 1, 128, generator=rng).half() for _ in range(2)]
    v = torch.ones_like(q)
    lengths = torch.tensor([131, 0, total - 131], dtype=torch.int32)
    offsets = torch.tensor([0, 131, 131, total], dtype=torch.int32)
    v[32, :, 0] = torch.nan
    v[96, :, 1] = torch.inf
    v[-1, :, 2] = torch.nan
    cfg = {"exits": {"mojo": {"options": dict(vector_bits=512, vector_registers=32,
                                               l1_cache_bytes=49152, l2_cache_bytes=2097152)}}}
    fn = I.jit(interval_grouped_causal, backend="mojo", configuration=cfg)
    observed = fn(q, k, v, lengths, offsets, .125)
    base = {"exits": {"mojo": {"options": {"segment_width": 32}}}}
    ref = I.jit(interval_grouped_causal, backend="mojo", configuration=base)(
        q, k, v, lengths, offsets, .125)
    torch.testing.assert_close(observed, ref, rtol=.002, atol=.002, equal_nan=True)
    assert observed[:32].isfinite().all() and observed[32:131, 0, 0].isnan().all()
    assert observed[131:196].isfinite().all() and observed[-1, 0, 2].isnan()
