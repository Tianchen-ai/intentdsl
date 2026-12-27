"""Complete hardware transactions and exact reuse across sliding intervals."""

import json
import re

import intentdsl as I
import pytest
from examples.indexing.relations import scaled_index_add_unique
from examples.recurrences.ops import packed_convolution
from test_segmented_programs import specialize


@I.kernel
def filter_rows(x: I.In[I.f32, ("T", "C")], bounds: I.In[I.i64, ("B", 2)],
                weights: I.In[I.f32, ("C", "W")], y: I.Out[I.f32, ("T", "C")],
                local_mask: I.Constexpr[I.bool] = False,
                pad: I.Constexpr[I.index] = 0):
    for b in I.parallel(bounds.dim(0)):
        lo = I.cast(bounds[b, 0], I.index)
        hi = I.cast(bounds[b, 1], I.index)
        first = lo + pad
        for c in I.parallel(x.dim(1)):
            for t in I.parallel(lo, hi):
                ix = t + 1 - weights.dim(1) + I.indices(I.domain(0, weights.dim(1)))
                valid = ix >= first
                if local_mask:
                    valid = valid & (ix != t)
                terms = I.gather(x, (ix, c), valid, I.f32(0.5))
                result = I.sum(terms * weights[c, :], axis=0)
                I.scatter_unique(y, (t, c), result, valid=True)


def scaled(m=32768, d=4096):
    return [(2*m, 1, d), (m,), (m, 1, d), (d,), None]


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("sm", [90, 120])
def test_one_indirect_index_per_contiguous_strip(target, sm):
    cc, ir = specialize(target, scaled_index_add_unique, scaled())
    opts = dict(sm=sm, calibration=f"sm{sm}", sm_count=132 if sm == 90 else 170)
    with cc.derive({"exits": {target: {"options": opts}}}) as c:
        result = json.loads(c.compile_runtime(ir, exit=target)[0])
    assert result["grid"] == [65536, 1, 1]
    src = result["source"]
    if target == "cutile":
        assert "static_stride_dims" in src and src.count("ct.load(") == 4
        assert "ct.store(" in src and "ct.scatter(" not in src and "ct.gather(" not in src
    else:
        assert "tl.arange(0,2048)" in src


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("reason", ["pitch", "inner_stride", "tail"])
def test_strided_and_misaligned_rows_cannot_use_a_full_vector_transaction(target, reason):
    cc, ir = specialize(target, scaled_index_add_unique, scaled(d=4093 if reason == "tail" else 4096))
    args = cc.configuration["exits"][target]["options"]["arguments"]
    if reason == "pitch":
        args[2]["strides"][0] += 1
    elif reason == "inner_stride":
        args[3]["strides"][0] = 2
    with cc.derive({"exits": {target: {"options": {"arguments": args}}}}) as c:
        out = json.loads(c.compile_runtime(ir, exit=target)[0])
    assert out["rows"][0]["rows"] <= 512


def window(target, reason="", steps=4):
    if reason in ("predicate", "adjacent"):
        dims = [(5120, 4096), (5, 2), (4096, steps), (5120, 4096)]
        cc, _ = specialize(target, filter_rows, dims)
        ir = I.canonical_ir(filter_rows, local_mask=reason == "predicate")
    else:
        dims = [(5120, 4096), (5,), (80, 2), (4096, steps), (4096,), (5120, 4096)]
        cc, ir = specialize(target, packed_convolution, dims)
    args = cc.configuration["exits"][target]["options"]["arguments"]
    if reason == "alias":
        args[0]["alias_group"] = args[-1]["alias_group"]
    if reason == "unknown":
        args[0]["alias_group"] = -1
    cfg = {"nodes": {"block": {"optimizations": {
        "levels/execution/block::reuse-sliding-windows": reason != "off"}}},
        "exits": {target: {"options": {"arguments": args}}}}
    with cc.derive(cfg) as c:
        formed = c.compile(ir, exit=target, through="block@formed", text=True).decode()
        return formed


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("steps", [2, 3, 4, 6])
def test_a_single_new_read_advances_the_ordered_window(target, steps):
    ir = window(target, steps=steps)
    assert ir.count("scf.for ") == 1
    loop = ir.split("scf.for ")[1]
    assert "kir.sequential_state" in loop
    assert loop.count("memref.load") == 1 and "memref.load %arg0[" in loop
    assert ir.count("memref.load %arg0[") == steps
    assert ir.count("arith.andi") >= steps - 1
    assert "kir.sequential_state" in window(target, "adjacent", steps)


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("reason", ["off", "alias", "unknown", "predicate"])
def test_no_reuse_without_a_stationary_guard_and_independent_storage(target, reason):
    ir = window(target, reason)
    assert "kir.sequential_state" not in ir


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("taps,group", [(2, 8), (4, 4), (6, 2)])
def test_grouped_updates_chain_the_exact_short_suffix(target, taps, group):
    # A smaller register file keeps the serial window with its peeled tail.
    shapes = [(5120, 4096), (5,), (80, 2), (4096, taps), (4096,), (5120, 4096)]
    compiler, ir = specialize(target, packed_convolution, shapes)
    with compiler.derive({"exits": {target: {"options": {"registers": 32768}}}}) as cc:
        native = cc.compile(ir, exit=target, through=target + "@callable", text=True).decode()
        package = json.loads(cc.compile_runtime(ir, exit=target)[0])
    assert f"block.window_group = {group} : i64" in native
    assert native.count("scf.for ") == 3
    padding, panel, suffix = native.split("scf.for ")[1:]
    publication = ".rect_write" if target == "cutile" else ".tile_write"
    assert padding.count(publication) == 1
    assert panel.count(publication) == group
    assert suffix.count(publication) == 1
    assert "scf.if " not in panel + suffix
    assert ".max(" not in package["source"]
    if target == "triton":
        assert max(r["native"]["num_warps"] * 32 for r in package["rows"]) <= 128
    else:
        assert all(r["native"]["num_worker_warps"] == 4 for r in package["rows"])
        source = package["source"]
        assert source.count("ct.load(v3,") == taps and "ct.load(v4," in source
        assert "ct.load(v0," in source and "ct.store(v5," in source
        assert "ct.gather(v0," not in source and "ct.scatter(v5," not in source
        assert "if " in source and "else:" in source


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_wide_half_scatter_does_not_touch_neighbors(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile" if target == "cutile" else "triton")
    m, d = 128, 4096
    ids = torch.arange(1, 2*m, 2, device="cuda").flip(0)
    src = (torch.arange(m*d, device="cuda") % 57).reshape(m, 1, d).half()
    scale = (torch.arange(d, device="cuda") % 8).half()
    x = torch.full((2*m, 1, d), -2.0, device="cuda", dtype=torch.float16)
    expected = x.clone()
    expected[ids] = (-2 + src.float() * scale.float() * 0.25).half()
    I.jit(scaled_index_add_unique, backend=target)(x, ids, src, scale, 0.25)
    torch.testing.assert_close(x, expected, rtol=0, atol=0)


@pytest.mark.parametrize("target,sm,columns,steps", [
    ("triton", 90, 32, 4), ("triton", 120, 64, 1), ("cutile", 120, 64, 1),
])
@pytest.mark.parametrize("taps", [2, 3, 4])
def test_independent_bounded_runs_keep_one_coefficient_strip(target, sm, columns, steps, taps):
    from compiler_profiles import profile
    shapes = [(5120, 4096), (5,), (80, 2), (4096, taps), (4096,), (5120, 4096)]
    cc, ir = specialize(target, packed_convolution, shapes)
    with cc.derive(profile(target, sm)) as compiler:
        native = compiler.compile(ir, exit=target, through=target + "@fragments", text=True).decode()
        blob, report = compiler.compile(ir, exit=target, explain=True)
        data = json.loads(blob)
    selected, = [event["details"] for event in report["events"]
                 if event["action"] == "candidate" and event["details"]["selected"]]
    assert selected["terms"]["independent_blocks"]["value"] == data["grid"][0]
    assert selected["terms"]["serial_updates"]["value"] == steps
    assert f"block.window_panel = array<i64: {64 // steps}, {steps}>" in native
    assert data["grid"] == [80 * (4096 // columns), 1, 1]
    assert "scf.for " not in native
    assert native.count('tile_read"(%arg0,') == taps - 1 + steps
    assert f"tensor<{64 // steps}x{columns}xbf16>" in native
    if target == "cutile":
        assert data["source"].count("ct.load(v3,") == taps
        assert "ct.load(v4," in data["source"]
    else:
        assert data["source"].count("tl.store(") == steps


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("channels", [256, 259])
def test_bounded_panels_respect_short_empty_and_truncated_intervals(target, channels):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile" if target == "cutile" else "triton")
    lengths = (0, 1, 3, 61, 64, 67, 129)
    offsets = torch.tensor((0, *lengths), device="cuda").cumsum(0)
    chunks = torch.tensor([(i, j) for i, n in enumerate(lengths)
                           for j in range(n // 64 + 1)], device="cuda", dtype=torch.int32)
    x = (torch.arange(sum(lengths) * channels, device="cuda") % 13 - 6).bfloat16().view(-1, channels)
    weight = ((torch.arange(4 * channels, device="cuda") % 7 - 3) / 8).view(-1, 4)
    bias = torch.arange(channels, device="cuda") % 5 * .125
    y = torch.full_like(x, torch.nan)
    I.jit(packed_convolution, backend=target).prepare(x, offsets, chunks, weight, bias,
                                                      outputs=(y,)).execute()
    expected = []
    for seq in x.float().split(lengths):
        if not seq.numel():
            continue
        terms = torch.nn.functional.pad(seq, (0, 0, 3, 0)).unfold(0, 4, 1)
        expected.append(torch.nn.functional.silu((terms * weight).sum(-1) + bias))
    torch.testing.assert_close(y, torch.cat(expected).bfloat16(), rtol=.008, atol=1e-5)


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("channels,pad", [(259, 0), (256, 0), (256, 3)])
def test_short_windows_with_empty_segments_and_nonzero_fill(target, channels, pad):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile" if target == "cutile" else "triton")
    starts = [0, 0, 1, 2, 2, 67, 69]
    offsets = torch.tensor(list(zip(starts[:-1], starts[1:], strict=True)), device="cuda")
    x = (torch.arange(69 * channels, device="cuda") % 16).float().reshape(69, channels)
    coeff = (torch.arange(channels * 5, device="cuda") % 7).float().reshape(channels, 5)
    y = torch.full_like(x, torch.nan)
    I.jit(filter_rows, backend=target).prepare(x, offsets, coeff, pad=pad, outputs=(y,)).execute()
    expected = torch.empty_like(x)
    for lo, hi in zip(starts[:-1], starts[1:], strict=True):
        if lo == hi:
            continue
        source = x[lo:hi].clone()
        source[:pad] = .5
        values = torch.nn.functional.pad(source, (0, 0, 4, 0), value=0.5).unfold(0, 5, 1)
        expected[lo:hi] = (values * coeff).sum(-1)
    torch.testing.assert_close(y, expected, rtol=0, atol=0)
