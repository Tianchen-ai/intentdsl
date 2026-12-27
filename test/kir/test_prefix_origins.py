"""The two prefix interventions must share tiles without moving weight rounding."""
import os
import shutil

import pytest
import intentdsl as I
from examples.attention.online import grouped_attention, online_attention
from examples.attention.statistics import attention_entropy, attention_power, attention_statistics
from test_segment_products import configuration
from test_segmented_programs import specialize


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
def test_adjacent_query_groups_preserve_distinct_value_prefixes():
    torch = pytest.importorskip("torch")
    gen = torch.Generator().manual_seed(862)
    shape = (1, 4, 128, 64)
    q, k, v = [torch.randn(shape, generator=gen).half() for _ in range(3)]
    cfg = configured(16, True, True)
    del cfg["exits"]["mojo"]["options"]["segment_width"]
    owner = cfg["nodes"]["cpu"]["decisions"]["levels/execution/cpu::ordered-owners"]
    owner["candidate"] = "grain-32"
    # The extra (unpublished) query group prevents pairing. The K/V shape,
    # physical score width, scale and contraction order stay identical.
    unpaired = torch.cat((q, q[..., :16, :]), dim=2)
    for queries, m in ((unpaired, 16), (q, 32)):
        base, src = specialize("mojo", online_attention,
                               [tuple(x.shape) for x in (queries, k, v, queries)] + [None])
        with base.derive(cfg) as driver:
            ir = driver.compile(src, exit="mojo", through="cpu@vectorized", text=True)
            assert f"cpu.score_panel = array<i64: {m}, 128>".encode() in ir
    for j, value in enumerate([torch.inf, torch.nan, -torch.inf, torch.nan]):
        v[..., 16 + j * 32, j] = value
    grouped = I.jit(online_attention, backend="mojo", configuration=cfg)
    ref = grouped(unpaired, k, v, .125)[..., :128, :]
    y = grouped(q, k, v, .125)
    torch.testing.assert_close(y, ref, atol=0, rtol=0, equal_nan=True)
    for j in range(4):
        assert y[..., :16 + j * 32, j].isfinite().all()


@pytest.mark.parametrize("n", [257, 769, 1024])
@pytest.mark.parametrize("program,extras", [
    (online_attention, 0), (attention_entropy, 1), (attention_power, 1), (attention_statistics, 3),
])
def test_interleaving_precedes_a_distinct_panel_comparison(program, extras, n):
    batches, heads = {257: (2, 4), 769: (1, 4), 1024: (1, 8)}[n]
    shape = (batches, heads, n, 64)
    cc, _ = specialize("mojo", program, [shape] * 4 + [shape[:-1]] * extras + [None])
    root = I.canonical_ir(program, dimensions=dict(B=batches, H=heads, Q=n, K=n, D=64, V=64))
    prefix = "levels/execution/cpu::"
    opts = dict(workers=8, vector_bits=512, vector_registers=32, l1_cache_bytes=49152,
                l2_cache_bytes=2097152, onednn_runtime=True, calibration="x86")
    reads = []
    for packets, products in [(False, False), (True, False), (True, True)]:
        cpu = {"decisions": {prefix + "ordered-owners": {"candidate": "grain-32"}},
               "optimizations": {prefix + "segment-products": products,
                                 prefix + "interleave-columns": packets}}
        with cc.derive({"nodes": {"cpu": cpu}, "exits": {"mojo": {"options": opts}}}) as driver:
            ir = driver.compile(root, exit="mojo", through="cpu@vectorized", text=True)
            assert (b"cpu.score_panel" in ir) == products
            assert (b"cpu.register_panel" in ir) == products
            reads.append(ir.count(b"vector.transfer_read"))
    assert reads[1] > reads[0]


def configured(width, bound, joint):
    cfg = configuration("mojo", width, bound, joint)
    cfg["exits"]["mojo"]["options"].update(
        workers=8, vector_bits=512, vector_registers=32, l2_cache_bytes=2097152,
        l1_cache_bytes=49152, onednn_runtime=True, calibration="x86")
    return cfg


def costed_panel(cc, root, cfg, candidate):
    cfg["nodes"]["cpu"]["decisions"]["levels/execution/cpu::ordered-owners"]["candidate"] = candidate
    with cc.derive(cfg) as driver:
        ir, report = driver.compile(root, exit="mojo", through="cpu@vectorized",
                                    text=True, explain=True)
    event, = [e["details"] for e in report["events"] if e["action"] == "candidate"
              and e["details"]["candidate"] == candidate]
    return ir, {k: v["value"] for k, v in event["terms"].items()}


@pytest.mark.parametrize("candidate,m,matrix", [
    ("grain-128", 16, True), ("shared-128x2-axis1", 32, True),
    ("shared-128x4-axis1", 64, True), ("shared-128x4", 4, False),
])
def test_estimate_prices_only_the_selected_query_sharing(candidate, m, matrix):
    q, kv = (2, 32, 16, 128), (2, 8, 4096, 128)
    cc, root = specialize("mojo", grouped_attention, [q, kv, kv, q, None])
    cfg = configured(16, False, False)
    ir, t = costed_panel(cc, root, cfg, candidate)
    assert t["segment_query_rows"] == m and f"cpu.query_rows = {m} ".encode() in ir
    assert (b"cpu.score_panel" in ir) == matrix == (t["segment_pack_bytes"] > 0)
    assert t["segment_sweeps"] == 1024 // m * 256
    assert "segment_task_sweep_bound" not in t
    assert t["segment_input_bytes"] == 2 * (1024 * 128 + 1024 // m * 4096 * 256)
    assert t["segment_products_flops"] == 2 * 1024 * 4096 * 256
    assert "common_input_bytes_per_member" not in t
    if not matrix:
        assert t["segment_value_packets"] == 2 * m * 8 + m + 1
    cfg["nodes"]["cpu"]["optimizations"]["levels/execution/cpu::segment-products"] = False
    ir, t = costed_panel(cc, root, cfg, candidate)
    assert b"cpu.segment_panel" not in ir and "segment_sweeps" not in t


@pytest.mark.parametrize("n,explicit", [(135, True), (256, False), (256, True)])
def test_segment_work_counts_padded_rows_and_clipped_value_reads(n, explicit):
    shape = (1, 2, n, 128)
    cc, root = specialize("mojo", online_attention, [shape] * 4 + [None])
    cfg = configured(16, True, True)
    if not explicit:
        cfg["exits"]["mojo"]["options"].pop("segment_width")
    ir, t = costed_panel(cc, root, cfg, "grain-128")
    width = 16 if explicit else 64
    rows = 16 if explicit else 32
    assert f"cpu.score_panel = array<i64: {rows}, {width}>".encode() in ir
    strips = 2 * sum(row // width + 1 for row in range(0, n, rows))
    value_rows = 2 * sum(min(row + rows, n) for row in range(0, n, rows))
    padded = 2 * len(range(0, n, rows)) * rows
    assert t["segment_sweeps"] == strips
    assert t.get("segment_diagonal_clear_bytes", 0) == 2 * (n // rows) * (rows - 16) * 128 * 4
    assert t["segment_products_flops"] == 2 * strips * rows * width * 256
    assert t["segment_input_bytes"] == 2 * 128 * (padded + strips * width + value_rows)


@pytest.mark.parametrize("n,heads,k,requested,workers", [
    (1024, 8, 1024, 256, 8), (1024, 8, 1024, 32, 8), (1024, 8, 1024, 128, 1),
    (135, 2, 135, 128, 8), (135, 2, 135, 256, 8), (1024, 8, 192, 256, 8),
    (35, 8, 17, 8, 8), (35, 8, 17, 1, 8),
])
def test_prefix_price_uses_issued_chunks_and_the_heaviest_contiguous_prefix(
        n, heads, k, requested, workers):
    q, kv = (1, heads, n, 64), (1, heads, k, 64)
    cc, root = specialize("mojo", online_attention, [q, kv, kv, q, None])
    cfg = configured(16, True, True)
    opts = cfg["exits"]["mojo"]["options"]
    del opts["segment_width"]
    opts["workers"] = workers
    ir, t = costed_panel(cc, root, cfg, f"grain-{requested}")
    grain, m, w = (int(t[key]) for key in
                   ("segment_worker_grain", "segment_query_rows", "segment_width"))
    assert f"cpu.worker_grain = {grain} :".encode() in ir
    assert b"cpu.cyclic_workers = true" in ir
    if n == 1024:
        assert grain == min(requested, 128)
    elif n == 135:
        assert grain == requested
    work = [(min(i + m, n, k) + w - 1) // w for i in range(0, n, m)] * heads
    span = grain // m
    chunks = [sum(work[i:i+span]) for i in range(0, len(work), span)]
    assert len(chunks) == t["native_tasks"] and sum(chunks) == t["segment_sweeps"]
    # The price bounds all possible contiguous starts, including intervals
    # spanning two planes. Actual dispatch only uses aligned starts.
    max_work = max(sum(work[i:i+span]) for i in range(len(work)))
    assert max(chunks) <= max_work == t["segment_task_sweep_bound"]
    assert (t["segment_tail_bound_ns"] == 0.) == (workers == 1)
    loads = [0] * workers
    for chunk in chunks:
        loads[loads.index(min(loads))] += chunk
    assert t["segment_worker_sweeps"] == max(loads)
    assert 0 <= t["segment_tail_ns"] <= t["segment_tail_bound_ns"] + 1e-9


@pytest.mark.parametrize("candidate,rows", [("grain-256", 16), ("shared-256x4-axis1", 64)])
def test_whole_query_stripes_are_shared_only_within_selected_quotient(candidate, rows, has_brgemm):
    q, kv = (2, 32, 16, 128), (2, 8, 4096, 128)
    cc, root = specialize("mojo", grouped_attention, [q, kv, kv, q, None])
    cfg = configured(128, False, False)
    cfg["nodes"]["cpu"]["decisions"]["levels/execution/cpu::ordered-owners"]["candidate"] = candidate
    with cc.derive(cfg) as driver:
        ir = driver.compile(root, exit="mojo", through="cpu@vectorized", text=True)
    assert f"cpu.query_rows = {rows} ".encode() in ir
    assert (b"cpu.shared_outer_rows = 4 " in ir) == (rows == 64)
    # The outer quotient is independent of the optional oneDNN ukernel.
    # Check both local products and forbid a mixed or missing implementation.
    assert ir.count(b"cpu.prepared_panel") == (2 if has_brgemm else 0)
    assert ir.count(b"cpu.register_panel") == (0 if has_brgemm else 2)
    assert b"cpu.owners = 1024 " in ir and b"cpu.grain = 256 " in ir
    cfg["exits"]["mojo"]["options"]["l2_cache_bytes"] = 32768
    with cc.derive(cfg) as driver:
        ir = driver.compile(root, exit="mojo", through="cpu@vectorized", text=True)
    assert b"cpu.score_panel" not in ir


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("candidate", ["grain-256", "shared-256x4-axis1"])
@pytest.mark.parametrize("group,queries", [(4, 16), (8, 8)])
def test_flattened_groups_keep_each_query_and_exclude_invalid_panels(candidate, group, queries):
    torch = pytest.importorskip("torch")
    rng = torch.Generator().manual_seed(821)
    q = torch.randn((2, 4 * group, queries, 64), dtype=torch.float16, generator=rng)
    k, v = [torch.randn((2, 4, 256, 64), dtype=torch.float16, generator=rng) for _ in range(2)]
    cfg = configuration("mojo", 64, False, False)
    cfg["nodes"]["cpu"]["decisions"]["levels/execution/cpu::ordered-owners"]["candidate"] = candidate
    cfg["exits"]["mojo"]["options"]["l2_cache_bytes"] = 2097152
    kernel = I.jit(grouped_attention, backend="mojo", configuration=cfg)
    q[..., 0] = 1.
    k[:, :, :64, 0] = -torch.inf
    v[:, :, :64, :] = torch.nan
    valid = slice(64, None)
    qk = q.float() @ k[:, :, valid, :].repeat_interleave(group, 1).float().mT
    ref = (qk * .125).softmax(-1) @ v[:, :, valid, :].repeat_interleave(group, 1).float()
    torch.testing.assert_close(kernel(q, k, v, .125), ref.half(), atol=.002, rtol=.002)
    k[..., 0] = -torch.inf
    assert torch.count_nonzero(kernel(q, k, v, .125)) == 0


@pytest.mark.parametrize("bounded,joined", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("width,features", [(128, 64), (64, 128)])
def test_prefix_tiles_hold_for_both_interventions(width, features, bounded, joined):
    dims = (1, 8, 1024, features)
    cc, src = specialize("mojo", online_attention, [dims] * 4 + [None])
    with cc.derive(configured(width, bounded, joined)) as drv:
        code = drv.compile(src, exit="mojo", through="cpu@vectorized", text=True)
    assert f"cpu.score_panel = array<i64: 32, {width}>".encode() in code
    assert code.count(b"cpu.register_panel") == 2
    assert b"vector.shuffle" in code
    assert (b"arith.minsi" in code) == bounded
    assert code.count(b"vector.reduction <maxnumf>") == 1
    assert code.count(b"vector.reduction <add>") == 1
    assert any(b"arith.maxnumf" in line and b" : f32" in line
               for line in code.splitlines()) != joined


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("width,features", [(128, 64), (64, 128)])
def test_future_nonfinite_slabs_and_unaligned_last_row(width, features):
    torch = pytest.importorskip("torch")
    n = 2 * width + 7
    g = torch.Generator().manual_seed(433)
    q, k, v = [torch.randn(1, 2, n, features, generator=g).half() for _ in range(3)]
    scale = features ** -.5
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.float(), k.float(), v.float(), is_causal=True, scale=scale).half()
    answers = []
    for bounded, joined in [(False, False), (True, False), (True, True)]:
        cfg = configuration("mojo", width, bounded, joined)
        cfg["exits"]["mojo"]["options"]["l2_cache_bytes"] = 2097152
        kernel = I.jit(online_attention, backend="mojo", configuration=cfg)
        result = kernel(q, k, v, scale)
        torch.testing.assert_close(result, ref, atol=.002, rtol=.01)
        answers.append(result)
        poisoned = v.clone()
        poisoned[:, :, width:, 0] = torch.nan
        poisoned[:, :, width:, 1] = torch.inf
        y = kernel(q, k, poisoned, scale)
        torch.testing.assert_close(y[:, :, :width], result[:, :, :width], atol=0, rtol=0)
        assert y[:, :, width:, 0].isnan().all()
    torch.testing.assert_close(answers[0], answers[1], atol=0, rtol=0)


@pytest.mark.parametrize("features,cache,strip", [(64, 49152, 128), (128, 49152, 64),
                                                  (128, 24576, 32), (128, 12288, 16)])
def test_cache_width_never_redefines_membership_or_explicit_cuts(features, cache, strip):
    dims = (1, 8, 1024, features)
    cc, src = specialize("mojo", online_attention, [dims] * 4 + [None])
    cfg = configured(16, True, True)
    options = cfg["exits"]["mojo"]["options"]
    options["l1_cache_bytes"] = cache
    for explicit in (True, False):
        if not explicit:
            options.pop("segment_width")
        with cc.derive(cfg) as drv:
            code = drv.compile(src, exit="mojo", through="cpu@vectorized", text=True)
        physical = 16 if explicit else strip
        rows = 32 if physical > 16 else 16
        assert f"cpu.score_panel = array<i64: {rows}, {physical}>".encode() in code
        assert (b"cpu.logical_segment_width = 16 " in code) == (physical > 16)


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
def test_zero_times_nonfinite_is_observable_only_inside_a_present_segment():
    torch = pytest.importorskip("torch")
    q = torch.zeros(1, 2, 256, 64, dtype=torch.float16)
    v = torch.ones_like(q)
    # Compare the automatic packing with the same logical cut. The first
    # active member makes its entire segment's value product observable.
    config = {"exits": {"mojo": {"options": {"l2_cache_bytes": 2097152}}}}
    base = I.jit(online_attention, backend="mojo", configuration=config)
    with base.compilation_target(q, q.clone(), v, .125) as driver:
        width = driver.configuration["exits"]["mojo"]["options"]["vector_bits"] // 32
    v[:, :, width-1, 0] = torch.nan
    v[:, :, width, 1] = torch.inf
    v[:, :, 2*width+1, 2] = torch.nan
    observed = base(q, q.clone(), v, .125)
    fixed = {"exits": {"mojo": {"options": {"segment_width": width}}}}
    expected = I.jit(online_attention, backend="mojo", configuration=fixed)(q, q.clone(), v, .125)
    torch.testing.assert_close(observed, expected, atol=0, rtol=0, equal_nan=True)
    assert observed[..., 0, 0].isnan().all()
    assert (observed[..., :width, 1] == 1.).all()
    assert (observed[..., :2*width, 2] == 1.).all()


def test_published_full_packets_drop_dead_half_padding():
    shape = (1, 2, 128, 64)
    cc, src = specialize("mojo", attention_statistics, [shape] * 4 + [shape[:-1]] * 3 + [None])
    with cc.derive(configured(16, True, True)) as driver:
        code = driver.compile(src, exit="mojo", through="mojo@callable", text=True)
    assert b"arith.constant 0.000000e+00 : f16" not in code
    assert b"arith.constant 0.000000e+00 : f32" in code
