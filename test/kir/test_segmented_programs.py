"""Bound author programs crossing the segment and execution boundaries."""
import math
import json
import pytest

import intentdsl as I
from examples.attention.region_attention import flash_attention
from examples.attention.online import online_attention
from examples.attention.statistics import attention_statistics
from examples.reductions.entropy import row_entropy
from compiler_profiles import specialize, target_options


@pytest.mark.parametrize("backend", ["mojo", "rvv"])
def test_packed_owner_candidates_require_provable_dynamic_slices(backend):
    from examples.attention.layouts import varlen_block_causal_attention
    panel = (14848, 16, 128)
    compiler, ir = specialize(backend, varlen_block_causal_attention,
                              [panel, panel, panel, (5,), panel, None])
    formed = compiler.compile(ir, exit=backend, through="cpu@formed", text=True)
    assert b"cpu.owner_batch = 1" in formed
    assert b"cpu.innermost_owner" not in formed
    compiler.compile(formed, exit=backend, after="cpu@formed", through="cpu@tasked")


@pytest.mark.parametrize("backend", ["mojo", "rvv", "triton", "cutile", "bangc"])
def test_relaxed_feature_add_requires_isolation(backend):
    from examples.indexing.relations import embedding_backward_atomic
    from intentdsl.native import CompilationError
    compiler, ir = specialize(backend, embedding_backward_atomic, [(13,), (13, 7), (9, 7)])
    assert b'"kir.atomic.rmw"' in ir
    phase = "cpu@formed" if backend in ("mojo", "rvv") else "block@formed"
    result = compiler.compile(ir, exit=backend, through=phase, text=True)
    assert b'"kir.atomic.rmw"' not in result and b"arith.addf" in result
    with pytest.raises(CompilationError, match="atomic"):
        compiler.compile(ir.replace(b'"relaxed"', b'"acq_rel"'), exit=backend, through=phase)
    with compiler.derive({"exits": {backend: {"options": {"arguments": [
        dict(shape=[13], strides=[1], alias_group=0),
        dict(shape=[13, 7], strides=[7, 1], alias_group=1),
        dict(shape=[9, 7], strides=[7, 1], alias_group=1),
    ]}}}}) as aliased:
        with pytest.raises(CompilationError, match="atomic|alias"):
            aliased.compile(ir, exit=backend, through=phase)


@pytest.mark.parametrize("backend", ["mojo", "rvv", "triton", "cutile", "bangc"])
def test_relaxed_scalar_update_is_serial_and_requires_isolation(backend):
    from examples.elementwise.updates import adafactor_rows
    from intentdsl.native import CompilationError

    compiler, ir = specialize(backend, adafactor_rows, [(5, 7), (5,), (1,), None])
    stage = "cpu@formed" if backend in ("mojo", "rvv") else "block@formed"
    result = compiler.compile(ir, exit=backend, through=stage, text=True)
    assert b"arith.addf" in result and b"owner_atomic" not in result
    with pytest.raises(CompilationError, match="atomic"):
        compiler.compile(ir.replace(b'"relaxed"', b'"acq_rel"'), exit=backend, through=stage)
    args = [dict(shape=[5,7], strides=[7,1], alias_group=0),
            dict(shape=[5], strides=[1], alias_group=1),
            dict(shape=[1], strides=[1], alias_group=1), None]
    with compiler.derive({"exits": {backend: {"options": {"arguments": args}}}}) as aliased:
        with pytest.raises(CompilationError, match="atomic|alias"):
            aliased.compile(ir, exit=backend, through=stage)


@I.kernel
def upper_guard_only(ids: I.In[I.i32, ("T","K")], counts: I.InOut[I.i32, ("E",)]):
    for t in I.parallel(ids.dim(0)):
        for k in I.parallel(ids.dim(1)):
            key = I.cast(ids[t,k], I.index)
            if key < counts.dim(0):
                I.atomic.rmw(counts, key, I.i32(1), op="add")


def test_reuse_quotient_axis_is_distinct_from_query_position():
    from examples import grouped_attention
    q, kv = (2,32,16,128), (2,8,4096,128)
    cc, ir = specialize("mojo", grouped_attention, [q,kv,kv,q,None])
    family = "levels/execution/cpu::ordered-owners"
    def form(candidate):
        cfg = {"nodes": {"cpu": {"decisions": {family: {"candidate": candidate}}}}}
        with cc.derive(cfg) as selected:
            return selected.compile(ir, exit="mojo", through="cpu@vectorized", text=True)
    serial = form("grain-256")
    queries = form("shared-256x4")
    heads = form("shared-256x4-axis1")
    assert b"cpu.owner_common" not in serial and b"cpu.owner_batch = 1" in serial
    assert b"cpu.innermost_owner = 2" in queries
    assert b"cpu.innermost_owner = 1" in heads and b"cpu.owner_batch = 4" in heads
    assert b"cpu.explicit_owner_group" in heads and b"cpu.grain = 256" in heads
    assert b"cpu.query_rows = 4 " in heads and b"cpu.query_rows = 1 " in serial
    assert heads.count(b"vector.transfer_read") == (4 + 2) * 16
    assert serial.count(b"vector.transfer_read") == 3 * 16
    with pytest.raises(ValueError, match="unavailable candidate"):
        form("shared-256x4-axis0")


def test_private_histogram_needs_both_signed_bounds():
    from examples import count_route_pairs
    for kernel, expected in [(count_route_pairs, True), (upper_guard_only, False)]:
        cc, ir = specialize("mojo", kernel, [(4096,2), (64,)])
        body = cc.compile(ir, exit="mojo", through="cpu@vectorized", text=True)
        assert (b"cpu.task_private" in body) is expected


def test_indexed_rows_vectorize_across_independent_columns_only():
    from examples.indexing.relations import embedding_backward_atomic
    compiler, ir = specialize("mojo", embedding_backward_atomic, [(67,), (67, 37), (19, 37)])
    packet = compiler.compile(ir, exit="mojo", through="cpu@vectorized", text=True)
    assert packet.count(b"vector.transfer_read") == 2
    assert b"vector.transfer_write" in packet and b"cpu.task_interval" in packet
    assert b"cpu.task_setup" in packet
    assert json.loads(compiler.compile(ir, exit="mojo"))["source"]
    opts = compiler.configuration["exits"]["mojo"]["options"]
    opts["arguments"][1]["strides"] = [1, 67]
    with compiler.derive({"exits": {"mojo": {"options": opts}}}) as strided:
        other = strided.compile(ir, exit="mojo", through="cpu@vectorized", text=True)
        assert b"vector.transfer_write" not in other


@pytest.mark.parametrize("backend", ["triton", "cutile", "mojo", "rvv"])
def test_indirect_disjoint_stores_keep_the_parallel_domain(backend):
    from examples import padded_rope_cache_update
    b, h, d, cache = 5, 13, 16, 7
    rows = b * (h - 4 + 4 * cache)
    compiler, _ = specialize(backend, padded_rope_cache_update,
                             [(b, h, d), (b,), (rows, d), None, None])
    ir = I.canonical_ir(padded_rope_cache_update, dimensions={"B": b, "H": h, "O": rows, "D": d}, kv_heads=2)
    node = "block" if backend in ("triton", "cutile") else "cpu"
    if node == "cpu":
        compiler = compiler.derive({"nodes": {"cpu": {"optimizations": {
            "levels/execution/cpu::share-row-reductions": False}}}})
    formed = compiler.compile(ir, exit=backend, through=node + "@formed", text=True)
    assert b"kir.disjoint_write" in formed
    assert b"axes = array<i64: 0, 1, 2>" in formed
    assert b"scf.for " not in formed


def test_guarded_disjoint_maps_share_only_independent_arithmetic():
    from examples import padded_rope_cache_update
    b, h, d, k = 8, 12, 32, 2
    rows = b*(h-2*k+2*k*9)
    cc, _ = specialize("mojo", padded_rope_cache_update, [(b,h,d), (b,), (rows,d), None, None])
    src = I.canonical_ir(padded_rope_cache_update, dimensions={"B":b,"H":h,"O":rows,"D":d}, kv_heads=k)
    body = cc.compile(src, exit="mojo", through="cpu@vectorized", text=True)
    assert b"axes = array<i64: 0, 2>" in body
    assert body.index(b"scf.if") < body.index(b"scf.for ")
    assert b"kir.disjoint_write" in body
    options = cc.configuration["exits"]["mojo"]["options"]
    options["arguments"][2]["alias_group"] = 0
    with cc.derive({"exits": {"mojo": {"options": options}}}) as overlap:
        original = overlap.compile(src, exit="mojo", through="cpu@formed", text=True)
        assert b"axes = array<i64: 0, 1, 2>" in original and b"scf.for " not in original


PROGRAMS = {
    "attention": (flash_attention, [(35, 64), (257, 64), (257, 64), (35, 64), None]),
    "causal": (online_attention,
               [(2, 3, 35, 64), (2, 3, 257, 64), (2, 3, 257, 64),
                (2, 3, 35, 64), None]),
    "entropy": (row_entropy, [(19, 8195), (19,)]),
    "statistics": (attention_statistics,
                   [(2, 3, 35, 64), (2, 3, 257, 64), (2, 3, 257, 64),
                    (2, 3, 35, 64), (2, 3, 35), (2, 3, 35), (2, 3, 35), None]),
}


@pytest.mark.parametrize("name", PROGRAMS)
@pytest.mark.parametrize("backend", ["triton", "cutile", "bangc", "mojo"])
def test_segmented_translation(backend, name):
    kernel, shapes = PROGRAMS[name]
    compiler, root = specialize(backend, kernel, shapes)
    assert b"kir.region_fold" in root
    phase = "cpu@panels" if backend == "mojo" else "block@panels"
    panel_ir = compiler.compile(root, exit=backend, through=phase, text=True)
    assert b"kir.region_fold" not in panel_ir
    package = json.loads(compiler.compile(panel_ir, exit=backend, after=phase))
    assert package["source"]
    assert len(package["abi"]) == len(shapes)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
@pytest.mark.parametrize("name", ["entropy", "statistics"])
def test_joint_segment_state(name, backend):
    compiler, root = specialize(backend, *PROGRAMS[name])
    checkpoint, report = compiler.compile(root, exit=backend, through="block@segments", text=True, explain=True)
    assert b'"block.tile_program"' in checkpoint
    assert report["decisions"][0]["family"].endswith("::segment-partition")
    if name == "statistics":
        assert checkpoint.count(b"scf.for ") == 1
        # Three input panels, two contractions and four distinct publications.
        transfer = b"rect" if backend == "cutile" else b"tile"
        assert checkpoint.count(b'"block.' + transfer + b'_read"') == 3
        assert checkpoint.count(b'"block.tile_dot"') == 2
        assert checkpoint.count(b'"block.' + transfer + b'_write"') == 4
    else:
        # 8195 columns are one unmasked panel and a short masked tail.
        assert b"tensor<1x32xf32>" in checkpoint
        assert checkpoint.count(b'"block.tile_read"') == 2
        assert checkpoint.count(b'"block.tile_reduce"') == 6
    resumed = compiler.compile(checkpoint, exit=backend, after="block@segments")
    assert json.loads(resumed)["source"] == json.loads(compiler.compile(root, exit=backend))["source"]


def test_prescribed_partition_and_independent_switch():
    compiler, root = specialize("triton", *PROGRAMS["entropy"])
    forced = compiler.derive({"exits": {"triton": {"options": {"segment_width": 1024}}}})
    _, report = forced.compile_runtime(root, exit="triton")
    assert report["decisions"][0]["structure"] == "1x1024"
    standard = compiler.derive({"nodes": {"block": {"optimizations": {
        "levels/execution/block::segment-tiles": False}}}})
    panel = standard.compile(root, exit="triton", through="block@segments", text=True)
    assert b'"kir.region_fold"' in panel
    assert b'"block.tile_program"' not in panel
    assert json.loads(standard.compile(root, exit="triton"))["source"]


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_prefix_control_keeps_the_same_segmentation(backend):
    compiler, root = specialize(backend, *PROGRAMS["causal"])
    key = "levels/execution/block::bound-segments"
    options = dict(exit=backend, through="block@segments", text=True, explain=True)
    original, on = compiler.compile(root, **options)
    # A paired intervention must freeze the plan as in the Bench
    # factorials. An independent full traversal can legitimately pick
    # a different span because its predicted traffic changes.
    partition, = on["decisions"]
    assert partition["family"] == "levels/execution/block::segment-partition"
    off_config = {"optimizations": {key: False}}
    with compiler.derive({"nodes": {"block": off_config}}) as free:
        _, autonomous = free.compile(root, **options)
    candidates = [event["details"] for event in autonomous["events"]
                  if event["action"] == "candidate" and "visited_members" in
                  event["details"].get("terms", {})]
    chosen, = [candidate for candidate in candidates if candidate["selected"]]
    assert chosen["predicted_ns"] == min(c["predicted_ns"] for c in candidates)
    off_config["decisions"] = {partition["family"]: {"candidate": partition["structure"]}}
    disabled = compiler.derive({"nodes": {"block": off_config}})
    full, off = disabled.compile(root, **options)
    assert on["decisions"] == off["decisions"] and on["decisions"]
    def selected_members(report):
        event, = [e["details"] for e in report["events"]
                  if e["action"] == "candidate" and e["details"]["selected"]]
        return event["terms"]["visited_members"]["value"]
    assert selected_members(off) > selected_members(on)
    assert b"block.prefix_bound" in original and b"block.prefix_bound" not in full
    assert b"block.tile_program" in full
    for report, enabled in [(on, True), (off, False)]:
        event, = [e for e in report["events"] if e["action"] == "pass"
                  and e["implementation"] == key]
        assert event["executed"] == event["changed"] == enabled
    with pytest.raises(I.CompilationError, match="invalid optimizations"):
        compiler.derive({"nodes": {"block": {"optimizations": {key + "s": False}}}}).compile(root, **options)


def test_illegal_segment_candidate_has_no_substitute():
    compiler, root = specialize("triton", *PROGRAMS["statistics"])
    selection = {"levels/execution/block::segment-partition": {"candidate": "1024x1024"}}
    with pytest.raises(I.CompilationError, match="unavailable candidate"):
        compiler.derive({"nodes": {"block": {"decisions": selection}}}).compile(root, exit="triton")


@pytest.mark.parametrize("n", [8192, 8195])
def test_vector_reductions_share_read_and_exponential(n):
    compiler, root = specialize("mojo", row_entropy, [(19, n), (19,)])
    ir = compiler.compile(root, exit="mojo", through="cpu@vectorized", text=True).decode()
    exps = [line for line in ir.splitlines() if "math.exp " in line]
    assert sum("vector<" in line for line in exps) == 1
    assert any("-> (vector<" in line and ", vector<" in line and "scf.for" in line
               for line in ir.splitlines())


@pytest.mark.parametrize("n", [37, 6143, 8195])
def test_stream_tail_transfers_only_live_input(n):
    compiler, root = specialize("bangc", row_entropy, [(19, n), (19,)])
    text = compiler.compile(root, exit="bangc", through="dsa@supplied", text=True).decode()
    pitch = math.ceil(n / 64) * 64
    assert text.count('"dsa.panel_reduce"') == 3
    transfers = [line for line in text.splitlines() if '"dsa.transfer"' in line and 'external' in line]
    assert len(transfers) == 1 and f"%c{n}_i64" in transfers[0]
    assert text.count(f"%c{pitch}_i64, %c{n}_i64)") == 2
    assert text.count(f"%c{pitch}_i64, %c{pitch}_i64)") >= 1
    assert text.count("math.exp ") == 1
    assert not any("math.exp " in t and " : f32" in t for t in text.splitlines())


def test_multistrip_cache_bounds_each_read():
    compiler, root = specialize("bangc", row_entropy, [(11, 32771), (11,)])
    ir = compiler.compile(root, exit="bangc", through="dsa@supplied", text=True).decode()
    assert ir.count('"dsa.transfer"') == 1
    assert ir.count("arith.minui") >= 4
    assert "arith.subi %c32832_i64" in ir


@pytest.mark.parametrize("backend,stage", [("mojo", "cpu@formed"), ("bangc", "block@formed")])
def test_segment_publications_share_query_owner(backend, stage):
    compiler, root = specialize(backend, *PROGRAMS["statistics"])
    text = compiler.compile(root, exit=backend, through=stage, text=True).decode()
    owner = next(line for line in text.splitlines() if "owner_space" in line)
    assert "axes = array<i64: 0, 1, 2>" in owner


@pytest.mark.parametrize("lanes,columns", [(32, 32), (16, 19)])
def test_lane_scan_tracks_tensor_axes_and_keeps_user_partition(lanes, columns):
    from examples import linear_attention_scan

    q, v = (8, 128, lanes), (8, 128, columns)
    shapes = [q, q, v, v, (8, lanes, columns)]
    cc, src = specialize("bangc", linear_attention_scan, shapes)

    def stage(compiler):
        return compiler.compile(src, exit="bangc", through="block@panels", text=True)

    projected = stage(cc)
    assert projected.count(b'"kir.forall"') == 2
    assert projected.count(b'"kir.reduce"') == 2
    assert projected.count(b'"kir.view_store"') == 2
    assert b"tensor.extract_slice" not in projected
    formed = cc.compile(src, exit="bangc", through="block@formed", text=True)
    assert b"axes = array<i64: 0, 2>" in formed
    if lanes == 32:
        assert formed.count(b'"block.lane_sum"') == 2
        bound = I.canonical_ir(
            linear_attention_scan, dimensions={"B": 8, "T": 128, "D": lanes, "V": columns}
        )
        result = cc.compile(bound, exit="bangc", through="block@formed", text=True)
        assert result.count(b'"block.lane_sum"') == 2
    options = cc.configuration["exits"]["bangc"]["options"]
    options["segment_width"] = 64
    with cc.derive({"exits": {"bangc": {"options": options}}}) as fixed:
        assert b"tensor.extract_slice" in stage(fixed)
    options["segment_width"] = 128
    with cc.derive({"exits": {"bangc": {"options": options}}}) as full:
        panel = stage(full)
        assert panel.count(b'"kir.tensor_contract"') == 4
        assert b"scf.for " not in panel
    options["arguments"][3]["alias_group"] = 1
    with cc.derive({"exits": {"bangc": {"options": options}}}) as alias:
        assert b"tensor.insert_slice" in stage(alias)


@I.fn
def signed_summary(q, k, v, position):
    return I.matmul(k, v, transpose_lhs=True, acc=I.f32) * -1.0


@I.fn
def sum_updates(a, b):
    return a + b


@I.fn
def subtract_emission(q, k, v, position, incoming):
    scores = I.matmul(q, k, transpose_rhs=True, acc=I.f32)
    active = I.select(position[None, :] <= position[:, None], scores, 0.0)
    return I.matmul(q, incoming, acc=I.f32) - I.matmul(active, v, acc=I.f32)


@I.kernel
def signed_updates(
    q: I.In[I.f32, ("B", "T", "D")],
    k: I.In[I.f32, ("B", "T", "D")],
    v: I.In[I.f32, ("B", "T", "V")],
    out: I.Out[I.f32, ("B", "T", "V")],
    final: I.Out[I.f32, ("B", "D", "V")],
    seed: I.f32,
):
    pos = I.indices(I.domain(0, q.dim(1)))
    for b in I.parallel(q.dim(0)):
        start = I.full((q.dim(2), v.dim(2)), seed, dtype=I.f32)
        zero = I.zeros((q.dim(2), v.dim(2)), dtype=I.f32)
        emitted, state = I.region_scan(
            (q[b, :, :], k[b, :, :], v[b, :, :], pos),
            axis=0,
            summarize=signed_summary,
            combine=sum_updates,
            identity=zero,
            initial=start,
            apply=sum_updates,
            emit=subtract_emission,
        )
        out[b, :, :] = emitted
        final[b, :, :] = state


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_signed_column_projection_under_nonzero_state(backend):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from rvv_support import require_backend

    require_backend(backend)
    rng = torch.Generator().manual_seed(37)
    q, k, v = [torch.randn(2, 19, d, generator=rng) * 0.125 for d in (8, 8, 5)]
    start = torch.full((2, 8, 5), 0.375)
    values = I.jit(signed_updates, backend=backend)(q.cuda(), k.cuda(), v.cuda(), 0.375)
    out = q @ start - (q @ k.mT).tril() @ v
    final = start - k.mT @ v
    for actual, expected in zip(values, (out, final), strict=True):
        torch.testing.assert_close(actual.cpu(), expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("length,width", [(7,8), (8,8), (9,8), (17,32)])
def test_complete_scan_segment_preserves_apply_and_emission(length, width):
    from examples.recurrences import linear_scan

    q, v, state = (3,length,4), (3,length,7), (3,4,7)
    cc, src = specialize("bangc", linear_scan, [q,q,v,state,v,state])
    options = cc.configuration["exits"]["bangc"]["options"]
    options["segment_width"] = width
    with cc.derive({"exits":{"bangc":{"options":options}}}) as selected:
        panel = selected.compile(src, exit="bangc", through="block@panels", text=True)
        assert panel.count(b'"kir.view_store"') == 2
        assert panel.count(b'"kir.tensor_contract"') == 4
        assert (b"scf.for " in panel) == (length > width)
        assert (b"tensor.extract_slice" in panel) == (length > width)
    options["arguments"][4]["alias_group"] = 0
    with cc.derive({"exits":{"bangc":{"options":options}}}) as overlap:
        panel = overlap.compile(src, exit="bangc", through="block@panels", text=True)
        assert b"tensor.insert_slice" in panel


@pytest.mark.parametrize("backend,model", [
    ("mojo", "cpu"), ("triton", "block"), ("cutile", "block"), ("bangc", "block"),
])
def test_dynamic_emission_is_streamed_when_publication_is_disjoint(backend, model):
    from examples.recurrences import linear_scan

    shapes = [(3, 129, 4), (3, 129, 4), (3, 129, 7), (3, 4, 7), (3, 129, 7), (3, 4, 7)]
    compiler, source = specialize(backend, linear_scan, shapes)
    options = compiler.configuration["exits"][backend]["options"]
    options["segment_width"] = 64
    compiled = compiler.derive({"exits": {backend: {"options": options}}})
    lowered = compiled.compile(source, exit=backend, through=model + "@panels", text=True)
    assert b"tensor.insert_slice" not in lowered
    assert b'layout = "ida"' in lowered
    assert b"scf.for" in lowered
    assert b"kir.region_scan" not in lowered
    # Overlap invalidates direct publication. In that case values must be
    # kept apart until the original program point.
    options["arguments"][4]["alias_group"] = 2
    overlapping = compiler.derive({"exits": {backend: {"options": options}}})
    panel = overlapping.compile(source, exit=backend, through=model + "@panels", text=True)
    assert b"tensor.insert_slice" in panel


@pytest.mark.parametrize("backend,model", [("mojo", "cpu"), ("triton", "block"), ("bangc", "block")])
@pytest.mark.parametrize("length", [11, 12])
def test_partitioned_owner_preserves_the_bounded_tail(backend, model, length):
    from examples.recurrences import mamba_chunk_scan

    shapes = [(2, 3, 2, 4, 4), (2, length, 4, 5), (2, 4, 3, 4), (2, 4, 3, 4),
              (2, length, 2, 3), (2, 3, 4, 5, 3), (4,), (2, length, 4, 5)]
    compiler, source = specialize(backend, mamba_chunk_scan, shapes)
    formed = compiler.compile(source, exit=backend, through=model + "@formed", text=True)
    assert b"axes = array<i64: 0, 1, 2>" in formed
    # A repeated output stride rules out the partition proof.
    options = compiler.configuration["exits"][backend]["options"]
    options["arguments"][-1]["strides"][1] = 0
    overlapping = compiler.derive({"exits": {backend: {"options": options}}})
    formed = overlapping.compile(source, exit=backend, through=model + "@formed", text=True)
    assert b"axes = array<i64: 0, 1, 2>" not in formed


@pytest.mark.parametrize("backend", ["triton", "cutile"])
@pytest.mark.parametrize("length, expected", [(128, 2), (127, 0)])
def test_batched_products_need_a_uniform_depth(backend, length, expected):
    from examples import mamba_chunk_scan

    shapes = [(1, 2, 2, 64, 64), (1, length, 8, 32), (1, 8, 2, 64), (1, 8, 2, 64),
              (1, length, 2, 64), (1, 2, 8, 32, 64), (8,), (1, length, 8, 32)]
    cc, src = specialize(backend, mamba_chunk_scan, shapes)
    ir = cc.compile(src, exit=backend, through="block@normalized", text=True)
    assert ir.count(b'"block.tile_dot"') == expected
    if expected:
        pkg = json.loads(cc.compile_runtime(src, exit=backend)[0])
        assert pkg["source"].count(".mma(" if backend == "cutile" else ".dot(") == expected


@pytest.mark.parametrize("backend", ["triton", "cutile"])
@pytest.mark.parametrize("group", [2, 3, 4])
def test_segment_loads_can_project_a_complete_group(backend, group):
    from examples import grouped_attention

    qshape = (2, group * 3, 16, 128)
    kvshape = (2, 3, 517, 128)
    cc, src = specialize(backend, grouped_attention, [qshape, kvshape, kvshape, qshape, None])
    ir = cc.compile(src, exit=backend, through="block@segments", text=True)
    assert b"block.token_span" in ir
    assert ir.count(b'"block.tile_dot"') == 2
    write = b'"block.rect_write"' if backend == "cutile" else b'"block.tile_write"'
    assert ir.count(write) == 1
    cc.compile_runtime(src, exit=backend)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_mapped_product_with_separate_group_axis(backend):
    from examples import mamba_chunk_state

    shapes = [(2, 512, 2, 128), (2, 512, 8, 64), (2, 8, 4, 128),
              (2, 8, 4, 128), (2, 4, 8, 64, 128)]
    cc, src = specialize(backend, mamba_chunk_state, shapes)
    ir = cc.compile(src, exit=backend, through="block@normalized", text=True)
    assert ir.count(b'"block.tile_dot"') == 1
    assert b"block.strip_products" not in ir


@pytest.mark.parametrize("backend,model", [("mojo", "cpu"), ("triton", "block"), ("bangc", "block")])
def test_fold_of_published_prefix_keeps_both_values_in_one_ordered_loop(backend, model):
    from examples import sorted_nucleus_cutoff

    cc, source = specialize(backend, sorted_nucleus_cutoff, [(19, 257), (19, 257), (19,), None])
    output = cc.compile(source, exit=backend, through=model + "@formed", text=True)
    assert output.count(b"scf.for ") == 1 and b"-> (f32, i32)" in output
    assert b"memref.load %arg1[" not in output  # write-only prefix destination
    options = cc.configuration["exits"][backend]["options"]
    options["arguments"][1]["alias_group"] = 0
    conservative = cc.derive({"exits": {backend: {"options": options}}})
    output = conservative.compile(source, exit=backend, through=model + "@formed", text=True)
    assert output.count(b"scf.for ") > 1


@I.kernel
def reshaped_suffix(x: I.In[I.f32, ("B", "M", "N")], y: I.Out[I.f32, ("B", "N", "M")]):
    m, n = x.dim(1), x.dim(2)
    for i in I.parallel(x.dim(0)):
        flat = I.reshape(x[i, :, :], (m * n,))
        y[i, :, :] = I.reshape(I.cumsum(flat, axis=0, reverse=True), (n, m))


@pytest.mark.parametrize("target", ["mojo", "rvv", "triton", "cutile", "bangc"])
@pytest.mark.parametrize("reverse", [False, True])
def test_flat_scan_publishes_each_member_once(target, reverse):
    from examples import ordered_product_prefix

    fn = reshaped_suffix if reverse else ordered_product_prefix
    shapes = [(5, 17, 31), (5, 31, 17) if reverse else (5, 17, 31)]
    cc, source = specialize(target, fn, shapes)
    stage = "cpu@formed" if target in ("mojo", "rvv") else "block@formed"
    formed = cc.compile(source, exit=target, through=stage, text=True)
    assert formed.count(b"scf.for ") == 1
    assert b"527" in formed and b"iter_args" in formed
    assert formed.count(b"memref.store") == 1
    options = cc.configuration["exits"][target]["options"]
    options["arguments"][1]["alias_group"] = 0
    with cc.derive({"exits": {target: {"options": options}}}) as aliased:
        assert aliased.compile(source, exit=target, through=stage, text=True).count(b"scf.for ") > 1


@pytest.mark.parametrize("target,stage", [
    ("mojo", "cpu@formed"), ("triton", "block@formed"), ("cutile", "block@formed"),
])
def test_final_inplace_update_captures_scalars_but_not_the_whole_row(target, stage):
    from examples import classification_gradient

    def loads(width, alias=False):
        shapes = [(8192, width), (8192,), (8192,), (8192,)]
        cc, source = specialize(target, classification_gradient, shapes)
        with cc:
            options = cc.configuration["exits"][target]["options"]
            if alias:
                # The earlier scalar publication may change an unread logit.
                options["arguments"][2]["alias_group"] = 0
            config = {"exits": {target: {"options": options}}}
            if target != "mojo":
                # Test the generic owner path separately from register segments.
                config["nodes"] = {"block": {"optimizations": {
                    "levels/execution/block::segment-tiles": False,
                }}}
            with cc.derive(config) as configured:
                formed = configured.compile(source, exit=target, through=stage, text=True)
                return formed.count(b"memref.load ")

    compact = loads(17)
    assert 0 < compact < 17
    assert loads(32768) == compact
    assert loads(17, alias=True) >= 17


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("width", [131, 8195, 32768])
@pytest.mark.parametrize("gradient", [False, True])
def test_per_row_record_uses_collectives_and_preserves_only_live_fields(target, width, gradient):
    from examples import classification_gradient, regularized_cross_entropy

    fn = classification_gradient if gradient else regularized_cross_entropy
    rows = 19
    shapes = [(rows, width), (rows,), (rows,), (rows,)]
    cc, src = specialize(target, fn, shapes)
    ir = cc.compile(src, exit=target, through="block@normalized", text=True)
    assert b'block.token_span' in ir
    assert b'algebra = "max"' in ir and b'algebra = "sum"' in ir
    assert (b'algebra = "min"' in ir) == gradient
    assert ir.count(b'"block.tile_write"') == 2 + int(gradient)
    if width == 32768:
        assert ir.count(b'"block.tile_reduce"') == 2 + int(gradient)
        assert ir.count(b"scf.for ") <= 1 + int(gradient)
    cc.compile_runtime(src, exit=target)
    if gradient and width == 131:
        options = cc.configuration["exits"][target]["options"]
        options["arguments"][2]["alias_group"] = 0
        with cc.derive({"exits": {target: {"options": options}}}) as aliased:
            before = aliased.compile(src, exit=target, through="block@formed", text=True)
            assert b"block.token_span" not in before


@pytest.mark.parametrize("name", ["causal", "statistics"])
def test_interleave_columns_keeps_scalar_summaries_and_full_outputs(name):
    base, program = specialize("mojo", *PROGRAMS[name])
    results = []
    for enabled in (False, True):
        config = {"nodes": {"cpu": {"optimizations": {
            "levels/execution/cpu::segment-products": False,
            "levels/execution/cpu::interleave-columns": enabled}}}}
        with base.derive(config) as cc:
            ir = cc.compile(program, exit="mojo", through="cpu@vectorized", text=True)
            cc.compile_runtime(program, exit="mojo")
        assert (b"vector.transfer_write" in ir) == enabled
        assert ir.count(b"memref.store") == int(not enabled) + (3 if name == "statistics" else 0)
        results.append(ir.count(b"math.exp2"))
    assert results[0] and results[1] == results[0]


def test_projected_sweeps_are_contiguous_at_each_row_width():
    for rows, n in ((64, 256), (512, 4096), (384, 8192)):
        cc, source = specialize("mojo", row_entropy, [(rows, n), (rows,)])
        opts = cc.configuration["exits"]["mojo"]["options"]
        opts.update(vector_bits=512, vector_registers=32, workers=8,
                    l1_cache_bytes=49152, l2_cache_bytes=2**21, calibration="x86")
        with cc.derive({"exits": {"mojo": {"options": opts}}}) as actual:
            _, report = actual.compile(source, exit="mojo", through="cpu@tasked",
                                       text=True, explain=True)
        candidates = [e["details"] for e in report["events"] if e["action"] == "candidate"
                      and not e["details"]["eliminated"]]
        assert len(candidates) > 2
        for candidate in candidates:
            terms = candidate["terms"]
            assert terms["projected_input_bytes"]["value"] == rows * n * 4
            assert "strided_owner_fold_bytes" not in terms


@pytest.mark.parametrize("keys", [64, 128, 129])
def test_resident_fold_uses_only_a_proven_complete_prefix(keys):
    from examples import online_attention_f32

    shapes = [(8, 128, 32), (8, keys, 32), (8, keys, 32), (8, 128, 32), None]
    compiler, source = specialize("bangc", online_attention_f32, shapes)
    panels = compiler.compile(source, exit="bangc", through="block@panels", text=True)
    if keys > 128:
        assert b"kir.segment_fold" in panels
        return
    assert b"kir.segment_fold" not in panels
    chosen = compiler.compile(source, exit="bangc", through="dsa@formed", text=True)
    assert b'mode = "panel-fold"' in chosen
    assert "__bang_conv" in json.loads(compiler.compile(source, exit="bangc"))["source"]
    bound = I.canonical_ir(online_attention_f32, dimensions={"B": 8, "Q": 128, "K": keys, "D": 32, "V": 32})
    assert "__bang_conv" in json.loads(compiler.compile(bound, exit="bangc"))["source"]
    # A strict prefix can have an empty first row.
    strict = source.replace(b'opcode = "le"', b'opcode = "lt"')
    assert strict != source
    assert b"kir.segment_fold" in compiler.compile(strict, exit="bangc", through="block@panels", text=True)


def test_private_read_planes_follow_bound_heads_and_aliases():
    from examples import online_attention_f32

    original, source = specialize("bangc", online_attention_f32, [(8, 128, 32)] * 4 + [None])
    # Exercise the private read windows on the general segmented path.
    cc = original.derive({"nodes": {"block": {"optimizations": {
        "levels/execution/block::inline-resident-segment": False}}}})
    supplied = cc.compile(source, exit="bangc", through="dsa@supplied", text=True)
    assert supplied.count(b'"dsa.transfer"') == 3
    assert b"memref.load" not in supplied
    assert supplied.count(b'"dsa.load_element"') > 3
    cc.compile_runtime(source, exit="bangc")
    opts = cc.configuration["exits"]["bangc"]["options"]
    opts["arguments"][0]["alias_group"] = 3
    with cc.derive({"exits": {"bangc": {"options": opts}}}) as other:
        supplied = other.compile(source, exit="bangc", through="dsa@supplied", text=True)
        assert b"memref.load %arg0" in supplied


@pytest.mark.parametrize("element", ["bf16", "f16"])
def test_window_product_preserves_operand_precision_and_strided_supply(element):
    import re
    from examples import mamba_chunk_state

    shapes = [(1, 2048, 8, 128), (1, 2048, 32, 64), (1, 32, 8, 256),
              (1, 32, 8, 256), (1, 8, 32, 64, 128)]
    cc, _ = specialize("bangc", mamba_chunk_state, shapes)
    source = I.canonical_ir(mamba_chunk_state, dimensions={"Element": element})
    supplied = cc.compile(source, exit="bangc", through="dsa@supplied", text=True)
    if element == "bf16":
        # The final f32 -> f32 cast must not hide a mapped panel product.
        assert supplied.count(b'"dsa.panel_contract"') == 1
        assert supplied.count(b'"dsa.transpose_panel"') == 2
        assert supplied.count(b'"dsa.strided_transfer"') == 3
        assert b"memref.load" not in supplied
    else:
        # The BF16 panel contract must never claim an FP16 operand.
        assert b'"dsa.panel_contract"' not in supplied
        assert supplied.count(b'"dsa.strided_transfer"') == 2
        assert supplied.count(b'"dsa.transfer"') == 2
        assert b"elements = 32768" in supplied
        assert b"memref.load" not in supplied
        text = supplied.decode()
        # The scalar endpoint and the inner loop both read the same FP32
        # decay strip. Check provenance, indices and operand order.
        addr = re.findall(r'(%\w+) = "dsa.linear_address"\(%arg3,', text)
        assert len(addr) == 1
        local = re.search(rf'"dsa.transfer"\((%\w+), {addr[0]},', text)[1]
        assert re.search(rf'{local} = "dsa.local_alloc".*elements = 256 .*memref<\?xf32', text)
        last, current = re.findall(
            rf'(%\w+) = "dsa.load_element"\({local}, (%\w+)\).* -> f32', text)
        end = re.search(r'(%\w+) = arith.constant 255 : index', text)[1]
        k = re.search(r'scf.for (%\w+) = .* iter_args\(', text)[1]
        assert f"{last[1]} = arith.index_cast {end} : index to i64" in text
        assert f"{current[1]} = arith.index_cast {k} : index to i64" in text
        assert f"arith.subf {last[0]}, {current[0]} : f32" in text
        # Both strided inputs are FP16. Scaling rounds to FP16 before
        # extension into the FP32 product accumulator.
        transfers = [line for line in text.splitlines() if '"dsa.strided_transfer"' in line]
        assert all('memref<?xf16, "private">, memref<?xf16, "external">' in line
                   for line in transfers)
        rounded = re.findall(r'(%\w+) = arith.truncf %\w+ : f32 to f16', text)
        assert rounded and all(f"arith.extf {v} : f16 to f32" in text for v in rounded)
    assert b"arith.truncf" in supplied
    cc.compile_runtime(source, exit="bangc")


def test_guarded_score_recomputation_keeps_matching_fold_intervals():
    cc, source = specialize("mojo", row_entropy, [(64, 256), (64,)])
    opts = cc.configuration["exits"]["mojo"]["options"]
    opts.update(vector_bits=512, vector_registers=32, workers=8,
                l1_cache_bytes=49152, l2_cache_bytes=2**21)
    with cc.derive({"exits": {"mojo": {"options": opts}}, "nodes": {"cpu": {"decisions": {
            "levels/execution/cpu::ordered-owners": {"candidate": "shared-256x16-scores"}
    }}}}) as fixed:
        text = fixed.compile(source, exit="mojo", through="cpu@vectorized", text=True)
        assert b"cpu.window_branch" in text and b"cpu.buffer_load" in text
        fixed.compile_runtime(source, exit="mojo")


def test_initialized_dynamic_index_buffer_has_one_storage_object():
    from examples import bitonic_sort_rows

    cc, source = specialize("mojo", bitonic_sort_rows, [(4096, 256)] * 2)
    formed = cc.compile(source, exit="mojo", through="cpu@formed", text=True)
    assert formed.count(b"memref.alloca()") == 1
    assert b"memref<256xf32>" in formed and b'"cpu.buffer_load"' in formed
    assert b":258 = scf.while" not in formed


@pytest.mark.parametrize("backend,model", [("mojo", "cpu"), ("triton", "block"), ("bangc", "block")])
def test_unit_lower_solve_partitions_rhs_columns_not_row_dependencies(backend, model):
    from examples.recurrences.delta import unit_lower_solve

    cc, source = specialize(backend, unit_lower_solve, [(2, 8, 32, 64, 64), (2, 8, 32, 64, 256)])
    formed = cc.compile(source, exit=backend, through=model + "@formed", text=True)
    assert b"axes = array<i64: 0, 1, 2, 4>" in formed
    assert b"scf.for " in formed


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_joint_moment_requires_permission_and_an_internal_weight(backend):
    import re
    shape = (2, 3, 513, 128)
    cc, ir = specialize(backend, online_attention, [shape] * 4 + [None])
    name = "levels/execution/block::segment-partition"
    cc = cc.derive({"nodes": {"block": {"decisions": {name: {"candidate": "64x128"}}}}})
    stage = dict(exit=backend, through="block@segments", text=True)
    selected = cc.compile(ir, **stage)
    assert b"block.joint_moment" in selected and b"block.prefix_bound" in selected
    assert selected.count(b"scf.for ") == 1
    seeded = rb'"block.tile_dot"\([^,()]+, [^,()]+, [^,()]+\)'
    assert len(re.findall(seeded, selected)) == 2
    # Only the prefix is entirely visible. A peeled mixed segment
    # still needs its row and member guards.
    prefix = selected.split(b"scf.for ", 1)[1]
    first, second = prefix.split(b"scf.yield", 1)
    assert first.count(b"arith.select") < second.count(b"arith.select")
    off = cc.derive({"nodes": {"block": {"optimizations": {
        "levels/execution/block::joint-moment": False}}}})
    separate = off.compile(ir, **stage)
    assert b"block.prefix_bound" in separate and b"block.joint_moment" not in separate
    assert not re.search(seeded, separate)
    assert b"normalized = true" in ir
    unlicensed = cc.compile(ir.replace(b"normalized = true", b"normalized = false"), **stage)
    assert b"block.joint_moment" not in unlicensed
    # Perturb the right scale while preserving shape, types and permissions.
    a, b = ir.rsplit(b'opcode = "exp2"', 1)
    wrong_scale = cc.compile(a + b'opcode = "exp"' + b, **stage)
    assert b"block.joint_moment" not in wrong_scale
    # Role recovery is by values, independently of the names of record fields.
    renamed = ir.replace(b"denominator", b"total").replace(b"accumulator", b"weighted")
    assert b"block.joint_moment" in cc.compile(renamed, **stage)


@pytest.mark.parametrize("backend,width", [("mojo", 128), ("rvv", 16)])
def test_segment_bound_survives_cpu_task_selection(backend, width):
    import re
    cc, ir = specialize(backend, online_attention, [(1, 8, 1024, 64)] * 4 + [None])
    family = "levels/execution/cpu::"
    for bounded in (False, True):
        policy = {"optimizations": {family + "bound-projected-segments": bounded,
                                    family + "join-projected-moments": False},
                  "decisions": {family + "ordered-owners": {"candidate": "grain-256"}}}
        with cc.derive({"nodes": {"cpu": policy},
                        "exits": {backend: {"options": {"segment_width": width}}}}) as configured:
            program = configured.compile(ir, exit=backend, through="cpu@tasked", text=True).decode()
        # The step alone is insufficient: rounding a causal upper bound up
        # to the step still visits exactly the same set of segments.
        limits = re.findall(r"scf.for .*? to (%\w+) step %c" + str(width) + r"\b", program)
        assert limits
        for limit in limits:
            if bounded:
                assert re.search(rf"{limit} = arith.addi %\w+, %c1\b", program)
            else:
                assert limit == "%c1024"


@pytest.mark.parametrize("backend", ["mojo", "rvv", "bangc"])
def test_projected_segment_controls_are_independent(backend):
    import re

    cc, ir = specialize(backend, *PROGRAMS["causal"])
    node = "block" if backend == "bangc" else "cpu"
    family = "levels/execution/" + node + "::"
    seeded = rb'"kir.tensor_contract"\([^,()]+, [^,()]+, [^,()]+\)'
    args = dict(exit=backend, through=node + "@panels", text=True)
    for clamp in (False, True):
        for joint in (False, True):
            flags = {family + "bound-projected-segments": clamp,
                     family + "join-projected-moments": joint}
            with cc.derive({"nodes": {node: {"optimizations": flags}}}) as configured:
                result = configured.compile(ir, **args)
                assert (b"kir.segment_prefix" in result) == clamp
                assert bool(re.search(seeded, result)) == joint
    # A different merge is still a well-typed fold, but the scaled moment
    # proof must reject the replacement of addition by subtraction.
    start = ir.index(b'"kir.region_fold"')
    end = ir.index(b"normalized = true", start)
    position = ir.rindex(b'opcode = "add"', start, end)
    assert b"tensor<?x?xf32>" in ir[position:ir.index(b"\n", position)]
    wrong = ir[:position] + ir[position:].replace(b'opcode = "add"', b'opcode = "sub"', 1)
    assert not re.search(seeded, cc.compile(wrong, **args))
    assert not re.search(seeded, cc.compile(ir.replace(b"normalized = true", b"normalized = false"), **args))


@pytest.mark.parametrize("backend", ["triton", "cutile", "mojo", "rvv", "bangc"])
def test_an_unguarded_zero_dot_is_not_an_empty_summary(backend):
    import re
    cc, ir = specialize(backend, *PROGRAMS["causal"])
    # Drop only the guard on the local result. A dot with zero weights
    # and a NaN in the corresponding value now has a visible NaN.
    products = re.findall(rb'(%\w+) = "kir.tensor_contract"', ir)
    assert len(products) == 2
    packs = list(re.finditer(rb'"kir.pack"\(([^)]*)\)', ir))
    start, end = packs[1].span(1)
    unguarded = ir[:start] + ir[start:end].rsplit(b", ", 1)[0] + b", " + products[1] + ir[end:]
    if backend in ("mojo", "rvv", "bangc"):
        level = "block" if backend == "bangc" else "cpu"
        lowered = cc.compile(unguarded, exit=backend, through=level + "@panels", text=True)
        assert b"kir.segment_prefix" not in lowered
        assert not re.search(rb'"kir.tensor_contract"\([^,()]+, [^,()]+, [^,()]+\)', lowered)
        return
    lowered = cc.compile(unguarded, exit=backend, through="block@segments", text=True)
    assert b"block.tile_program" in lowered
    assert b"block.prefix_bound" not in lowered and b"block.joint_moment" not in lowered


@pytest.mark.parametrize("backend", ["triton", "cutile"])
@pytest.mark.parametrize("joint", [False, True])
def test_empty_local_moment_does_not_poison_a_valid_prefix(backend, joint):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from rvv_support import require_backend
    require_backend(backend)
    block = "levels/execution/block::"
    settings = {"nodes": {"block": {
        "optimizations": {block + "bound-segments": False, block + "joint-moment": joint},
        "decisions": {block + "segment-partition": {"candidate": "64x64"}}}}}
    fn = I.jit(online_attention, backend=backend, configuration=settings)
    q = torch.zeros((1, 2, 133, 64), device="cuda", dtype=torch.float16)
    k = torch.zeros_like(q)
    v = torch.ones_like(q)
    v[..., 64:, 0] = float("nan")
    actual = fn(q, k, v, 0.125)
    torch.testing.assert_close(actual[..., :64, :], torch.ones_like(actual[..., :64, :]))
    torch.testing.assert_close(actual[..., 64:, 1:], torch.ones_like(actual[..., 64:, 1:]))
    assert actual[..., 64:, 0].isnan().all()
