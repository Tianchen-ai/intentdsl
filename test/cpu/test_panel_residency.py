"""The cost report and the executed depth stride must name the same panels."""
import os
import shutil

import pytest
import intentdsl as I
from compiler_profiles import specialize
from examples.linalg.ops import gemm, ragged_gemm

# This module explicitly fixes one of the two BRGeMM implementations.
pytestmark = pytest.mark.usefixtures("require_brgemm")

CHOICE = "14x32x64-onednn-brgemm-f32-f32pack"
PACKED_FLOAT = "12x64x64-onednn-brgemm-f32-pack"


def config(capacity):
    return {"nodes": {"cpu": {"decisions": {"levels/execution/cpu::matrix-partition": {
                "candidate": CHOICE}}}},
            "exits": {"mojo": {"options": dict(
                workers=8, calibration="x86", vector_bits=512, vector_registers=32,
                l2_cache_bytes=capacity, l3_cache_bytes=104857600, onednn_runtime=True)}}}


def dense_panel(m, k, n, *, capacity=2 << 20, workers=8, strides=None, alias=False):
    cc, _ = specialize("mojo", gemm, [(m, k), (k, n), (m, n)])
    src = I.canonical_ir(gemm, dimensions=dict(Element="f32", M=m, K=k, N=n))
    cfg = config(capacity)
    cfg["exits"]["mojo"]["options"]["workers"] = workers
    if strides or alias:
        args = cc.configuration["exits"]["mojo"]["options"]["arguments"]
        if strides:
            args[2]["strides"] = strides
        if alias:
            args[2]["alias_group"] = args[0]["alias_group"]
        cfg["exits"]["mojo"]["options"]["arguments"] = args
    cfg["nodes"]["cpu"]["decisions"]["levels/execution/cpu::matrix-partition"]["candidate"] = PACKED_FLOAT
    return cc.derive(cfg), src


@pytest.mark.parametrize("strides,alias,direct", [
    ([1056, 1], False, True),
    ([1, 1056], False, False),
    ([1056, 1], True, False),
])
def test_publication_pitch_matches_result_storage_and_descriptor(strides, alias, direct):
    cc, src = dense_panel(1025, 1024, 1024, strides=strides, alias=alias)
    with cc:
        ir = cc.compile(src, exit="mojo", through="cpu@buffers", text=True)
        field = b"cpu.direct_result_pitch = 1056 : i64"
        assert (field in ir) == direct
        if direct:
            wrong = ir.replace(field, b"cpu.direct_result_pitch = 1024 : i64")
            with pytest.raises(I.CompilationError, match="direct product"):
                cc.compile(wrong, after="cpu@buffers", exit="mojo")
        code = cc.compile(ir, after="cpu@buffers", exit="mojo", through="mojo@realized", text=True)
        pitch = f"result_pitch = {1056 if direct else 0} : i64".encode()
        assert pitch in code
        assert (b"mojo_row.stack_alloc" not in code) == direct
        changed = code.replace(pitch, b"result_pitch = 1024 : i64")
        with pytest.raises(I.CompilationError, match="result pitch"):
            cc.compile(changed, after="mojo@realized", exit="mojo")


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("transpose", [False, True])
def test_direct_product_writes_only_live_rows_and_columns(transpose):
    import numpy as np
    from examples.linalg.ops import gemm_nt
    from rvv_support import rvv_machine
    if rvv_machine():
        pytest.skip("requires a CPU with oneDNN")
    m, k, n = 515, 512, 525
    rng = np.random.default_rng(742)
    a, b = (rng.integers(-3, 4, size=s).astype(np.float32) for s in ((m, k), (k, n)))
    rhs = b.T.copy() if transpose else b
    nodes = config(2 << 20)["nodes"]
    nodes["cpu"]["decisions"]["levels/execution/cpu::matrix-partition"]["candidate"] = PACKED_FLOAT
    fn = I.jit(gemm_nt if transpose else gemm, backend="mojo", configuration={"nodes": nodes})
    with fn.compilation_target(a, rhs) as driver:
        opts = driver.configuration["exits"]["mojo"]["options"]
        if not opts.get("onednn_runtime") or opts.get("vector_bits") != 512:
            pytest.skip("requires AVX512 and oneDNN BRGEMM")
    out = np.full((m, n + 19), np.nan, np.float32)
    sub = out[:, 5:5+n]
    call = fn.prepare(a, rhs, outputs=(sub,))
    assert "unsafe_stack_allocation" not in call.artifact.data["source"]
    assert "intent_brgemm_tile" in call.artifact.data["source"]
    call.execute()
    np.testing.assert_array_equal(sub, a @ b)
    assert np.isnan(out[:, :5]).all() and np.isnan(out[:, 5+n:]).all()


@pytest.mark.parametrize("n,capacity,workers,panels", [
    (1024, 2 << 20, 8, 2),
    (768, 2 << 20, 6, 2),
    (1024, 2 << 20, 6, 0),
    (1033, 2 << 20, 8, 0),
    (1024, 256 << 10, 8, 0),
])
def test_column_team_charges_each_packed_panel_once(n, capacity, workers, panels):
    cc, src = dense_panel(1025, 1024, n, capacity=capacity, workers=workers)
    with cc:
        ir, report = cc.compile(src, exit="mojo", through="cpu@buffers", text=True, explain=True)
        terms, = [e["details"]["terms"] for e in report["events"]
                  if e["action"] == "candidate" and e["details"]["candidate"] == PACKED_FLOAT]
        field = f"cpu.stationary_rhs_team = {workers} : i64".encode()
        assert (field in ir) == bool(panels)
        if not panels:
            assert "stationary_rhs_panels_per_worker" not in terms
            return
        assert terms["stationary_rhs_panels_per_worker"]["value"] == panels
        assert terms["stationary_rhs_bytes_per_worker"]["value"] == n * 1024 * 4 // workers
        wrong = ir.replace(field, b"cpu.stationary_rhs_team = 3 : i64")
        with pytest.raises(I.CompilationError, match="stationary RHS team"):
            cc.compile(wrong, after="cpu@buffers", exit="mojo")


@pytest.mark.parametrize("cache,group", [(1 << 20, 1), (3 << 19, 2), (2 << 20, 3), (4 << 20, 4)])
def test_shared_residency_decision_and_replay(cache, group):
    cc, src = specialize("mojo", gemm, [(4096, 4096), (4096, 14336), (4096, 14336)])
    with cc.derive(config(cache)) as c:
        ir, report = c.compile(src, exit="mojo", through="cpu@buffers", text=True, explain=True)
        terms, = [e["details"]["terms"] for e in report["events"]
                  if e["action"] == "candidate" and e["details"]["candidate"] == CHOICE]
        assert terms["stream_column_group"]["value"] == group
        sweeps = (56 + group - 1) // group
        assert terms["stream_lhs_sweeps"]["value"] == sweeps
        converted = (sweeps * 4096 + 56 * 32) * 4096
        assert terms["stream_conversions_per_worker"]["value"] == converted
        assert terms["stream_writes_per_worker"]["value"] == 4 * converted
        assert terms["shared_pack_bytes"]["value"] == 0
        size = 4 * (14 * 4112 + group * 4096 * 32)
        assert terms["stream_workspace_bytes"]["value"] == size
        assert f"cpu.column_group = {group} ".encode() in ir
        field = f"cpu.stream_panel_group = {group} ".encode()
        assert field in ir
        lowered = c.compile(ir, after="cpu@buffers", exit="mojo", through="mojo@realized", text=True)
        assert f'"mojo_row.host_alloc"(%c{group * 4096 * 32})'.encode() in lowered
        for damaged in (ir.replace(field, b"cpu.stream_panel_group = 5 "),
                        ir.replace(b", " + field + b": i64", b"")):
            assert damaged != ir
            with pytest.raises(I.CompilationError, match="streamed panel grouping"):
                c.compile(damaged, after="cpu@buffers", exit="mojo",
                          through="mojo@realized", text=True)


def test_ragged_panels_charge_each_bank_but_only_one_partitioned_left_input():
    m, n, k, banks = 8192, 4096, 4096, 8
    cc, src = specialize("mojo", ragged_gemm, [(m, k), (banks + 1,), (banks, k, n), (m, n)])
    cfg = config(2 << 20)
    with cc.derive(cfg) as c:
        ir, report = c.compile(src, exit="mojo", through="cpu@buffers", text=True, explain=True)
        terms, = [e["details"]["terms"] for e in report["events"]
                  if e["action"] == "candidate" and e["details"]["candidate"] == CHOICE]
        assert terms["stream_lhs_sweeps"]["value"] == 6
        assert terms["stream_conversions_per_worker"]["value"] == k * (6 * m + banks * n // 8)
        assert terms["stream_workspace_bytes"]["value"] == 4 * (14 * 4112 + 3 * k * 32)
        assert b"cpu.stream_panel_group = 3 " in ir
        assert terms["shared_pack_bytes"]["value"] == 0
    del cfg["exits"]["mojo"]["options"]["l2_cache_bytes"]
    with cc.derive(cfg) as c:
        assert b"cpu.stream_panel_group" not in c.compile(
            src, exit="mojo", through="cpu@buffers", text=True)


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
def test_streamed_bank_offsets_empty_negative_clipped_and_partial_tiles():
    import numpy as np
    from rvv_support import rvv_machine
    if rvv_machine():
        pytest.skip("requires a CPU with oneDNN")
    rng = np.random.default_rng(6044)
    m, k, n = 519, 512, 291
    a = rng.integers(-2, 3, (m, k)).astype("f2")
    b = rng.integers(-2, 3, (4, k, n)).astype("f2")
    cuts = np.empty(10, np.int32)[::2]
    cuts[:] = (0, 0, 1, 19, m)
    fn = I.jit(ragged_gemm, backend="mojo", configuration={"nodes": config(2 << 20)["nodes"]})
    with fn.compilation_target(a, cuts, b) as driver:
        opts = driver.configuration["exits"]["mojo"]["options"]
        if not opts.get("onednn_runtime") or opts.get("vector_bits") != 512:
            pytest.skip("requires AVX-512 and oneDNN")
    for endpoints in ((0, 0, 1, 19, m), (-628, 137, 137, -30, m + 7),
                      (11, 11, 11, 11, 11), (5, 5, 519, 519, 519)):
        cuts[:] = endpoints
        ref = np.full((m, n), -3.5, dtype="f2")
        got = ref.copy()
        for i, (lo, hi) in enumerate(zip(endpoints, endpoints[1:])):
            ref[lo:hi] = a[lo:hi].astype("f") @ b[i].astype("f")
        fn(a, cuts, b, outputs=[got])
        np.testing.assert_array_equal(got, ref)


def test_column_interval_limits_reuse_on_small_grids():
    cc, src = specialize("mojo", gemm, [(1024, 512), (512, 257), (1024, 257)])
    with cc.derive(config(2 << 20)) as c:
        ir = c.compile(src, exit="mojo", through="cpu@buffers", text=True)
        assert b"cpu.stream_panel_group = 2 " in ir


def test_unprobed_cache_does_not_assume_panel_residency():
    cc, src = specialize("mojo", gemm, [(4096, 4096), (4096, 14336), (4096, 14336)])
    cfg = config(1)
    del cfg["exits"]["mojo"]["options"]["l2_cache_bytes"]
    with cc.derive(cfg) as c:
        _, report = c.compile(src, exit="mojo", through="cpu@buffers", text=True, explain=True)
        terms, = [e["details"]["terms"] for e in report["events"]
                  if e["action"] == "candidate" and e["details"]["candidate"] == CHOICE]
        assert terms["stream_column_group"]["value"] == 2
        assert terms["operand_bytes_per_worker"]["value"] > 56 * 32 * 4096 * 4 * 290


def test_contiguous_depth_transpose_reads_a_single_source_panel():
    from examples.linalg.ops import gemm_nt
    cc, src = specialize("mojo", gemm_nt, [(2048, 2048)] * 3)
    with cc.derive(config(2 << 20)) as c:
        ir, report = c.compile(src, exit="mojo", through="cpu@buffers", text=True, explain=True)
        terms, = [e["details"]["terms"] for e in report["events"]
                  if e["action"] == "candidate" and e["details"]["candidate"] == CHOICE]
        assert b"cpu.transpose_panel" in ir
        assert terms["strided_column_bytes"]["value"] == 0


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
def test_streaming_row_and_column_tails():
    import numpy as np
    from rvv_support import rvv_machine
    if rvv_machine():
        pytest.skip("requires a CPU with oneDNN")
    rng = np.random.default_rng(37)
    a, b = (rng.integers(-2, 3, size=s).astype(np.float16)
            for s in ((519, 512), (512, 1301)))
    fn = I.jit(gemm, backend="mojo", configuration={"nodes": config(2 << 20)["nodes"]})
    with fn.compilation_target(a, b) as driver:
        opts = driver.configuration["exits"]["mojo"]["options"]
        if not opts.get("onednn_runtime") or opts.get("vector_bits") != 512:
            pytest.skip("requires AVX-512 and oneDNN")
    np.testing.assert_array_equal(fn(a, b), (a.astype(np.float32) @ b).astype(np.float16))
