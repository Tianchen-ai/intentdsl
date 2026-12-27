"""Paired products share loads but keep two complete, distinct FP32 sums."""
import json
import math

import pytest

import examples
import intentdsl as I
from test_elementwise_lowering import compiler, target_options
from intentdsl.native import CompilationError


@I.kernel
def sum_projections(x: I.In[I.f16, ("M", "K")],
                    a: I.In[I.f16, ("K", "N")],
                    b: I.In[I.f16, ("K", "N")],
                    result: I.Out[I.f32, ("M", "N")]):
    left = I.matmul(x[:, :], a[:, :], acc=I.f32)
    right = I.matmul(x[:, :], b[:, :], acc=I.f32)
    result[:, :] = left + right


@I.kernel
def distinct_sources(x: I.In[I.f16, ("M", "K")],
                     y: I.In[I.f16, ("M", "K")],
                     a: I.In[I.f16, ("K", "N")],
                     b: I.In[I.f16, ("K", "N")],
                     result: I.Out[I.f32, ("M", "N")]):
    left = I.matmul(x[:, :], a[:, :], acc=I.f32)
    right = I.matmul(y[:, :], b[:, :], acc=I.f32)
    result[:, :] = left + right


@pytest.mark.parametrize("op", [examples.gated_dual_gemm, sum_projections])
@pytest.mark.parametrize("m,k,n", [(4096, 4096, 64), (137, 259, 39)])
def test_pair_keeps_both_matrix_accumulators_on_device(op, m, k, n):
    root = I.canonical_ir(op)
    cfg = options("bangc", (m, k), (k, n), (k, n), (m, n))
    for shared in (False, True):
        cfg["nodes"] = {"block": {
            "optimizations": {"levels/execution/block::shared-input": shared},
            "decisions": {"levels/execution/block::contraction": {"candidate": "128x64x256"}},
        }}
        with compiler().derive(cfg) as cc:
            ir = cc.compile(root, exit="bangc", through="dsa@supplied", text=True)
            assert ir.count(b'"dsa.panel_contract"') == 2
            assert ir.count(b'"dsa.transpose_panel"') == 2
            reads = [line for line in ir.splitlines() if b'transfer"(' in line and
                     b'async = true' in line and b'"external"' in line]
            assert len(reads) == (3 if shared else 4)
            assert sum(b'memref<32768xf16, "private">' in line for line in reads) == (1 if shared else 2)
            src = json.loads(cc.compile_runtime(root, exit="bangc")[0])["source"]
            assert "exp_init_cells(" not in src
            assert src.count("GDRAM2NRAM") == (3 if shared else 4)
            assert src.count("__bang_conv_partial(") == 2
            assert src.count("NRAM2GDRAM") == 1
            assert ("vec_bitselect_sv(" in src) == (op is examples.gated_dual_gemm)


def settings(target, enabled):
    tile = "64x32x32" if target == "triton" else "64x128x64"
    return {"nodes": {"block": {
        "optimizations": {"levels/execution/block::shared-input": enabled},
        "decisions": {"levels/execution/block::contraction": {"candidate": tile}},
    }}}


def options(target, *shapes):
    args = [dict(shape=list(s), strides=[math.prod(s[j+1:]) for j in range(len(s))],
                 alias_group=i) for i, s in enumerate(shapes)]
    return {"exits": {target: {"options": dict(target_options(target), arguments=args)}}}


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("op", [examples.gated_dual_gemm, sum_projections])
def test_reuse_read(target, enabled, op):
    config = {**options(target, (71, 131), (131, 129), (131, 129), (71, 129)),
              **settings(target, enabled)}
    ir = I.canonical_ir(op)
    with compiler().derive(config) as cc:
        formed = cc.compile(ir, exit=target, through="block@formed", text=True).decode()
        source = json.loads(cc.compile_runtime(ir, exit=target)[0])["source"]
    assert formed.count('"block.contract"') == 2
    assert "block.combine_matrices" in formed
    assert ("block.shared_input" in formed) == enabled
    assert source.count(" in range(") == (1 if enabled else 2)
    assert source.count("tl.dot(" if target == "triton" else "ct.mma(") == 2
    assert source.count(".load(v0") == (1 if enabled else 2)


def test_distinct_views_cannot_be_reused():
    config = options("triton", (32, 64), (32, 64), (64, 32), (64, 32), (32, 32))
    with compiler().derive(config) as cc:
        formed = cc.compile(I.canonical_ir(distinct_sources), exit="triton",
                            through="block@formed", text=True).decode()
    assert "block.combine_matrices" not in formed


@pytest.mark.parametrize("slot", [1, 2, 3])
def test_strided_columns_do_not_use_contiguous_transfers(slot):
    config = options("mojo", (64, 64), (64, 64), (64, 64), (64, 64))
    config["exits"]["mojo"]["options"]["arguments"][slot]["strides"] = [1, 64]
    with compiler().derive(config) as cc:
        ir = cc.compile(I.canonical_ir(sum_projections), exit="mojo",
                        through="cpu@panels", text=True)
    assert b"cpu.combine_matrices" not in ir


@pytest.mark.parametrize("target", ["mojo", "rvv"])
@pytest.mark.parametrize("n", [4, 19, 32])
@pytest.mark.parametrize("enabled", [False, True])
def test_cpu_combines_only_complete_projections(target, n, enabled):
    settings = options(target, (15, 35), (35, n), (35, n), (15, n))
    settings["nodes"] = {"cpu": {"optimizations": {
        "levels/execution/cpu::shared-input": enabled}}}
    with compiler().derive(settings) as cc:
        source = I.canonical_ir(examples.gated_dual_gemm)
        formed = cc.compile(source, exit=target, through="cpu@formed", text=True)
        packet = cc.compile(source, exit=target, through="cpu@vectorized", text=True)
        assert b"cpu.projection_row" in formed
        assert packet.count(b"memref.load %arg0") == (1 if enabled else 2)
        assert packet.count(b"vector.transfer_read") == packet.count(b"vector.fma") >= 2
        assert packet.count(b"vector.transfer_write") * 2 == packet.count(b"vector.fma")
        cc.compile_runtime(source, exit=target)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("op", [examples.gated_dual_gemm, sum_projections])
@pytest.mark.parametrize("m,k,n", [(128, 35, 19), (256, 129, 256)])
def test_cpu_paired_tail_and_epilogue(op, enabled, m, k, n):
    import numpy as np
    from rvv_support import rvv_machine
    import shutil

    target = "rvv" if rvv_machine() else "mojo"
    if target == "mojo" and not shutil.which("mojo"):
        pytest.skip("Mojo SDK unavailable")
    rng = np.random.default_rng(712)
    x, a, b = (rng.normal(0, .125, size=shape).astype(np.float16)
               for shape in ((m, k), (k, n), (k, n)))
    lhs, rhs = x.astype(np.float64) @ a, x.astype(np.float64) @ b
    expected = np.maximum(lhs, 0) * rhs if op is examples.gated_dual_gemm else lhs + rhs
    cfg = {"nodes": {"cpu": {"optimizations": {"levels/execution/cpu::shared-input": enabled}}}}
    actual = I.jit(op, backend=target, configuration=cfg)(x, a, b)
    np.testing.assert_allclose(actual, expected, atol=3e-5, rtol=1e-3)


@pytest.mark.parametrize("columns,budget,packed", [
    (512, 2**21, True), (511, 2**21, False), (512, 2**15, False)])
def test_packing_requires_resident_complete_groups(columns, budget, packed):
    config = options("mojo", (1024, 1024), (1024, columns), (1024, columns), (1024, columns))
    config["exits"]["mojo"]["options"].update(
        vector_bits=512, vector_registers=32, workers=8, l2_cache_bytes=budget)
    with compiler().derive(config) as cc:
        program = I.canonical_ir(sum_projections)
        ir = cc.compile(program, exit="mojo", through="cpu@vectorized", text=True)
        assert ir.count(b"memref.alloca") == (4 if packed else 0)
        assert (b"cpu.paired_panel" in ir) == packed
        cc.compile_runtime(program, exit="mojo")


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("m,k,n", [(512, 512, 256), (1024, 2048, 1024), (2048, 4096, 4096)])
def test_identical_packing_for_both_private_implementations(m, k, n, shared, has_brgemm):
    cfg = options("mojo", (m, k), (k, n), (k, n), (m, n))
    cfg["nodes"] = {"cpu": {"optimizations": {"levels/execution/cpu::shared-input": shared}}}
    shapes = []
    for call in (False, True):
        cfg["exits"]["mojo"]["options"].update(
            vector_bits=512, vector_registers=32, workers=8, l2_cache_bytes=2097152,
            onednn_runtime=True, panel_brgemm=call)
        with compiler().derive(cfg) as cc:
            src = I.canonical_ir(examples.gated_dual_gemm)
            ir = cc.compile(src, exit="mojo", through="cpu@vectorized", text=True)
            pkg = json.loads(cc.compile(src, exit="mojo"))
            call = call and has_brgemm
            assert ir.count(b"cpu.prepared_accumulate") == (2 if call else 0)
            assert ir.count(b"cpu.register_panel") == (0 if call else 2)
            assert pkg["source"].count('external_call["intent_brgemm_tile"') == (2 if call else 0)
            loads = [s for s in ir.splitlines() if b"vector.transfer_read %arg0[" in s]
            assert len(loads) == (1 if shared else 2)
            shapes.append(ir.split(b"cpu.paired_panel = ")[1].split(b">")[0])
    assert shapes[0] == shapes[1]


@pytest.mark.parametrize("op", [examples.gated_dual_gemm, sum_projections])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("prepared", [False, True])
def test_two_additive_accumulators_survive_all_slabs(op, shared, prepared):
    import numpy as np
    import shutil
    from rvv_support import rvv_machine
    if rvv_machine() or not shutil.which("mojo"):
        pytest.skip("requires Mojo")
    rng = np.random.default_rng(68)
    x, a, b = (rng.integers(-2, 3, size=s).astype(np.float16)
               for s in ((512, 512), (512, 256), (512, 256)))
    # Seed a channel that cancels after the first slab. An epilogue
    # placed inside the K loop would destroy this cancellation.
    x[0] = 1
    a[:256, 0] = -1
    a[256:, 0] = 1
    first, second = x.astype(np.float32) @ a, x.astype(np.float32) @ b
    reference = ((np.maximum(first, 0) * second).astype(np.float16)
                 if op is examples.gated_dual_gemm else first + second)
    cfg = {"nodes": {"cpu": {"optimizations": {"levels/execution/cpu::shared-input": shared}}},
           "exits": {"mojo": {"options": {"pack_projections": True, "panel_brgemm": prepared}}}}
    np.testing.assert_array_equal(I.jit(op, backend="mojo", configuration=cfg)(x, a, b), reference)


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("op", [sum_projections, examples.gated_dual_gemm])
@pytest.mark.parametrize("columns", [4, 8, 11])
def test_rvv_outer_product_packets(shared, op, columns):
    for use_local in (False, True):
        cfg = options("rvv", (128, 131), (131, columns), (131, columns), (128, columns))
        cfg["exits"]["rvv"]["options"].update(
            vector_bits=256, workers=1, calibration="k1", register_products=use_local)
        cfg["nodes"] = {"cpu": {"optimizations": {"levels/execution/cpu::shared-input": shared}}}
        with compiler().derive(cfg) as cc:
            source = I.canonical_ir(op)
            text = cc.compile(source, exit="rvv", text=True, through="rvv@realized")
            body = json.loads(cc.compile_runtime(source, exit="rvv")[0])["source"]
        expected = (1 if shared else 2) if use_local and columns != 11 else 0
        assert text.count(b'"rvv_host.task_register_products"') == expected
        assert body.count("k < 131; ++k") == expected
        assert ("__riscv_vfwmacc_vf_f32m1" in body) == bool(expected)
        joined = use_local and shared and columns == 4
        assert ("__riscv_vslideup_vx_f16mf2_tu" in body) == joined
        assert ("__riscv_vslidedown_vx_f32m1" in body) == joined


def stream_config(n=4, k=1027, bits=256, shared=True, **options_override):
    cfg = options("rvv", (64, k), (k, n), (k, n), (64, n))
    cfg["exits"]["rvv"]["options"].update(
        vector_bits=bits, calibration="k1", workers=1, **options_override)
    cfg["nodes"] = {"cpu": {"optimizations": {"levels/execution/cpu::shared-input": shared}}}
    return cfg


@pytest.mark.parametrize("bits", [128, 256])
@pytest.mark.parametrize("n,rows,lmul", [(1, 4, 2), (2, 4, 1), (4, 2, 1)])
@pytest.mark.parametrize("shared", [False, True])
def test_k_packet_resources_and_layout(bits, n, rows, lmul, shared):
    with compiler().derive(stream_config(n=n, bits=bits, shared=shared)) as cc:
        program = I.canonical_ir(sum_projections)
        ir = cc.compile(program, exit="rvv", through="rvv@realized", text=True)
        body = json.loads(cc.compile_runtime(program, exit="rvv")[0])["source"]
    assert ir.count(b'intent.implementation = "exits/rvv::register-products"') == (1 if shared else 2)
    assert f"stream_rows = {rows} ".encode() in ir and f"lmul = {lmul} ".encode() in ir
    assert f"__riscv_vfwmacc_vv_f32m{lmul}_tu" in body and "__riscv_vfredusum" in body
    assert " + k, vl)" in body and "__riscv_vslideup" not in body
    if n > 1:
        assert f"__riscv_vlseg{n}e16" in body


def test_k_order_requires_an_independent_numeric_grant():
    with compiler().derive(stream_config()) as cc:
        program = I.canonical_ir(sum_projections)
        ir = cc.compile(program, exit="rvv", through="cpu@panels", text=True)
        flags = b"fastmath<reassoc,contract>"
        assert ir.count(flags) == 2
        for replacement in (b"fastmath<contract>", b"fastmath<reassoc>"):
            body = cc.compile(ir.replace(flags, replacement), exit="rvv", after="cpu@panels",
                              through="rvv@realized", text=True)
            assert (b"task_register_products" in body) == (replacement == b"fastmath<contract>")
            assert b"stream_rows = 2 " not in body
        with pytest.raises(CompilationError):
            cc.compile(ir.replace(flags, b"fastmath<contract>", 1), exit="rvv",
                       after="cpu@panels", through="rvv@realized")


def test_stream_replay_rejects_invalid_geometry_or_numeric_policy():
    with compiler().derive(stream_config()) as cc:
        ir = cc.compile(I.canonical_ir(sum_projections), exit="rvv",
                        through="rvv@realized", text=True)
        assert cc.compile(ir, exit="rvv", after="rvv@realized")
        for old, new, reason in (
            (b"stream_rows = 2 ", b"stream_rows = 3 ", "regroupable widening dot tile"),
            (b"lmul = 1 ", b"lmul = 2 ", "RVV register budget"),
            (b"reassoc_dot = true", b"reassoc_dot = false", "regroupable widening dot tile"),
            (b"accumulator_type = f32", b"accumulator_type = f16", "unsupported accumulator type"),
        ):
            assert old in ir
            with pytest.raises(CompilationError, match=reason):
                cc.compile(ir.replace(old, new), exit="rvv", after="rvv@realized")


@pytest.mark.parametrize("slot,pitch", [(0, [2054, 2]), (1, [5, 1]), (2, [7, 1])])
def test_strided_k_does_not_form_dense_streams(slot, pitch):
    cfg = stream_config()
    cfg["exits"]["rvv"]["options"]["arguments"][slot]["strides"] = pitch
    with compiler().derive(cfg) as cc:
        src = json.loads(cc.compile_runtime(I.canonical_ir(sum_projections), exit="rvv")[0])["source"]
    assert "__riscv_vlseg" not in src


@pytest.mark.parametrize("op", [sum_projections, examples.gated_dual_gemm])
@pytest.mark.parametrize("n", [1, 2, 4])
def test_stream_tails_keep_the_full_partial_sums(op, n):
    import numpy as np
    from rvv_support import require_rvv
    require_rvv()
    # Small integral products are exact in both groupings. The final
    # three contributors must not destroy the preceding complete packets.
    rng = np.random.default_rng(781)
    x, a, b = (rng.integers(-2, 3, size=shape).astype(np.float16)
               for shape in ((64, 1027), (1027, n), (1027, n)))
    lhs, rhs = x.astype(np.float32) @ a, x.astype(np.float32) @ b
    expected = (np.maximum(lhs, 0) * rhs).astype(np.float16) if op is examples.gated_dual_gemm else lhs + rhs
    for shared in (False, True):
        cfg = {"nodes": {"cpu": {"optimizations": {"levels/execution/cpu::shared-input": shared}}}}
        y = I.jit(op, backend="rvv", configuration=cfg)(x, a, b)
        np.testing.assert_array_equal(y, expected)


def test_half_multiply_requires_native_widening_support():
    cfg = options("rvv", (64, 129), (129, 4), (129, 4), (64, 4))
    cfg["exits"]["rvv"]["options"]["features"] = ["v"]
    with compiler().derive(cfg) as cc:
        src = json.loads(cc.compile_runtime(I.canonical_ir(sum_projections), exit="rvv")[0])["source"]
    assert "__riscv_vfmacc_vf_f32m1" in src and "__riscv_vfwmacc_vf_f32m1" not in src


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("enabled", [True, False])
def test_device_projection_tail(target, enabled):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("triton" if target == "triton" else "cuda.tile")
    x, a, b = (torch.randn(shape, dtype=torch.float16, device="cuda") * .125
               for shape in ((71, 131), (131, 129), (131, 129)))
    lhs, rhs = x.double() @ a.double(), x.double() @ b.double()
    for op, expected in ((examples.gated_dual_gemm, (lhs.clamp_min(0) * rhs).half()),
                         (sum_projections, (lhs + rhs).float())):
        output = I.jit(op, backend=target, configuration=settings(target, enabled)).run(x, a, b)
        torch.testing.assert_close(output, expected, atol=1e-4, rtol=1e-3)
