"""The microkernel only observes physical, contiguous BF16 rows."""
import json
import os
import shutil

import pytest

import intentdsl as I
from compiler_profiles import specialize
from examples.linalg.layouts import batched_gemm_tn, batched_gemm_tt
from rvv_support import rvv_machine


@I.kernel(fast_math=False)
def strict_left(a: I.In[I.bf16, ("B", "K", "M")], b: I.In[I.bf16, ("B", "K", "N")],
                c: I.Out[I.bf16, ("B", "M", "N")]):
    c[:, :, :] = I.cast(I.matmul(a[:, :, :], b[:, :, :], transpose_lhs=True, acc=I.f32), I.bf16)


NATIVE = "32x64x64-onednn-brgemm-bf16"
FIXED = {"nodes": {"cpu": {"decisions": {
    "levels/execution/cpu::matrix-partition": {"candidate": NATIVE}}}}}


def build(fn, stride=1, *, forced=False):
    b, m, n, k = 4, 192, 512, 256
    rhs = (b, n, k) if fn is batched_gemm_tt else (b, k, n)
    cc, src = specialize("mojo", fn, [(b, k, m), rhs, (b, m, n)])
    args = cc.configuration["exits"]["mojo"]["options"]["arguments"]
    args[0]["strides"] = [k * m * stride, m * stride, stride]
    opts = dict(arguments=args, workers=8, calibration="x86", vector_bits=512,
                vector_registers=32, onednn_runtime=True, amx_bf16=True, avx512_bf16=True,
                l1_cache_bytes=49152, l2_cache_bytes=2097152)
    return cc.derive(dict(exits={"mojo": {"options": opts}}, **(FIXED if forced else {}))), src


@pytest.mark.parametrize("fn", [batched_gemm_tn, batched_gemm_tt])
@pytest.mark.usefixtures("require_brgemm")
def test_transpose_precedes_native_product_and_charges_both_sides(fn):
    cc, src = build(fn, forced=True)
    with cc:
        ir, report = cc.compile(src, exit="mojo", through="cpu@buffers", text=True, explain=True)
        assert b"cpu.transpose_lhs" in ir and b'transpose-lhs-u16' in ir
        assert b"pack-vnni" in ir and b"widen-lhs-f32" not in ir
        selected, = [e["details"] for e in report["events"] if e["action"] == "candidate"
                     and e["details"]["candidate"] == NATIVE]
        assert selected["terms"]["transpose_left_bytes"]["value"] == 4 * 192 * 256 * 4
        host = json.loads(cc.compile(ir, exit="mojo", after="cpu@buffers"))["host"]
        assert "pack_transpose_u16_panel(" in host
        assert "widen_bf16_span(" not in host
        for old, new in [(b", cpu.transpose_lhs", b""),
                         (b"row_stride = 256 ", b"row_stride = 128 "),
                         (b"elements = 196608 ", b"elements = 196607 "),
                         (b"transpose-lhs-u16", b"widen-lhs-f32"),
                         (b'kir.bf16_dot = "native"', b'kir.bf16_dot = "fp32-product"')]:
            damaged = ir.replace(old, new)
            assert damaged != ir
            with pytest.raises(I.CompilationError):
                cc.compile(damaged, after="cpu@buffers", exit="mojo")


@pytest.mark.parametrize("fn,stride", [(batched_gemm_tn, 2), (strict_left, 1)])
def test_transpose_requires_contiguous_rows_and_native_permission(fn, stride):
    cc, src = build(fn, stride)
    with cc:
        body = cc.compile(src, exit="mojo", through="cpu@buffers", text=True)
        assert b"cpu.transpose_lhs" not in body
    cc, src = build(fn, stride, forced=True)
    if fn is strict_left:
        # The strict program never enters the matrix decision family.
        # A selection in that family cannot authorize a native product.
        with cc:
            package, report = cc.compile(src, exit="mojo", explain=True)
            assert all(d["family"].endswith("::ordered-owners") for d in report["decisions"])
            assert not json.loads(package)["onednn"]
        return
    with cc, pytest.raises(I.CompilationError):
        cc.compile(src, exit="mojo")


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("fn", [batched_gemm_tn, batched_gemm_tt])
def test_packed_bank_pitch_and_both_edges(fn, has_brgemm):
    torch = pytest.importorskip("torch")
    if rvv_machine():
        pytest.skip("requires x86 oneDNN")
    gen = torch.Generator().manual_seed(772)
    a = torch.randint(-2, 3, (3, 128, 80), generator=gen).bfloat16()[..., :73]
    w = torch.randint(-2, 3, (3, 128, 65), generator=gen).bfloat16()
    rhs = w if fn is batched_gemm_tn else w.mT.contiguous()
    kernel = I.jit(fn, backend="mojo", configuration=FIXED)
    with kernel.compilation_target(a, rhs) as driver:
        opts = driver.configuration["exits"]["mojo"]["options"]
        if not opts.get("onednn_runtime") or not opts.get("amx_bf16"):
            pytest.skip("requires oneDNN and AMX BF16")
    if not has_brgemm:
        # An explicit selection must reach the author as an error, never as a fallback.
        with pytest.raises(ValueError, match=f"unavailable candidate {NATIVE}.*onednn:") as exc:
            kernel(a, rhs)
        assert isinstance(exc.value.__cause__, I.CompilationError)
        return
    torch.testing.assert_close(kernel(a, rhs), (a.float().mT @ w.float()).bfloat16(), rtol=0, atol=0)
