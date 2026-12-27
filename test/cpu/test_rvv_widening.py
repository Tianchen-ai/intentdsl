"""Signed, register-resident matrix products must preserve the enclosing panel ABI."""
import json

import numpy as np
import pytest

import intentdsl as I
from examples.quantization.ops import int8_gemm
from intentdsl.native import CompilationError
from rvv_support import require_rvv, vector_options


@I.kernel
def signed_product(x: I.In[I.i8, ("M", "K")], w: I.In[I.i8, ("K", "N")],
                   out: I.Out[I.i32, ("M", "N")]):
    out[:, :] = I.contract(x[:, :], w[:, :], axes=((1,), (0,)), acc=I.i32)


def local(fn=int8_gemm, m=128, k=257, n=128, **options):
    shapes = [(m, k), (k, n), *(([(n,)]) if fn is int8_gemm else []), (m, n)]
    args = [dict(shape=shape, strides=[shape[1], 1] if len(shape) == 2 else [1],
                 alias_group=i) for i, shape in enumerate(shapes)]
    return I.Compiler(configuration={"exits": {"rvv": {
        "options": vector_options(arguments=args, **options)}}})


@pytest.mark.parametrize("bits", [128, 256])
@pytest.mark.parametrize("groups", [1, 2, 4])
@pytest.mark.parametrize("fn", [int8_gemm, signed_product])
def test_widening_uses_one_shared_signed_strip_and_probed_groups(bits, groups, fn):
    root = I.canonical_ir(fn)
    with local(fn, vector_bits=bits, max_lmul_eighths=groups * 8) as cc:
        body = cc.compile(root, exit="rvv", through="rvv@realized", text=True)
        text = json.loads(cc.compile(root, exit="rvv"))["source"]
    assert b'"rvv_host.task_widening_products"' in body
    assert b'exits/rvv::signed-widening-products' in body
    assert f"__riscv_vwmacc_vx_i32m{groups}" in text and "__riscv_vsext_vf2_i16" in text
    assert "__riscv_vlse8" in text and "col += vl" in text
    assert "vwmacc_vx_i16" not in text


@pytest.mark.parametrize("extra", [dict(register_products=False), dict(vector_registers=16),
                                   dict(max_lmul_eighths=4)])
def test_register_pressure_or_disabled_products_stay_portable(extra):
    with local(**extra) as cc:
        src = json.loads(cc.compile(I.canonical_ir(int8_gemm), exit="rvv"))["source"]
        assert "__riscv_vwmacc" not in src


def test_replay_rejects_bad_shape_budget_and_extension():
    with local() as cc, local(max_lmul_eighths=8) as small:
        ir = cc.compile(I.canonical_ir(int8_gemm), exit="rvv", through="rvv@realized", text=True)
        assert b"lmul = 4" in ir
        # Establish that the unmodified IR reaches emission. A parse error
        # on every module would otherwise satisfy the rejection checks below.
        resumed = json.loads(cc.compile(ir, exit="rvv", after="rvv@realized"))
        assert "__riscv_vwmacc" in resumed["source"]
        for driver, invalid, reason in (
            (small, ir, "RVV register budget"),
            (cc, ir.replace(b"depth = 257 ", b"depth = 256 "), "complete signed byte panels"),
            (cc, ir.replace(b"lmul = 4 ", b"lmul = 3 "), "legal widening LMUL"),
            (cc, ir.replace(b"accumulator_type = i32", b"accumulator_type = f32"),
             "unsupported accumulator type"),
        ):
            assert driver is small or invalid != ir
            with pytest.raises(CompilationError, match=reason):
                driver.compile(invalid, exit="rvv", after="rvv@realized")
        before = cc.compile(I.canonical_ir(int8_gemm), exit="rvv", through="cpu@vectorized", text=True)
        changed = before.replace(b"arith.extsi", b"arith.extui")
        assert before != changed
        after = cc.compile(changed, after="cpu@vectorized", exit="rvv", through="rvv@realized", text=True)
        assert b"task_widening_products" not in after


@pytest.mark.parametrize("fn", [int8_gemm, signed_product])
@pytest.mark.parametrize("shape", [(1, 129, 128), (8, 257, 128), (11, 65, 73)])
def test_signed_endpoint_rows_and_tails(fn, shape):
    require_rvv()
    m, k, n = shape
    rng = np.random.default_rng(873)
    x = rng.integers(-128, 128, (m, k), dtype=np.int8)
    w = rng.integers(-128, 128, (k, n + 3), dtype=np.int8)[:, 1:n+1]
    bias = rng.integers(-2048, 2048, (n,), dtype=np.int32)
    x[0] = -128
    w[:, 0] = -128
    w[:, 1] = 127
    expected = x.astype(np.int32) @ w.astype(np.int32)
    inputs = (x, w)
    if fn is int8_gemm:
        expected += bias
        inputs += (bias,)
    np.testing.assert_array_equal(I.jit(fn, backend="rvv")(*inputs), expected)
