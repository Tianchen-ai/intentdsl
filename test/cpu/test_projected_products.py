"""Visible output transforms and ordered split updates over a private product."""
import json
import math
import os
import shutil

import pytest

import intentdsl as I
from intentdsl.native import CompilationError
from examples.linalg.streams import residual_projection
from examples.quantization.low_precision import fp8_e5m2_matmul
from examples.quantization.ops import fp8_mqa_logits, scaled_fp8_splitk_matmul
from examples.quantization.projections import quantized_gemm, w4a8_packed_matmul, weight_only_int4_matmul


@I.kernel
def columns_and_total(x: I.In[I.f16, ("M", "K")], weight: I.In[I.f16, ("N", "K")],
                      product: I.Out[I.f32, ("M", "N")], total: I.Out[I.f32, ("M",)]):
    product[:, :] = I.matmul(x[:, :], weight[:, :], transpose_rhs=True, acc=I.f32)
    total[:] = I.sum(I.cast(x[:, :], I.f32), axis=1)


def multi_config(fn, k=512, n=24, alias=None, **opts):
    m = 1024
    data = (m, 4, k // 4) if fn is residual_projection else (m, k)
    shapes = (data, (n, k), (m, n), (m,))
    args = [dict(shape=list(s), strides=[math.prod(s[j+1:]) for j in range(len(s))],
                 alias_group=i) for i, s in enumerate(shapes)]
    if alias is not None:
        args[3]["alias_group"] = alias
    settings = dict(arguments=args, workers=4, vector_bits=512, vector_registers=32,
                    l1_cache_bytes=49152, l2_cache_bytes=2097152, calibration="x86")
    return I.Compiler(configuration={"exits": {"mojo": {"options": {**settings, **opts}}}})


@pytest.mark.parametrize("fn,n", [(residual_projection, 24), (columns_and_total, 32)])
def test_independent_sibling_of_a_partitioned_dot(fn, n):
    with multi_config(fn, n=n) as cc:
        program = I.canonical_ir(fn)
        ir = cc.compile(program, exit="mojo", through="cpu@vectorized", text=True)
        assert b"cpu.projected_product" in ir and b"cpu.register_panel" in ir
        assert b"vector.shuffle" in ir
        assert any(b"vector.transfer_write" in line and b"%arg2[" in line for line in ir.splitlines())
        assert any(b"memref.store" in line and b"%arg3[" in line for line in ir.splitlines())
        assert b"kir.permutable_reduction" in ir and b"kir.partitioned_dot" not in ir
        cc.compile_runtime(program, exit="mojo")


@pytest.mark.parametrize("settings", [{"alias": 0}, {"alias": 1}, {"alias": 2},
                                      {"k": 516}, {"k": 528}, {"l2_cache_bytes": 8192}])
def test_sibling_requires_disjoint_publication_and_unsplit_packets(settings):
    with multi_config(residual_projection, **settings) as cc:
        src = I.canonical_ir(residual_projection)
        ir = cc.compile(src, exit="mojo", through="cpu@vectorized", text=True)
        assert b"cpu.projected_product" not in ir


@pytest.mark.parametrize("before,after", [
    (b"kir.partitioned_dot", b"kir.sequential_state"),
    (b"fastmath<reassoc,contract>", b"fastmath<contract>"),
    (b"fastmath<reassoc,contract>", b"fastmath<reassoc>"),
    (b"arith.minsi", b"arith.maxsi"),
    (b"arith.remui", b"arith.divui"),
])
def test_partition_rechecks_cuts_loads_and_numeric_permissions(before, after):
    with multi_config(residual_projection) as cc:
        ir = cc.compile(I.canonical_ir(residual_projection), exit="mojo", through="cpu@buffers", text=True)
        assert before in ir
        changed = cc.compile(ir.replace(before, after, 1), exit="mojo", after="cpu@buffers",
                             through="cpu@vectorized", text=True)
        assert b"cpu.projected_product" not in changed


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("fn,n", [(residual_projection, 24), (columns_and_total, 32)])
def test_narrow_before_multiply_and_independent_row_result(fn, n):
    torch = pytest.importorskip("torch")
    rng = torch.Generator().manual_seed(927)
    x = torch.randint(-3, 4, (1024, 512), generator=rng).float()
    weight = torch.randint(-3, 4, (n, 512), generator=rng).float()
    if fn is residual_projection:
        weight += 0.0002 * weight.sign()
        inputs = (x.bfloat16().reshape(1024, 4, 128), weight)
        rhs, expected = weight.bfloat16().float(), x.square().sum(1)
    else:
        inputs = (x.half(), weight.half())
        rhs, expected = weight, x.sum(1)
    y, side = I.jit(fn, backend="mojo")(*inputs)
    torch.testing.assert_close(y, x @ rhs.T, atol=0, rtol=0)
    torch.testing.assert_close(side, expected, atol=0, rtol=0)


@I.kernel
def rounded_product(x: I.In[I.f16, ("M", "K")], w: I.In[I.f16, ("K", "N")],
                    bias: I.In[I.f32, ("N",)], out: I.Out[I.f16, ("M", "N")]):
    for i in I.parallel(x.dim(0)):
        product = I.contract(x[i, :], w[:, :], axes=((0,), (0,)), acc=I.f32)
        out[i, :] = I.cast(product * 0.125 - bias[:], I.f16)


@I.kernel
def weighted_squares(x: I.In[I.f8e4m3fn, ("M", "T", "K")],
                     w: I.In[I.f8e4m3fn, ("N", "K")],
                     weight: I.In[I.f32, ("T",)],
                     result: I.Out[I.f32, ("M", "N")]):
    for i in I.parallel(x.dim(0)):
        for j in I.parallel(w.dim(0)):
            parts = I.contract(x[i, :, :], w[j, :], axes=((1,), (0,)), acc=I.f32)
            result[i, j] = I.sum(parts * parts * weight[:], axis=0)


def fold_shapes(fn, k=128, *, alias=False, **options):
    if fn is weighted_squares:
        shapes = [(128, 5, k), (256, k), (5,), (128, 256)]
    else:
        shapes = [(128, 5, k), (256, k), (256,), (128, 5), (128,), (128,), (128, 256)]
    views = [dict(shape=list(s), strides=[math.prod(s[j+1:]) for j in range(len(s))], alias_group=i)
             for i, s in enumerate(shapes)]
    if alias:
        views[1]["alias_group"] = views[-1]["alias_group"]
    settings = dict(arguments=views, workers=4, vector_bits=512, vector_registers=32,
                    l1_cache_bytes=49152, l2_cache_bytes=2097152, calibration="x86")
    settings.update(options)
    with I.Compiler(configuration={"exits": {"mojo": {"options": settings}}}) as cc:
        return cc.compile(I.canonical_ir(fn), exit="mojo", through="cpu@vectorized", text=True)


def test_only_a_single_time_independent_panel_can_be_hoisted():
    fixed = fold_shapes(fp8_mqa_logits)
    assert b"cpu.invariant_projection_rhs" in fixed and b"cpu.register_panel" in fixed
    assert b"cpu.invariant_projection_rhs" in fold_shapes(weighted_squares)
    cc, src = make(scaled_fp8_splitk_matmul, k=2048)
    with cc:
        changing = cc.compile(src, exit="mojo", through="cpu@vectorized", text=True)
    for ir in (changing, fold_shapes(fp8_mqa_logits, reuse_projection_rhs=False),
               fold_shapes(fp8_mqa_logits, k=256)):
        assert b"cpu.register_panel" in ir
        assert b"cpu.invariant_projection_rhs" not in ir
    for options in (dict(alias=True), dict(l2_cache_bytes=4096), dict(panel_products=False)):
        assert b"cpu.projected_product" not in fold_shapes(fp8_mqa_logits, **options)


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
def test_independent_products_keep_the_outer_transform_and_interval():
    torch = pytest.importorskip("torch")
    gen = torch.Generator().manual_seed(153)
    def small(*shape):
        return torch.randint(-3, 4, shape, generator=gen).float() / 4
    x, key, weights = small(128, 5, 128), small(256, 128), small(5)
    scores = torch.einsum("itk,jk->ijt", x, key)
    ref = (scores.square() * weights).sum(-1)
    out = I.jit(weighted_squares, backend="mojo")(x.to(torch.float8_e4m3fn),
                                                key.to(torch.float8_e4m3fn), weights)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    mix, scale = small(128, 5), small(256)
    lo = torch.arange(128, dtype=torch.int32)
    hi = 254 - lo
    expected = (scores.relu() * mix[:, None, :]).sum(-1) * scale
    j = torch.arange(256)
    expected.masked_fill_((j < lo[:, None]) | (j >= hi[:, None]), -torch.inf)
    out = I.jit(fp8_mqa_logits, backend="mojo")(x.to(torch.float8_e4m3fn),
                                               key.to(torch.float8_e4m3fn), scale, mix, lo, hi)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


def make(fn, *, alias=False, stride=False, k=4096, **settings):
    m, n = 4096, 14336
    a, b, c = (m, k), (k, n), (m, n)
    if fn is scaled_fp8_splitk_matmul:
        shapes = [(m, 4, 4, k//16), (4, 4, k//16, n), c, None, None]
    elif fn is quantized_gemm:
        shapes = [a, b, (n,), c, (n,), c]
    elif fn is w4a8_packed_matmul:
        shapes = [a, (n, k//2), (n, m)]
    elif fn is fp8_e5m2_matmul:
        shapes = [a, (n, k), c]
    elif fn is weight_only_int4_matmul:
        shapes = [a, (k//8, n), (k//64, n), c]
    else:
        shapes = [a, b, (n,), c]
    views = [None if s is None else dict(
        shape=list(s), strides=[math.prod(s[j+1:]) for j in range(len(s))], alias_group=i)
        for i, s in enumerate(shapes)]
    if alias:
        views[0]["alias_group"] = views[-1]["alias_group"]
    if stride:
        views[0]["strides"][0] += 1
    options = dict(arguments=views, workers=8, vector_bits=512, vector_registers=32,
                   l1_cache_bytes=49152, l2_cache_bytes=2097152, calibration="x86")
    options.update(settings)
    return I.Compiler(configuration={"exits": {"mojo": {"options": options}}}), I.canonical_ir(fn)


@pytest.mark.parametrize("fn", [rounded_product, quantized_gemm, w4a8_packed_matmul,
                                 weight_only_int4_matmul, fp8_e5m2_matmul, scaled_fp8_splitk_matmul])
def test_no_redundant_products_in_an_output_transform(fn):
    cc, src = make(fn)
    with cc:
        ir = cc.compile(src, exit="mojo", through="cpu@vectorized", text=True)
        assert b"cpu.projected_product" in ir and b"cpu.register_panel" in ir
        assert b"cpu.projection_reuse = 2" in ir
        assert b"cpu.packing_lanes = array<i64: 16, 16>" in ir
        if fn is w4a8_packed_matmul:
            assert b"cpu.exact_integer_bound" in ir
            assert b"vector<8xi8>" in ir and b"vector.shuffle" in ir
        if fn is scaled_fp8_splitk_matmul:
            assert b"memref<16384xf16>" in ir
        assert "fma(" in json.loads(cc.compile(src, exit="mojo"))["source"]


@pytest.mark.parametrize("change", ["alias", "stride", "capacity", "strict", "contract",
                                    "missing-contract", "too-wide", "owner-count", "short-group"])
def test_rejects_unproved_dataflow_or_lossy_conversion(change):
    fn = w4a8_packed_matmul if change == "too-wide" else rounded_product
    cc, src = make(fn, alias=change == "alias", stride=change == "stride",
                   k=8192 if change == "too-wide" else 4096,
                   l2_cache_bytes=4096 if change == "capacity" else 2097152)
    with cc:
        if change == "strict":
            src = src.replace(b"kir.structured", b"kir.structured, kir.strict_numerics")
        ir = cc.compile(src, exit="mojo", through="cpu@buffers", text=True)
        if change == "contract":
            ir = ir.replace(b'kir.fp_contract = "on"', b'kir.fp_contract = "off"')
        if change == "missing-contract":
            assert b'kir.fp_contract = "on", ' in ir
            ir = ir.replace(b'kir.fp_contract = "on", ', b'')
        if change == "owner-count":
            assert b"cpu.owners = 4096" in ir
            ir = ir.replace(b"cpu.owners = 4096", b"cpu.owners = 4095")
            with pytest.raises(CompilationError, match="owner range or task grain"):
                cc.compile(ir, exit="mojo", after="cpu@buffers", through="cpu@vectorized", text=True)
            return
        if change == "short-group":
            assert b"cpu.grain = 256" in ir
            ir = ir.replace(b"cpu.grain = 256", b"cpu.grain = 8")
        out = cc.compile(ir, exit="mojo", after="cpu@buffers", through="cpu@vectorized", text=True)
    assert b"cpu.projected_product" not in out


def test_projected_group_does_not_cross_the_chosen_grain():
    cc, src = make(rounded_product)
    with cc:
        ir = cc.compile(src, exit="mojo", through="cpu@buffers", text=True)
        ir = ir.replace(b"cpu.grain = 256", b"cpu.grain = 32")
        out = cc.compile(ir, exit="mojo", after="cpu@buffers", through="cpu@vectorized", text=True)
    assert b"cpu.projected_product = array<i64: 32, 128, 128>" in out
    assert b"cpu.grain = 32" in out and b"cpu.worker_grain = 32" in out


@pytest.mark.parametrize("fn", [quantized_gemm, w4a8_packed_matmul, scaled_fp8_splitk_matmul])
@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("prepared", [True, False])
def test_reuse_preserves_the_local_shape_and_additive_contract(fn, shared, prepared, has_brgemm):
    cc, src = make(fn, reuse_projection_rhs=shared, panel_brgemm=prepared, onednn_runtime=True)
    prepared = prepared and has_brgemm
    with cc:
        v = cc.compile(src, exit="mojo", through="cpu@vectorized", text=True)
        assert b"cpu.projected_product = array<i64: 128, 128, 128>" in v
        assert f"cpu.projection_reuse = {1 + shared}".encode() in v
        assert v.count(b"cpu.prepared_accumulate") == (1 + shared if prepared else 0)
        assert v.count(b"cpu.register_panel") == (0 if prepared else 1 + shared)
        artifact = json.loads(cc.compile(src, exit="mojo"))
        assert ("intent_brgemm_tile" in artifact["source"]) == prepared
        plan = artifact["product_plan"]
        assert plan["layout"] == "projected" and plan["reuse"] == 1 + shared
        assert plan["tile"] == [128, 128, 128] and plan["extent"][0] == plan["owners"]
        geometry = [128, 128, 128] + ([1] if prepared else [4, 4, 16])
        assert plan["sites"] == [geometry] * (1 + shared)


@pytest.mark.parametrize("settings,shape", [
    (dict(vector_registers=20), [4, 2, 16]),
    (dict(k=64), [8, 2, 16]),
    (dict(vector_bits=256, vector_registers=16), [4, 2, 8]),
    (dict(vector_registers=24), [4, 4, 16]),
])
def test_accumulating_register_strips_respect_resources_and_depth(settings, shape):
    cc, src = make(quantized_gemm, **settings)
    with cc:
        plan = json.loads(cc.compile(src, exit="mojo"))["product_plan"]
        assert plan["sites"] == [plan["tile"] + shape] * plan["reuse"]


def test_no_reuse_when_the_second_accumulator_exceeds_the_budget():
    cc, src = make(quantized_gemm, reuse_projection_rhs=True, l2_cache_bytes=420000)
    with cc:
        v = cc.compile(src, exit="mojo", through="cpu@vectorized", text=True)
        assert b"cpu.projection_reuse = 1" in v


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("fn", [rounded_product, quantized_gemm, w4a8_packed_matmul,
                                 weight_only_int4_matmul, fp8_e5m2_matmul, scaled_fp8_splitk_matmul])
def test_multiple_tiles_keep_the_authored_update(fn):
    torch = pytest.importorskip("torch")
    rng = torch.Generator().manual_seed(113)
    m, k, n = 64, 256, 128
    def data(*s):
        return (torch.randint(-7, 8, s, generator=rng) / 16).half()

    x, w = data(m, k), data(k, n)
    bias = data(n).float()
    kernel = I.jit(fn, backend="mojo")
    if fn is rounded_product:
        ref = ((x.float() @ w.float()) * .125 - bias).half()
        result = kernel(x, w, bias)
    elif fn is quantized_gemm:
        residual, scale = data(m, n), torch.linspace(.0001, .2, n)
        ref = (((x.float() @ w.float() + bias).relu() + residual.float())
               / scale).clamp(-128, 127).to(torch.int8)
        result = kernel(x, w, bias, residual, scale)
    elif fn is w4a8_packed_matmul:
        a = torch.randint(-128, 128, (m, k), dtype=torch.int8, generator=rng)
        b = torch.randint(-8, 8, (n, k), dtype=torch.int32, generator=rng)
        a[0] = -128
        b[0] = -8
        b[1] = 7
        raw = ((b[:, ::2] & 15) | ((b[:, 1::2] & 15) << 4)).byte()
        ref = b @ a.int().T
        result = kernel(a, raw)
    elif fn is fp8_e5m2_matmul:
        a = x.to(torch.float8_e5m2)
        b = w.T.contiguous().to(a.dtype)
        ref = (a.float() @ b.float().T).to(a.dtype).view(torch.uint8)
        result = kernel(a, b).view(torch.uint8)
    elif fn is weight_only_int4_matmul:
        b = torch.randint(-8, 8, (k, n), dtype=torch.int32, generator=rng)
        raw = sum((b[i::8] & 15) << (4*i) for i in range(8))
        scales = data(k//64, n)
        ref = (x.float() @ (b.float() * scales.float().repeat_interleave(64, 0))).half()
        result = kernel(x, raw, scales)
    else:
        a = data(m, 2, 3, k).to(torch.float8_e4m3fn)
        b = data(2, 3, k, n).to(a.dtype)
        result = data(m, n)
        ref = result.clone()
        for s in range(3):
            partial = torch.tensordot(a[:, :, s].float(), b[:, s].float(), dims=([1, 2], [0, 1]))
            ref.add_((partial * .765625 * .9375).half())
        kernel(a, b, result, .765625, .9375)
    torch.testing.assert_close(result, ref, atol=0, rtol=0)


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("bits", [256, 512])
def test_transposed_byte_packets_preserve_every_finite_encoding(bits):
    torch = pytest.importorskip("torch")
    options = dict(vector_bits=bits, vector_registers=bits // 16)
    cfg = {"exits": {"mojo": {"options": options}}}
    # All finite byte patterns, including signed zeros and subnormals.
    raw = torch.arange(256, dtype=torch.uint8).view(torch.float8_e5m2).float()
    raw = torch.where(raw.isfinite(), raw, 0.)
    w = raw.repeat(6).reshape(48, 32).to(torch.float8_e5m2)
    x = torch.eye(32).to(w.dtype)
    out = I.jit(fp8_e5m2_matmul, backend="mojo", configuration=cfg)(x, w)
    torch.testing.assert_close(out.float(), w.float().T, atol=0, rtol=0)

    # Unequal owner and reduction extents, with repeated four-bit fields.
    packed = torch.arange(256, dtype=torch.uint8).repeat(9).reshape(48, 48)
    inputs = torch.arange(80 * 96).reshape(80, 96).to(torch.int8)
    fields = torch.stack((packed.int() & 15, packed.int() >> 4), -1).flatten(1)
    signed = (fields ^ 8) - 8
    result = I.jit(w4a8_packed_matmul, backend="mojo", configuration=cfg)(inputs, packed)
    torch.testing.assert_close(result, signed @ inputs.int().T, atol=0, rtol=0)
