"""Independent row domains and exclusive updates with a shared row address."""
import os
import shutil

import intentdsl as I
import pytest
from intentdsl.native import CompilationError
from examples.attention.latent_gradient import sparse_gradient_main
from examples.elementwise.updates import group_norm_silu_backward
from examples.elementwise.gates import addcmul
from examples.elementwise.ops import batched_row_affine
from examples.quantization.low_precision import nvfp4_quantize
from examples.linalg.layouts import matrix_vector, vector_outer
from examples.indexing.cache import paired_cache_updates, separate_cache_updates, store_cache_plane
from examples.indexing.relations import scaled_index_add_unique
from examples.indexing.spatial import roi_align_center_sample
from test_segmented_programs import specialize


@I.kernel
def shifted_read(dst: I.InOut[I.f16, ("M", "N")], src: I.In[I.f16, ("M", "N")]):
    for i in I.parallel(src.dim(0)):
        for j in I.parallel(src.dim(1)):
            x = I.gather(dst, (i, (j + 1) % dst.dim(1)), True, I.f16(0))
            I.scatter_unique(dst, (i, j), x + src[i, j], valid=True)


@I.kernel
def patch_scale(src: I.In[I.f32, ("B", "X", "Y")], scales: I.In[I.f32, ("B",)],
                dst: I.Out[I.f32, ("B", "X", "Y")]):
    for b in I.parallel(src.dim(0)):
        for x in I.parallel(src.dim(1)):
            for y in I.parallel(src.dim(2)):
                dst[b, x, y] = src[b, x, y] * scales[b]


def compile_rows(fn, shapes, alias=None, target="mojo"):
    base, src = specialize(target, fn, shapes)
    opts = base.configuration["exits"][target]["options"]
    if alias:
        a, b = alias
        opts["arguments"][b]["alias_group"] = a
    with base.derive({"exits": {target: {"options": opts}}}) as cc:
        return tuple(cc.compile(src, exit=target, through=step, text=True)
                     for step in ("cpu@formed", "cpu@vectorized"))


@pytest.mark.parametrize("target", ["mojo", "rvv"])
def test_short_rectangles_can_bind_each_axis_to_a_different_view(target):
    shapes = [(8, 64, 128, 128), (2048, 5), (2048, 64, 7, 7)]
    ir, _ = compile_rows(roi_align_center_sample, shapes, target=target)
    assert b"cpu.owners = 131072 " in ir and ir.count(b"scf.for") == 2
    assert ir.rindex(b"memref.load %arg1") < ir.index(b"scf.for")
    shapes = [(513, 5, 9), (513,), (513, 5, 9)]
    grouped, _ = compile_rows(patch_scale, shapes, target=target)
    assert b"cpu.owners = 513 " in grouped and grouped.count(b"scf.for") == 2
    alias, _ = compile_rows(patch_scale, shapes, (1, 2), target=target)
    assert b"cpu.owners = 23085 " in alias
    cc, src = specialize(target, patch_scale, shapes)
    options = cc.configuration["exits"][target]["options"]
    options["arguments"][2]["strides"] = [78, 10, 1]
    with cc.derive({"exits": {target: {"options": options}}}) as driver:
        formed = driver.compile(src, through="cpu@formed", exit=target, text=True)
        assert b"cpu.owners = 23085 " in formed


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
def test_small_distinct_views_and_last_owner():
    torch = pytest.importorskip("torch")
    gen = torch.Generator().manual_seed(34)
    src = torch.randn((513, 5, 9), generator=gen)
    scales = torch.randn(513, generator=gen)
    out = I.jit(patch_scale, backend="mojo")(src, scales)
    torch.testing.assert_close(out, src * scales[:, None, None], rtol=0, atol=0)


@pytest.mark.parametrize("target", ["mojo", "rvv"])
def test_guarded_outer_domain_keeps_the_original_dot(target):
    shapes = [(1024, 512), (512,), (1024,)]
    formed, code = compile_rows(matrix_vector, shapes, target=target)
    assert b"scf.if" not in formed and b"cpu.owners = 1024" in formed
    assert formed.count(b"scf.for") == 1 and b"vector.reduction" in code
    fallback, _ = compile_rows(matrix_vector, shapes, (0, 2), target=target)
    assert b"scf.if" in fallback and fallback.count(b"scf.for") == 2


@pytest.mark.parametrize("target", ["mojo", "rvv"])
def test_rectangular_map_needs_independent_output_rows(target):
    shapes = [(193,), (1031,), (193, 1031)]
    formed, code = compile_rows(vector_outer, shapes, target=target)
    assert b"scf.if" not in formed and b"cpu.owners = 193 " in formed
    assert formed.count(b"scf.for") == 1 and b"vector.transfer_write" in code
    alias, _ = compile_rows(vector_outer, shapes, (0, 2), target=target)
    assert b"scf.if" in alias
    base, src = specialize(target, vector_outer, shapes)
    options = base.configuration["exits"][target]["options"]
    options["arguments"][2]["strides"] = [1030, 1]
    with base.derive({"exits": {target: {"options": options}}}) as cc:
        assert b"scf.if" in cc.compile(src, exit=target, through="cpu@formed", text=True)


@pytest.mark.parametrize("target", ["mojo", "rvv"])
def test_dense_publication_hoists_row_broadcasts_only_with_independent_inputs(target):
    shapes = [(8, 64, 512), (8, 64), (8, 64), (8, 64, 512)]
    formed, code = compile_rows(addcmul, shapes, target=target)
    assert b"cpu.owners = 512 " in formed and b"vector.transfer_write" in code
    assert formed.index(b"memref.load %arg2") < formed.index(b"scf.for")
    assert code.count(b"arith.truncf") >= 2
    fallback, _ = compile_rows(addcmul, shapes, (2, 3), target=target)
    assert b"cpu.owners = 262144 " in fallback and b"scf.for" not in fallback


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("kernel", [addcmul, batched_row_affine])
def test_broadcast_rows_preserve_product_rounding_and_column_tail(kernel):
    torch = pytest.importorskip("torch")
    dtype = torch.bfloat16 if kernel is addcmul else torch.float32
    g = torch.Generator().manual_seed(718)
    x, w, b = [torch.randn(shape, generator=g).to(dtype)
               for shape in ((17, 29, 1031), (17, 29), (17, 29))]
    x[0, 0, -1] = torch.nan
    x[-1, -1, -1] = torch.inf
    y = I.jit(kernel, backend="mojo")(x, w, b)
    expected = x * w[..., None] + b[..., None]
    tol = 0. if dtype == torch.bfloat16 else 1.e-6
    torch.testing.assert_close(y, expected, equal_nan=True, atol=tol, rtol=tol)


def test_read_modify_write_requires_same_point_and_independent_sources():
    shapes = [(512, 1, 4096), (256,), (256, 1, 4096), (4096,), None]
    formed, code = compile_rows(scaled_index_add_unique, shapes)
    assert b"cpu.owners = 256" in formed and b"vector.transfer_write" in code
    assert formed.index(b"memref.load %arg1") < formed.index(b"scf.for")
    for alias in ((0, 1), (0, 2), (0, 3)):
        with pytest.raises(CompilationError, match="unique update requires an injective, isolated output"):
            compile_rows(scaled_index_add_unique, shapes, alias)
    with pytest.raises(CompilationError, match="InOut read crosses output owner"):
        compile_rows(shifted_read, [(256, 128)] * 2)


def test_noncontiguous_private_storage_does_not_use_the_argument_gather_abi():
    shapes = [(1, 4, 3, 6), (1, 4, 1, 6), (1, 4, 3, 4), (1, 4, 1, 3),
              (1, 4, 3), (1, 4, 3), (1, 4, 1, 6), (1, 4, 3, 6), None]
    cc, src = specialize("mojo", sparse_gradient_main, shapes)
    with cc:
        # B is symbolic even though this call binds B=1. Publication uses
        # computed indices and must retain the single-writer proof.
        formed = cc.compile(src, exit="mojo", through="cpu@formed", text=True)
        assert b"arith.cmpi eq" in formed and b"scf.if" in formed
        ir = cc.compile(src, exit="mojo", through="cpu@vectorized", text=True)
        assert b"vector.gather %alloca" not in ir
        assert cc.compile(src, exit="mojo")


@pytest.mark.parametrize("two", [False, True])
def test_exclusive_paged_columns_have_no_owner_zero_guard(two):
    source, dest = (4096, 8, 128), (2048, 16, 8, 128)
    fn = paired_cache_updates if two else store_cache_plane
    copies = 1 + int(two)
    formed, ir = compile_rows(fn, [source] * copies + [(4096,)] + [dest] * copies)
    assert b"cpu.owners = 4096" in formed and b"scf.if" not in formed
    assert formed.count(b"kir.disjoint_write") == copies
    assert ir.count(b"vector.transfer_write") >= copies


def test_serial_batch_updates_use_disjoint_channel_groups():
    shapes = [(32, 256, 1024)] * 2 + [(256,)] * 2 + [(32, 32)] * 2
    shapes += [(32, 256, 1024), (256,), (256,), None]
    formed, _ = compile_rows(group_norm_silu_backward, shapes)
    assert b'"cpu.owner_space"(%arg4) <{axes = array<i64: 1>' in formed
    assert b"kir.parallel_axis = array<i64: 0, 0>" in formed
    assert b"scf.if" not in formed and formed.count(b"memref.store") == 3
    for workers in [4, 8, 16]:
        base, root = specialize("mojo", group_norm_silu_backward, shapes)
        with base.derive({"exits": {"mojo": {"options": {"workers": workers}}}}) as cc:
            plan = cc.compile(root, exit="mojo", through="cpu@formed", text=True)
            assert f"cpu.grain = {32 // workers} : i64".encode() in plan


def test_permuted_scale_and_byte_planes_do_not_serialize_all_rows():
    formed, _ = compile_rows(nvfp4_quantize, [(8192, 4096), (1,), (8192, 2048), (64, 64, 32, 4, 4)])
    assert b"cpu.owners = 8192" in formed and b"kir.disjoint_write" in formed


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
def test_nonzero_channel_gradients_and_irregular_group_count():
    torch = pytest.importorskip("torch")
    gen = torch.Generator().manual_seed(33)
    def data(*shape):
        return torch.randn(shape, generator=gen) * 0.3
    b, groups, w, steps = 5, 13, 3, 127
    c = groups * w
    x, dy = (data(b, c, steps).bfloat16() for _ in range(2))
    gamma, bias, dw, db = (data(c) for _ in range(4))
    mu, inv = data(b, groups), 1. + data(b, groups)
    z = ((x.float().view(b, groups, w, steps) - mu[..., None, None])
         * inv[..., None, None]).reshape(b, c, steps)
    a = z * gamma[:, None] + bias[:, None]
    s = a.sigmoid()
    grad = dy.float() * (s + a * s * (1 - s))
    expect_w = dw + (grad * z).sum((0, 2))
    expect_b = db + grad.sum((0, 2))
    u = (grad * gamma[:, None]).reshape(b, groups, w * steps)
    h = z.reshape_as(u)
    ref = ((u - u.mean(2, True) - h * (u*h).mean(2, True)) * inv[..., None]).reshape_as(x)
    op = I.jit(group_norm_silu_backward, backend="mojo")
    dx = torch.empty_like(x)
    op.prepare(x, dy, gamma, bias, mu, inv, dw, db, 1. / (w * steps), outputs=(dx,)).execute()
    torch.testing.assert_close(dw, expect_w, atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(db, expect_b, atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(dx.float(), ref, atol=2e-3, rtol=4e-3)


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
def test_indirect_packets_leave_other_slots_and_tail_intact():
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(37)
    def values(*shape):
        return torch.randint(-9, 9, shape, generator=g).half()
    k, v = values(35, 3, 95), values(35, 3, 95)
    slots = torch.randperm(48, generator=g)[:35]
    for fn in (paired_cache_updates, separate_cache_updates):
        a, b = values(8, 6, 3, 95), values(8, 6, 3, 95)
        ea, eb = a.clone(), b.clone()
        ea.flatten(0, 1)[slots] = k
        eb.flatten(0, 1)[slots] = v
        I.jit(fn, backend="mojo")(k, v, slots.int(), a, b)
        assert torch.equal(a, ea) and torch.equal(b, eb)
    rows, factor = values(48, 3, 95), values(95)
    ref = rows.clone()
    ref[slots] = (rows[slots].float() + k.float() * factor.float() * 0.25).half()
    I.jit(scaled_index_add_unique, backend="mojo")(rows, slots, k, factor, 0.25)
    assert torch.equal(rows, ref)
    a, x = values(259, 517).float(), values(517).float()
    assert torch.equal(I.jit(matrix_vector, backend="mojo")(a, x), a @ x)
