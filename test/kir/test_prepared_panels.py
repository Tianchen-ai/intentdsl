"""Private panel replacement leaves ownership, state updates and packing intact."""

import json
import os
import re
import shutil

import pytest

import intentdsl as I
from examples import deepgemm_fp8_2xacc
from examples.elementwise.updates import moe_expert_ffn
from test_group_products import weighted_difference
from test_indexed_chain import scatter_pair
from test_segmented_programs import specialize


def plan(cc, **options):
    return cc.derive({"exits": {"mojo": {"options": {
        "workers": 8, "vector_bits": 512, "vector_registers": 32,
        "panel_brgemm": True, "onednn_runtime": True, **options,
    }}}})


def source(fn, d=128):
    return specialize("mojo", fn, [(128, 3, d), (2*d, 3, d), (128, 3), (2, 3), (128, 2*d)])


@pytest.mark.parametrize("fn", [weighted_difference, deepgemm_fp8_2xacc])
def test_private_product_changes_only_its_local_implementation(fn, has_brgemm):
    cc, src = source(fn)
    with plan(cc) as native, plan(cc, panel_brgemm=False) as local:
        common = native.compile(src, exit="mojo", through="cpu@buffers", text=True)
        assert common == local.compile(src, exit="mojo", through="cpu@buffers", text=True)
        inline = local.compile(common, exit="mojo", after="cpu@buffers",
                               through="cpu@vectorized", text=True)
        assert b"cpu.register_panel" in inline and b"vector.fma" in inline
        if not has_brgemm:
            assert native.compile(common, exit="mojo", after="cpu@buffers",
                                  through="cpu@vectorized", text=True) == inline
            return
        ir = native.compile(common, exit="mojo", after="cpu@buffers",
                            through="mojo@realized", text=True)
        assert ir.count(b'"mojo_row.owner_brgemm_plan"') == 1
        assert ir.count(b'"mojo_row.brgemm_call"') == ir.count(b'"mojo_row.check_status"') == 1
        assert b'exits/mojo::onednn-brgemm-f32' in ir
        assert b"unrealized_conversion_cast" not in ir
        pkg = json.loads(native.compile(src, exit="mojo"))
        assert pkg["onednn"] and "intent_brgemm_get(128,128,128,128,128,128,0,0,0)" in pkg["host"]
        assert "intent_brgemm_tile" in pkg["source"] and "intent_brgemm_thread_leave" in pkg["host"]


@pytest.mark.usefixtures("require_brgemm")
def test_checkpoint_must_still_satisfy_the_host_and_numerical_contract():
    cc, src = source(weighted_difference)
    with plan(cc) as native, plan(cc, onednn_runtime=False) as missing:
        ir = native.compile(src, exit="mojo", through="cpu@vectorized", text=True)
        assert b"cpu.prepared_panel" in ir
        fallback = missing.compile(src, exit="mojo", through="cpu@vectorized", text=True)
        assert b"cpu.register_panel" in fallback and b"cpu.prepared_panel" not in fallback
        with pytest.raises(I.CompilationError, match="prepared panel"):
            missing.compile(ir, exit="mojo", after="cpu@vectorized")
        for before, after, reason in (
            (b'kir.fp_contract = "on"', b'kir.fp_contract = "off"', "contraction permission"),
            (b'accumulate = false', b'accumulate = true', "prepared panel"),
            (b'row_origin = 0', b'row_origin = -1', "bounded row origin"),
            (b'row_origin = 0', b'row_origin = 1', "sufficiently large private"),
            (b'row_origin = 0', b'row_origin = 9223372036854775807', "bounded row origin"),
            (b'transpose_rhs = false', b'transpose_rhs = true', "contiguous"),
            (b'::onednn-brgemm-f32', b'::onednn-brgemm-bf16', "prepared panel"),
        ):
            bad = ir.replace(before, after)
            assert bad != ir
            with pytest.raises(I.CompilationError, match=reason):
                native.compile(bad, exit="mojo", after="cpu@vectorized")


@pytest.mark.parametrize("d", [16, 48, 65])
def test_small_or_unaligned_contractions_stay_local(d):
    cc, src = source(weighted_difference, d)
    with plan(cc) as native:
        assert not json.loads(native.compile(src, exit="mojo"))["onednn"]


def test_full_register_tile_uses_the_physical_register_budget():
    cc, src = source(weighted_difference, 96)
    for registers, enabled, expected in [
        (32, True, "8, 3, 16"), (30, True, "8, 2, 16"), (32, False, "8, 2, 16"),
    ]:
        with plan(cc, panel_brgemm=False, vector_registers=registers,
                  wide_register_panels=enabled) as c:
            vec = c.compile(src, exit="mojo", through="cpu@vectorized", text=True)
            assert f"cpu.register_panel = array<i64: {expected}>".encode() in vec
            assert c.compile(vec, exit="mojo", after="cpu@vectorized")


@pytest.mark.parametrize("fn", [scatter_pair, moe_expert_ffn])
def test_both_updates_share_one_additive_plan(fn, has_brgemm):
    shapes = [(129, 256), (4,), (153,), (153,)]
    if fn is moe_expert_ffn:
        shapes.append((153,))
    cc, src = specialize("mojo", fn, shapes + [(3, 256, 256)] * 2 + [(129, 256)])
    with cc.derive({"exits": {"mojo": {"options": {
        "l2_cache_bytes": 2097152, "workers": 8, "vector_bits": 512, "vector_registers": 32,
        "onednn_runtime": True}}}}) as default:
        vec = default.compile(src, exit="mojo", through="cpu@vectorized", text=True)
        assert b"cpu.prepared_accumulate" not in vec and vec.count(b"cpu.register_panel") == 2
    with plan(cc, l2_cache_bytes=2097152) as native, plan(
        cc, l2_cache_bytes=2097152, panel_brgemm=False
    ) as inline:
        local = inline.compile(src, exit="mojo", through="cpu@vectorized", text=True)
        assert local.count(b"cpu.register_panel = array<i64: 8, 2, 16>") == 2
        with plan(cc, l2_cache_bytes=2097152, panel_brgemm=False,
                  wide_register_panels=True) as wide:
            variant = wide.compile(src, exit="mojo", through="cpu@vectorized", text=True)
            assert variant.count(b"cpu.register_panel = array<i64: 6, 4, 16>") == 2
            assert wide.compile(src, exit="mojo", through="cpu@formed", text=True) == (
                inline.compile(src, exit="mojo", through="cpu@formed", text=True))
        outer = native.compile(src, exit="mojo", through="cpu@formed", text=True)
        assert outer == inline.compile(src, exit="mojo", through="cpu@formed", text=True)
        assert b"cpu.projected_panel = array<i64: 48, 128>" in outer
        # A, B, the rounded intermediate and the complete private output.
        # There is no fifth staging buffer around the second multiply.
        assert outer.count(b"memref.alloca()") == 4
        assert outer.count(b"array<i32: 1, 1, 1, 0, 1>") == 1
        vec = native.compile(src, exit="mojo", through="cpu@vectorized", text=True)
        if not has_brgemm:
            assert vec == local
            assert not json.loads(native.compile(src, exit="mojo"))["onednn"]
            return
        assert vec.count(b"cpu.prepared_accumulate") == vec.count(b"cpu.prepared_panel") == 2
        pkg = json.loads(native.compile(src, exit="mojo"))
        assert "intent_brgemm_get_ex(48,128,128,128,128,128,0,0,0,1)" in pkg["host"]
        work = pkg["product_plan"]
        assert work["layout"] == "indexed-columns" and work["owners"] == 3
        assert work["extent"] == [153, 256, 256, 256, 1]
        assert work["sites"] == [[48, 128, 128, 1]] * 2
        assert json.loads(inline.compile(src, exit="mojo"))["product_plan"]["sites"] == [
            [48, 128, 128, 8, 2, 16]] * 2
        assert "intent_accumulate_f32" in pkg["source"]
        for damaged in (vec.replace(b"accumulate = true", b"accumulate = false", 1),
                        vec.replace(b"cpu.prepared_accumulate", b"cpu.bad_mode", 1)):
            assert damaged != vec
            with pytest.raises(I.CompilationError, match="prepared panel"):
                native.compile(damaged, exit="mojo", after="cpu@vectorized")


@pytest.mark.parametrize("budget,enabled,bound", [
    (49152, True, 64), (32768, True, 32), (131072, True, 0),
    (4096, True, 0), (49152, False, 0),
])
def test_l1_capacity_limits_additive_private_products(budget, enabled, bound):
    shapes = [(129, 256), (4,), (153,), (153,)] + [(3, 256, 256)] * 2 + [(129, 256)]
    cc, src = specialize("mojo", scatter_pair, shapes)
    with plan(cc, l1_cache_bytes=budget, l2_cache_bytes=2097152,
              block_private_depth=enabled, panel_brgemm=False, wide_register_panels=False) as kernel:
        vec = kernel.compile(src, exit="mojo", through="cpu@vectorized", text=True)
        assert vec.count(b"cpu.register_panel") == 2
        if bound:
            assert vec.count(f"cpu.panel_depth = {bound} :".encode()) == 2
        else:
            assert b"cpu.panel_depth" not in vec
        assert kernel.compile(vec, after="cpu@vectorized", exit="mojo")


@pytest.mark.parametrize("fn", [scatter_pair, moe_expert_ffn])
def test_private_strip_tail_keeps_the_parent_pitch_and_fits_the_live_registers(fn):
    routes = [(171,)] * (3 if fn is moe_expert_ffn else 2)
    shapes = [(176, 256), (4,), *routes, (3, 256, 256), (3, 256, 256), (176, 256)]
    cc, src = specialize("mojo", fn, shapes)
    outer = None
    for registers, cache, options, mixed in [
        (32, 49152, {}, False), (30, 49152, {"wide_register_panels": True}, False),
        (32, 49152, {"wide_register_panels": True}, True),
        (32, 49152, {"wide_register_panels": False}, False),
        (32, 131072, {"wide_register_panels": True}, True),
    ]:
        with plan(cc, vector_registers=registers, l1_cache_bytes=cache, l2_cache_bytes=2097152,
                  panel_brgemm=False, **options) as kernel:
            formed = kernel.compile(src, exit="mojo", through="cpu@formed", text=True)
            assert b"cpu.projected_panel = array<i64: 56, 128>" in formed
            if outer is None:
                outer = formed
            assert outer == formed
            vec = kernel.compile(formed, after="cpu@formed", exit="mojo",
                                 through="cpu@vectorized", text=True)
            assert vec.count(b"cpu.register_panel = array<i64: 8, 3, 16>") == (2 if mixed else 0)
            assert vec.count(b"cpu.register_panel = array<i64: 8, 2, 16>") == 2
            assert kernel.compile(vec, after="cpu@vectorized", exit="mojo")


@pytest.mark.parametrize("fn", [scatter_pair, moe_expert_ffn])
def test_fixed_register_shape_survives_outer_reblocking(fn, has_brgemm):
    shapes = [(4096, 4096), (9,)] + [(8192,)] * (3 if fn is moe_expert_ffn else 2)
    cc, src = specialize("mojo", fn, shapes + [
        (8, 4096, 14336), (8, 14336, 4096), (4096, 4096)])
    for packed in (False, True):
        common = dict(l2_cache_bytes=2097152, l1_cache_bytes=49152, pack_projections=packed)
        with plan(cc, **common, panel_brgemm=False, panel_register_shape=[8, 2]) as local:
            info = json.loads(local.compile(src, exit="mojo"))["product_plan"]
        with plan(cc, **common, panel_brgemm=True) as native:
            other = json.loads(native.compile(src, exit="mojo"))["product_plan"]
        assert info["tile"] == other["tile"] == ([256] * 4 if packed else [32, 128, 128, 128])
        assert [site[3:] for site in info["sites"]] == [[8, 2, 16]] * 2
        assert [site[:3] for site in info["sites"]] == [site[:3] for site in other["sites"]]
        default = [4, 4, 16] if packed else [8, 2, 16]
        assert [site[3:] for site in other["sites"]] == [[1] if has_brgemm else default] * 2


@pytest.mark.parametrize("shape", [[0, 2], [8, 4], [2], [3, 2], [8, 3]])
def test_fixed_register_tile_must_cover_the_whole_panel(shape):
    shapes = [(129, 256), (4,), (153,), (153,)]
    cc, src = specialize("mojo", scatter_pair, shapes + [(3, 256, 256)] * 2 + [(129, 256)])
    with pytest.raises(I.CompilationError, match="register tile|panel_register_shape"):
        with plan(cc, panel_brgemm=False, panel_register_shape=shape) as kernel:
            kernel.compile(src, exit="mojo")


@pytest.mark.parametrize("fn", [scatter_pair, moe_expert_ffn])
def test_task_storage_and_weight_reuse_are_independent_of_the_local_product(fn):
    shapes = [(129, 4096), (4,)] + [(3075,)] * (3 if fn is moe_expert_ffn else 2)
    cc, src = specialize("mojo", fn, shapes + [(3, 4096, 512), (3, 512, 4096), (129, 4096)])
    common = None
    for prepared in (False, True):
        with plan(cc, l2_cache_bytes=2097152, task_workspace=True, panel_brgemm=prepared) as kernel:
            formed = kernel.compile(src, exit="mojo", through="cpu@formed", text=True)
            assert b"cpu.projected_panel = array<i64: 256, 128>" in formed
            assert formed.count(b"cpu.task_workspace") == 1
            if common is None:
                common = formed
            assert common == formed
            code = json.loads(kernel.compile(src, exit="mojo"))["source"]
            assert code.count("alloc(Layout[Scalar[DType.float32]](count=1048576))") == 1
            assert "finally:" in code and code.count("dealloc(task_storage^)") == 1
            assert "unsafe_stack_allocation[1048576," not in code
            bound = kernel.compile(src, exit="mojo", through="mojo@realized", text=True)
            assert bound.count(b'"mojo_row.workspace_ptr"') == 1
            bad = bound.replace(b"workspace_elements = 1048576", b"workspace_elements = 8192")
            assert bad != bound
            with pytest.raises(I.CompilationError, match="matching bounded private"):
                kernel.compile(bad, exit="mojo", after="mojo@realized")
    with plan(cc, l2_cache_bytes=2097152, task_workspace=False) as ordinary:
        formed = ordinary.compile(src, exit="mojo", through="cpu@formed", text=True)
        assert b"cpu.projected_panel = array<i64: 56, 128>" in formed
        assert b"cpu.task_workspace" not in formed
        with pytest.raises(I.CompilationError, match="exceeds the owner budget"):
            ordinary.compile(common, exit="mojo", after="cpu@formed")


@pytest.mark.usefixtures("require_brgemm")
def test_panel_destination_rejects_wrong_coordinate_and_short_allocation():
    shapes = [(129, 256), (4,), (153,), (153,)] + [(3, 256, 256)] * 2 + [(129, 256)]
    cc, src = specialize("mojo", scatter_pair, shapes)
    with plan(cc, l2_cache_bytes=2097152) as native:
        ir = native.compile(src, exit="mojo", through="cpu@vectorized", text=True)
        line, = [s for s in ir.splitlines() if b'"cpu.panel_matmul"' in s and
                 b"array<i32: 1, 1, 1, 0, 1>" in s]
        iv = line.split(b")", 1)[0].rsplit(b", ", 1)[1]
        zero = re.search(rb"(%\w+) = arith.constant 0 : index", ir)[1]
        for bad, reason in [
            (ir.replace(b"memref<12288xf32>", b"memref<6144xf32>"), "private destination"),
            (ir.replace(line, line.replace(iv + b")", zero + b")")), "complete-column traversal"),
        ]:
            assert bad != ir
            with pytest.raises(I.CompilationError, match=reason):
                native.compile(bad, exit="mojo", after="cpu@vectorized")


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("fn", [scatter_pair, moe_expert_ffn])
@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize("count", [153, 817])
def test_live_accumulator_survives_multiple_depth_tiles(fn, prepared, count):
    import numpy as np
    rng = np.random.default_rng(320)

    def data(*shape):
        return (rng.integers(-3, 4, size=shape) / 16).astype("e")

    x, first, second = data(129, 256), data(3, 256, 256), data(3, 256, 256)
    cuts = np.array([0, 0, 50, count], dtype=np.int32)
    routes = rng.permutation(count).astype(np.int32)
    ids = rng.integers(0, 129, count, dtype=np.int32)
    scales = rng.choice([.25, -.125, .5], count).astype("f")
    dst = data(129, 256).astype("f")
    ref = dst.copy()
    for bank, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:], strict=True)):
        indices = ids[routes[lo:hi]]
        x1 = x[indices].astype("f") @ first[bank].astype("f")
        x1 = np.maximum(x1, 0) if fn is moe_expert_ffn else x1 * .75
        x2 = x1.astype("e").astype("f") @ second[bank].astype("f")
        if fn is moe_expert_ffn:
            x2 *= scales[routes[lo:hi], None]
        np.add.at(ref, indices, x2)
    optional = (scales,) if fn is moe_expert_ffn else ()
    cfg = {"exits": {"mojo": {"options": {"panel_brgemm": prepared, "task_workspace": True}}}}
    I.jit(fn, backend="mojo", configuration=cfg)(x, cuts, routes, ids, *optional, first, second, dst)
    np.testing.assert_array_equal(dst, ref)


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
def test_private_depth_intervals_keep_fp32_order_across_the_fp16_boundary():
    import numpy as np

    rng = np.random.default_rng(5137)
    x = rng.normal(size=(129, 256)).astype("e")
    cuts = np.array([0, 0, 50, 153], dtype=np.int32)
    routes = rng.permutation(153).astype(np.int32)
    # Keep duplicate destinations within one bank. Concurrent relaxed
    # additions from different banks have no fixed rounding order.
    ids = np.empty_like(routes)
    ids[routes[:50]] = rng.integers(0, 42, 50, dtype=np.int32)
    ids[routes[50:]] = rng.integers(42, 129, 103, dtype=np.int32)
    up, down = rng.normal(0, .2, size=(2, 3, 256, 256)).astype("e")
    init = rng.normal(size=(129, 256)).astype("f")
    outputs = []
    for block in (False, True):
        cfg = {"exits": {"mojo": {"options": {
            "l1_cache_bytes": 49152, "l2_cache_bytes": 2097152,
            "panel_brgemm": False, "block_private_depth": block}}}}
        dst = init.copy()
        I.jit(scatter_pair, backend="mojo", configuration=cfg)(x, cuts, routes, ids, up, down, dst)
        outputs.append(dst.view("u4"))
    np.testing.assert_array_equal(*outputs)


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
def test_mixed_width_projection_is_bit_identical_for_empty_and_partial_banks():
    import numpy as np

    rng = np.random.default_rng(72)
    x = rng.normal(size=(176, 256)).astype("e")
    ids = rng.permutation(176)[:171].astype(np.int32)
    cuts = np.array([0, 57, 57, 171], dtype=np.int32)
    routes = rng.permutation(171).astype(np.int32)
    up, down = rng.normal(0, .2, size=(2, 3, 256, 256)).astype("e")
    initial = rng.normal(size=x.shape).astype("f")
    outputs = []
    for enabled in (False, True):
        cfg = {"exits": {"mojo": {"options": {
            "l1_cache_bytes": 49152, "l2_cache_bytes": 2097152,
            "panel_brgemm": False, "wide_register_panels": enabled}}}}
        dst = initial.copy()
        I.jit(scatter_pair, backend="mojo", configuration=cfg)(x, cuts, routes, ids, up, down, dst)
        outputs.append(dst.view("u4"))
    np.testing.assert_array_equal(*outputs)


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("fn", [weighted_difference, deepgemm_fp8_2xacc])
def test_complete_private_panels_preserve_weighted_group_order(fn):
    torch = pytest.importorskip("torch")
    gen = torch.Generator().manual_seed(264)
    dtype = torch.float16 if fn is weighted_difference else torch.float8_e4m3fn
    a, b = [(torch.randint(-9, 10, (m, 3, 128), generator=gen) / 4).to(dtype)
            for m in (128, 256)]
    left, right = [torch.randint(-5, 6, (m, 3), generator=gen) / 4 for m in (128, 2)]
    expected = torch.zeros((128, 256))
    for g in range(3):
        partial = a[:, g].float() @ b[:, g].float().mT
        x, y = left[:, g, None], right[:, g].repeat_interleave(128)[None, :]
        if fn is weighted_difference:
            expected = partial * x - expected * y
        else:
            expected += partial * (x * y)
    if fn is deepgemm_fp8_2xacc:
        expected = expected.bfloat16()
    actual = I.jit(fn, backend="mojo")(a, b, left, right)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("program", [scatter_pair, moe_expert_ffn])
@pytest.mark.parametrize("depth,l1,width", [
    (4096, 49152, 256), (4096, 32768, 128), (3968, 49152, 128),
])
def test_projected_chain_reuse_is_bounded_by_both_phases(program, depth, l1, width, has_brgemm):
    shapes = [(129, depth), (4,)] + [(3075,)] * (3 if program is moe_expert_ffn else 2)
    cc, src = specialize("mojo", program,
                         shapes + [(3, depth, 512), (3, 512, depth), (129, depth)])
    reference = None
    for prepared in (False, True):
        with plan(cc, l1_cache_bytes=l1, l2_cache_bytes=2097152,
                  task_workspace=True, panel_brgemm=prepared) as kernel:
            ir = kernel.compile(src, exit="mojo", through="cpu@formed", text=True)
            assert f"cpu.projected_panel = array<i64: 256, {width}>".encode() in ir
            assert ir.count(b"cpu.task_workspace") == 1
            if reference is not None:
                assert reference == ir
            reference = ir
            products = [line for line in ir.splitlines() if b'"cpu.panel_matmul"' in line]
            assert len(products) == 2
            assert all(f"k = {width} :".encode() in line and f"n = {width} :".encode() in line
                       for line in products)
            vec = kernel.compile(ir, exit="mojo", after="cpu@formed",
                                 through="cpu@vectorized", text=True)
            used = prepared and has_brgemm
            assert vec.count(b"cpu.prepared_accumulate") == (2 if used else 0)
            assert vec.count(b"cpu.register_panel") == (0 if used else 2)


@pytest.mark.parametrize("fn", [scatter_pair, moe_expert_ffn])
def test_prepared_add_requires_a_reduction_grant_on_every_product(fn, has_brgemm):
    shapes = [(129, 256), (4,)] + [(153,)] * (3 if fn is moe_expert_ffn else 2)
    cc, root = specialize("mojo", fn, shapes + [(3, 256, 256)] * 2 + [(129, 256)])
    with plan(cc, l2_cache_bytes=2097152) as native:
        ir = native.compile(root, exit="mojo", through="cpu@formed", text=True)
        assert ir.count(b"cpu.reassoc_dot") == 2
        # One worker owns both products. A shared descriptor is illegal
        # if even one of them requires left-to-right accumulation.
        for limited in (ir.replace(b"cpu.reassoc_dot", b"", 1),
                        ir.replace(b'kir.normalization = "online-eligible"',
                                   b'kir.normalization = "source"')):
            assert limited != ir
            private = native.compile(limited, exit="mojo", after="cpu@formed",
                                     through="cpu@vectorized", text=True)
            assert b"cpu.prepared_panel" not in private
            assert private.count(b"cpu.register_panel") == 2

        vec = native.compile(root, exit="mojo", through="cpu@vectorized", text=True)
        if not has_brgemm:
            assert b"cpu.prepared_panel" not in vec and vec.count(b"cpu.register_panel") == 2
            return
        for before, after in ((b", cpu.reassoc_dot", b""),
                              (b'kir.normalization = "online-eligible"', b'kir.normalization = "source"'),
                              (b'kir.fp_contract = "on"', b'kir.fp_contract = "off"')):
            invalid = vec.replace(before, after, 1)
            assert invalid != vec
            with pytest.raises(I.CompilationError, match="invalid prepared panel"):
                native.compile(invalid, exit="mojo", after="cpu@vectorized")


def test_panel_sum_is_distinct_from_continuous_accumulation():
    import numpy as np

    # All inputs are representable in binary16. A one-term carry followed
    # by the pair below crosses an FP16 boundary after FP32 arithmetic.
    old, first, last = np.array([65504, -65504, 2.**-10], dtype=np.float16).astype(np.float32)
    assert np.float16((old + first) + last) == np.float16(2.**-10)
    assert np.float16(old + (first + last)) == 0
