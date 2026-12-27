"""Only the complete inner products may use a matrix instruction."""

import json

import pytest

import intentdsl as I
from examples.quantization.ops import scaled_fp8_splitk_matmul
from test_segmented_programs import specialize


def shapes(m=4096, n=14336, g=4, s=4, w=256):
    return [(m, g, s, w), (g, s, w, n), (m, n), None, None]


def config(active=True):
    return {"nodes": {"block": {"optimizations": {
        "levels/execution/block::ordered-panel-products": active,
    }}}}


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("sm", [90, 120])
@pytest.mark.parametrize("dims", [shapes(), shapes(48, 96, 3, 5, 64)])
def test_owner_panels_keep_narrow_update_inside_the_ordered_loop(target, sm, dims):
    cc, ir = specialize(target, scaled_fp8_splitk_matmul, dims)
    cfg = config()
    cfg["exits"] = {target: {"options": {"sm": sm, "calibration": f"sm{sm}", "allow_tma": True}}}
    with cc.derive(cfg) as c:
        stage = c.compile(ir, exit=target, through="block@segments", text=True)
        artifact = json.loads(c.compile_runtime(ir, exit=target)[0])
    assert b"block.ordered_panels" in stage
    assert stage.count(b"scf.for ") == 2 and stage.count(b'"block.tile_dot"') == 1
    outer, update = stage.split(b"scf.yield ", 1)
    assert b"arith.truncf" not in outer and b"arith.addf" not in outer
    assert update.count(b"arith.mulf") == 2
    assert update.index(b"arith.mulf") < update.index(b"arith.truncf") < update.index(b"arith.addf")
    assert update.index(b"arith.addf") < update.index(b"scf.yield")
    assert b"block.exact_acc" in stage and b"atomic" not in stage
    m, n = dims[2]
    assert artifact["grid"] == [m*n // artifact["rows"][0]["rows"], 1, 1]
    src = artifact["source"]
    if target == "triton":
        assert src.count("tl.dot(") == 1 and "max_num_imprecise_acc=0" in src
    else:
        assert src.count("ct.mma(") == 1 and src.count("ct.mul(") == 2
        assert src.count("ct.load(") == 3 and src.count("ct.store(") == 1
        assert "ct.gather(" not in src and "ct.scatter(" not in src
        assert src.index("ct.load(v2,") < src.index(" in range(") < src.index("ct.store(v2,")
        assert "ct.add(" in src and src.count("rounding_mode=ct.RoundingMode.RN") >= 3
        occupancy = {row["native"]["occupancy"] for row in artifact["rows"]}
        assert occupancy == (({1, 2} if sm == 90 else {1}) if m == 4096 else {2, 4, 8})
        if m == 4096:
            wide = [r for r in artifact["rows"] if r["native"].get("num_worker_warps") == 8]
            assert wide
            if sm == 120:
                assert artifact["rows"] == wide
            assert artifact["rows"][0]["rows"] == (8192 if sm == 90 else 16384)
            geometry = b"128, 64, 128" if sm == 90 else b"128, 128, 64"
            assert b"block.ordered_panels = array<i64: " + geometry + b">" in stage


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("reason", [
    "switch", "strict", "contract", "alias", "depth_tail", "row_tail", "column_tail", "allocation",
])
def test_unsupported_panel_keeps_the_ordinary_author(target, reason):
    dims = shapes(m=65 if reason == "row_tail" else 64, n=129 if reason == "column_tail" else 128,
                  w=97 if reason == "depth_tail" else 64)
    cc, ir = specialize(target, scaled_fp8_splitk_matmul, dims)
    cfg = config(reason != "switch")
    options = {}
    if reason == "strict":
        ir = ir.replace(b"kir.structured,", b"kir.structured, kir.strict_numerics,")
    elif reason == "contract":
        options["float32_matmul_precision"] = "highest"
    elif reason == "alias":
        args = cc.configuration["exits"][target]["options"]["arguments"]
        args[2]["alias_group"] = args[0]["alias_group"]
        options["arguments"] = args
    elif reason == "allocation":
        options["dynamic_shared_per_block"] = 512
    cfg["exits"] = {target: {"options": options}}
    with cc.derive(cfg) as c:
        stage = c.compile(ir, exit=target, through="block@segments", text=True)
    assert b"block.ordered_panels" not in stage and b"kir.tensor_contract" in stage


@pytest.mark.parametrize("sm,geometry", [(90, b"128, 64, 128"), (120, b"128, 128, 64")])
def test_rectangular_ordered_issue_requires_the_original_shape_and_budget(sm, geometry):
    cc, ir = specialize("cutile", scaled_fp8_splitk_matmul, shapes(2048, 8192, 3, 5, 128))
    opts = dict(sm=sm, calibration=f"sm{sm}", allow_tma=True, registers=65536)
    with cc.derive({"exits": {"cutile": {"options": opts}}}) as c:
        stage = c.compile(ir, exit="cutile", through="cutile@callable", text=True)
        key = b"block.ordered_panels = array<i64: " + geometry + b">"
        assert key in stage
        for bad in (stage.replace(key, b"block.ordered_panels = array<i64: 64, 64, 128>"),
                    stage.replace(b"block.exact_acc, ", b"")):
            assert bad != stage
            with pytest.raises(I.CompilationError, match="ordered panel|accumulat"):
                c.compile(bad, exit="cutile", after="cutile@callable")
    with cc.derive({"exits": {"cutile": {"options": dict(opts, registers=32768)}}}) as small:
        fallback = small.compile(ir, exit="cutile", through="block@segments", text=True)
        assert key not in fallback
        with pytest.raises(I.CompilationError, match="ordered panel|budget"):
            small.compile(stage, exit="cutile", after="cutile@callable")


def test_register_fed_wide_carry_requires_the_proved_worker_team():
    cc, ir = specialize("cutile", scaled_fp8_splitk_matmul, shapes())
    opts = dict(sm=120, calibration="sm120", allow_tma=True, registers=65536)
    with cc.derive({"exits": {"cutile": {"options": opts}}}) as c:
        stage = c.compile(ir, exit="cutile", through="cutile@callable", text=True)
        key = b"ct_src.carry_workers = 8"
        assert key in stage
        for invalid in (b"ct_src.carry_workers = 4", b"ct_src.ignore = 8"):
            with pytest.raises(I.CompilationError, match="carry worker count"):
                c.compile(stage.replace(key, invalid), exit="cutile", after="cutile@callable")
    for override in (dict(wide_matrix_workers=False), dict(max_threads=256)):
        with cc.derive({"exits": {"cutile": {"options": {**opts, **override}}}}) as c:
            other = c.compile(ir, exit="cutile", through="cutile@callable", text=True)
            assert b"block.ordered_panels = array<i64: 64, 128, 64>" in other
            assert b"ct_src.carry_workers" not in other


def test_ordered_worker_budget_is_checked_at_replay():
    cc, ir = specialize("cutile", scaled_fp8_splitk_matmul, shapes())
    options = {"sm": 90, "calibration": "sm90", "allow_tma": True}
    with cc.derive({"exits": {"cutile": {"options": options}}}) as c:
        stage = c.compile(ir, exit="cutile", through="cutile@callable", text=True)
        assert b"ct_src.offer_carry_workers" in stage
        broken = stage.replace(b"ct_src.offer_carry_workers", b"ct_src.no_offer")
        with pytest.raises((RuntimeError, ValueError), match="carry worker offer"):
            c.compile(broken, exit="cutile", after="cutile@callable")


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("dims", [shapes(128, 128, 2, 3, 256), shapes(48, 96, 3, 5, 64)])
def test_split_rounding_on_top_of_nonzero_storage(target, dims):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (9, 12):
        pytest.skip("requires a supported FP8 CUDA target")
    from rvv_support import require_backend
    require_backend(target)
    seed = torch.Generator().manual_seed(83)
    def panel(shape):
        return (torch.randint(-4, 5, shape, generator=seed) / 32).float()
    a, b = panel(dims[0]), panel(dims[1])
    c = (torch.randn(dims[2], generator=seed) * 10).half()
    # The second split disappears between the first and third if the
    # narrow ordered state is respected. An FP32 aggregate would retain it.
    a[0].zero_()
    b[..., 0].zero_()
    c[0, 0] = 0
    a[0, 0, :3, 0] = torch.tensor([16., 1., 16.])
    b[0, :3, 0, 0] = torch.tensor([256., 1., -256.])
    x, y = [v.to(torch.float8_e4m3fn).cuda() for v in (a, b)]
    out = c.cuda()
    left, right = -2., -.5
    ref = out.clone()
    for lhs, rhs in zip(x.double().unbind(2), y.double().unbind(1), strict=True):
        part = torch.tensordot(lhs, rhs, dims=([1, 2], [0, 1]))
        ref.add_((part * left * right).half())
    assert ref[0, 0].item() == 0.
    I.jit(scaled_fp8_splitk_matmul, backend=target, configuration=config())(x, y, out, left, right)
    torch.testing.assert_close(out, ref, rtol=0., atol=0.)


@pytest.mark.parametrize("sm,allowed,registers,budget,wide,widen", [
    (90, True, 65536, 232448, True, True),
    (90, True, 65536, 40960, True, False),
    (90, False, 65536, 232448, False, False),
    (90, True, 49152, 232448, False, True),
    (120, True, 65536, 101376, False, False),
])
def test_ordered_descriptor_tiles_require_staging_and_register_capacity(
        sm, allowed, registers, budget, wide, widen):
    cc, ir = specialize("triton", scaled_fp8_splitk_matmul, shapes())
    opts = dict(sm=sm, calibration=f"sm{sm}", allow_tma=allowed,
                registers=registers, dynamic_shared_per_block=budget)
    with cc.derive({"exits": {"triton": {"options": opts}}}) as c:
        tiles = c.compile(ir, exit="triton", through="block@segments", text=True)
        assert (b"block.ordered_panels = array<i64: 64, 128, 64>" in tiles) == wide
        assert (tiles.count(b"arith.extf") == 2) == widen
        assert tiles.count(b'"block.tile_dot"') == 1 and b"block.exact_acc" in tiles
        if widen:
            assert b"f8E4M3FN> to tensor<64x" in tiles
            assert b"max_num_imprecise_acc=0" in c.compile(ir, exit="triton")
            canonical = c.compile(ir, exit="triton", through="kir@canonical", text=True)
            for attr, mode in ((b"kir.fp8_dot", b"native"), (b"kir.f16_dot", b"fp32-product")):
                protected = canonical.replace(attr + b' = "unspecified"', attr + b' = "' + mode + b'"')
                assert protected != canonical
                stage = c.compile(protected, exit="triton", after="kir@canonical",
                                  through="block@segments", text=True)
                assert b"arith.extf" not in stage


def test_issued_product_rechecks_physical_budget_on_resume():
    cc, ir = specialize("triton", scaled_fp8_splitk_matmul, shapes())
    opts = dict(sm=90, calibration="sm90", allow_tma=True, registers=65536,
                dynamic_shared_per_block=32768, max_threads=128)
    with cc.derive({"exits": {"triton": {"options": opts}}}) as c:
        stage = c.compile(ir, exit="triton", through="triton@callable", text=True)
        rows = json.loads(c.compile(stage, exit="triton", after="triton@callable"))["rows"]
        assert [r["native"] for r in rows] == [{"num_warps": 4, "num_stages": 2}]
        forged = stage.replace(b"block.ordered_panels = array<i64: 64, 128, 64>",
                               b"block.ordered_panels = array<i64: 64, 64, 64>")
        assert forged != stage
        with pytest.raises(I.CompilationError, match="shape contract"):
            c.compile(forged, exit="triton", after="triton@callable")
