"""Full-depth matrix filters retain a verified FP16 view for every row group."""

import json
import re

import intentdsl as I
import pytest
from examples import gemm
from intentdsl.native import CompilationError


def config(native=True, *, force=True):
    nodes = {"block": {"decisions": {
        "levels/execution/block::contraction": {"candidate": "512x512x256"}}}}
    if force:
        nodes["dsa"] = {"decisions": {
            "levels/storage/dsa::panel-supply": {"candidate": "resident-filter-16"}}}
    return {"nodes": nodes, "exits": {"bangc": {
        "optimizations": {"exits/bangc::panel-matrix-unit": native}}}}


def compiler(*, native=True, rows=4096, cols=14336, depth=4096, force=True,
             pitch=None, alias=False, wram=1048576, nram=786432, sram=4194304):
    shapes = [(rows, depth), (depth, cols), (rows, cols)]
    cfg = config(native, force=force)
    args = [dict(shape=s, strides=[s[1], 1], alias_group=i) for i, s in enumerate(shapes)]
    if alias:
        args[2]["alias_group"] = 1
    if pitch is not None:
        args[1]["strides"][0] = pitch
    cfg["exits"]["bangc"]["options"] = dict(
        calibration="mlu370", clusters=4, cores=4, isa=372, nram_bytes=nram,
        wram_bytes=wram, sram_bytes=sram, arguments=args)
    return I.Compiler(configuration=cfg)


def test_filter_stages_precede_all_row_pairs():
    with compiler(force=False) as cc:
        ir = cc.compile(I.canonical_ir(gemm), exit="bangc", through="dsa@supplied", text=True)
        package = json.loads(cc.compile(ir, exit="bangc", after="dsa@supplied"))
    assert package["grid"] == [28, 1, 1]
    assert b'memref<1x524288xf16, "weights">' in ir
    assert b"shared_transpose" not in ir
    source = package["source"]
    assert source.rindex("NRAM2WRAM") < source.rindex("for (long long") < source.index("__bang_conv(")
    assert source.count("NRAM2WRAM") == ir.count(b'"dsa.filter_slice"') * 2
    assert "NRAM2SRAM" not in source and "SRAM2WRAM" not in source
    assert "__memcpy_async(" in source and "SRAM2NRAM" in source
    assert 'tile = array<i64: 4096, 512, 4096>' in ir.decode()


@pytest.mark.parametrize("capacity,staged", [(2785280, True), (2785152, False)])
def test_filter_stripes_share_one_global_read_per_slice_with_exact_sram(capacity, staged):
    with compiler(rows=2048, cols=2048, depth=2048, sram=capacity) as cc:
        src = I.canonical_ir(gemm)
        _, report = cc.compile_measured(src, exit="bangc")
        choices = [e["details"] for e in report["events"] if e["action"] == "candidate"
                   and e["details"]["candidate"] == "resident-filter-16"]
        terms = choices[0]["terms"]
        assert terms["filter_read_columns"]["value"] == (512 if staged else 128)
        assert terms["filter_global_reads"]["value"] == (2 if staged else 8)
        assert terms["shared_bytes_per_cluster"]["value"] == 4 * (
            84 * 2048 + (512 * 1024 if staged else 0))
        code = json.loads(cc.compile(src, exit="bangc"))["source"]
    assert code.count("GDRAM2NRAM") == (0 if staged else 2)
    assert code.count("NRAM2WRAM") == 4
    if staged:
        first = code.index("GDRAM2SRAM")
        assert first < code.index("__sync_cluster();", first) < code.index("SRAM2NRAM")
        assert code.index("GDRAM2SRAM", first + 1) < code.index("NRAM2WRAM")


def test_filter_slices_cannot_be_packed_by_different_core_predicates():
    with compiler(rows=2048, cols=2048, depth=2048) as cc:
        ir = cc.compile(I.canonical_ir(gemm), exit="bangc", through="dsa@supplied", text=True).decode()
        first = ir.index('"dsa.filter_slice"')
        second = ir.index('"dsa.filter_slice"', first + 1)
        branch = ir.rindex("scf.if ", first, second)
        bad = ir[:branch] + re.sub(r"scf.if %\w+", "scf.if %memory_core", ir[branch:], count=1)
        assert bad != ir
        with pytest.raises(CompilationError, match="filter"):
            cc.compile(bad, exit="bangc", after="dsa@supplied")


def test_scalar_reads_the_same_pitched_external_rhs():
    with compiler(native=False, rows=513, cols=2048, depth=1024, pitch=2112) as cc:
        ir = cc.compile(I.canonical_ir(gemm), exit="bangc", through="bangc@callable", text=True)
        program = json.loads(cc.compile(I.canonical_ir(gemm), exit="bangc"))
    assert "__bang_conv" not in program["source"]
    assert b"memref<128x1024xf16, strided<[1, 2112]>>" in ir
    assert re.search(rb"arith.muli %arg\d+, %c2112\w* : index", ir)


@pytest.mark.parametrize("rows", [624, 625, 800])
def test_resident_drain_precedes_each_product_and_fences_single_bank(rows):
    with compiler(rows=rows, cols=2048, depth=1024) as cc:
        source = json.loads(cc.compile(I.canonical_ir(gemm), exit="bangc"))["source"]
    body = source.split("__mlu_global__ void tile(", 1)[1]
    drains = [line for line in body.splitlines() if "NRAM2GDRAM" in line]
    assert all("__memcpy_async(" in line for line in drains[:-1])
    assert "__memcpy(" in drains[-1] and len(drains) == body.count("__bang_conv(") + 1
    for stage in body.split("__bang_conv(")[1:]:
        assert stage.index("__sync_io();") < stage.index("__bang_float2half_rn(")
    assert body.rindex("__bang_float2half_rn(") < body.rindex("NRAM2GDRAM")
    assert body.rindex("NRAM2GDRAM") < body.rindex("__sync_cluster();")


@pytest.mark.parametrize("kwargs", [
    dict(cols=14335), dict(depth=4095), dict(depth=4352), dict(depth=256),
    dict(wram=1048575), dict(rows=1), dict(alias=True), dict(pitch=0), dict(pitch=14335)])
def test_invalid_or_partial_filter_stays_out_of_the_candidate_set(kwargs):
    with compiler(force=False, **kwargs) as cc:
        formed = cc.compile(I.canonical_ir(gemm), exit="bangc", through="dsa@formed", text=True)
    assert b"resident-filter" not in formed


@pytest.mark.parametrize("before,after", [
    ("first = 1024 :", "first = 4096 :"),
    ("first = 1024 :", "first = 0 :"),
    ("first = 1024 :", "first = 63 :"),
    ("[1, 14336]", "[1, 14592]"),
    ("[1, 14336]", "[0, 14336]"),
])
def test_restart_checks_bounds_and_slice_coverage(before, after):
    with compiler() as cc:
        ir = cc.compile(I.canonical_ir(gemm), exit="bangc", through="dsa@supplied", text=True).decode()
        bad = ir.replace(before, after)
        assert bad != ir
        with pytest.raises(CompilationError, match="filter"):
            cc.compile(bad, exit="bangc", after="dsa@supplied")


def test_restart_cannot_expand_live_rows():
    with compiler() as cc:
        ir = cc.compile(I.canonical_ir(gemm), exit="bangc", through="dsa@supplied", text=True).decode()
        bad = re.sub(r"rows = \d+ : i64}>", "rows = 999 : i64}>", ir)
        assert bad != ir
        with pytest.raises(CompilationError, match="filter"):
            cc.compile(bad, exit="bangc", after="dsa@supplied")


def test_restart_requires_reassociation():
    with compiler() as cc:
        ir = cc.compile(I.canonical_ir(gemm), exit="bangc", through="dsa@formed", text=True).decode()
        bad = ir.replace("<reassoc,contract>", "<contract>")
        assert bad != ir
        with pytest.raises(CompilationError):
            cc.compile(bad, exit="bangc", after="dsa@formed")


@pytest.mark.parametrize("capacity,rows", [(786432, 44), (771072, 44), (771071, 40)])
def test_explicit_buffers_reserve_the_device_stack(capacity, rows):
    with compiler(nram=capacity) as cc:
        ir = cc.compile(I.canonical_ir(gemm), exit="bangc", through="dsa@supplied", text=True).decode()
        assert f"activation_rows = {rows} : i64" in ir
        size = rows * (4 * 4096 + 6 * 128)
        assert f"scratch_bytes = {size} : i64" in ir
        assert size + 16384 <= capacity


@pytest.mark.parametrize("corruption", ["size", "extra", "missing"])
def test_explicit_budget_requires_exact_allocation_slots(corruption):
    with compiler() as cc:
        ir = cc.compile(I.canonical_ir(gemm), exit="bangc", through="dsa@supplied", text=True).decode()
        if corruption == "size":
            bad = ir.replace("scratch_bytes = 754688", "scratch_bytes = 754560")
        elif corruption == "extra":
            slot = next(line for line in ir.splitlines() if '"dsa.local_alloc"' in line)
            bad = ir.replace(slot, slot + "\n" + re.sub(r"%\d+ =", "%rogue =", slot))
        else:
            bad = ir.replace('2x180224xf16, "shared"', '1x180224xf16, "shared"')
        assert bad != ir
        with pytest.raises(CompilationError, match="capacity"):
            cc.compile(bad, exit="bangc", after="dsa@supplied")


@pytest.mark.parametrize("rows,depth,native", [
    (513, 2048, True), (515, 4096, True),
    (513, 1024, True), (624, 1024, True), (625, 1024, True), (371, 512, False),
])
def test_exact_product_after_reusing_the_preparation_buffers(rows, depth, native):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    if not torch.mlu.is_available():
        pytest.skip("requires a physical MLU")
    rng = torch.Generator().manual_seed(31)
    left = torch.randint(-2, 3, (rows, depth), generator=rng).half()
    rhs = torch.randint(-2, 3, (depth, 2112), generator=rng).half()
    kernel = I.jit(gemm, backend="bangc", configuration=config(native))
    out = kernel(left.to("mlu"), rhs.to("mlu")[:, :2048])
    ref = (left.float() @ rhs[:, :2048].float()).half()
    torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)
