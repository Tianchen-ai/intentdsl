"""A whole output tile per compute core, with independently staged RHS slabs."""
import json

import pytest
import intentdsl as I
from examples import gemm
from intentdsl.native import CompilationError


def configuration(k, overlap, native=True):
    nodes = {"block": {"decisions": {"levels/execution/block::contraction": {
                 "candidate": f"256x256x{k}"}}},
             "dsa": {"decisions": {"levels/storage/dsa::panel-supply": {
                 "candidate": "shared-rhs-16"}}}}
    return {"nodes": nodes, "exits": {"bangc": {
        "optimizations": {"exits/bangc::panel-matrix-unit": native},
        "options": {"matrix_lookahead": overlap}}}}


def compiler(k=192, overlap=True, *, native=True, m=4096, n=14336, depth=4096,
             pitch=None, alias=False, **limits):
    cfg = configuration(k, overlap, native)
    views = [dict(shape=[r, c], strides=[c, 1], alias_group=i)
             for i, (r, c) in enumerate(((m, depth), (depth, n), (m, n)))]
    if pitch is not None:
        views[1]["strides"][0] = pitch
    if alias:
        views[2]["alias_group"] = 0
    opts = cfg["exits"]["bangc"]["options"]
    opts.update(calibration="mlu370", clusters=4, cores=4, isa=372, nram_bytes=786432,
                sram_bytes=4194304, wram_bytes=1048576, arguments=views)
    opts.update(limits)
    return I.Compiler(configuration=cfg)


@pytest.mark.parametrize("k,slab,private", [(128, 2048, 589824), (192, 1536, 753664)])
@pytest.mark.parametrize("overlap", [False, True])
def test_whole_tiles_use_exact_depth_and_identical_shared_storage(k, slab, private, overlap):
    with compiler(k, overlap) as cc:
        ir = cc.compile(I.canonical_ir(gemm), exit="bangc", through="dsa@supplied", text=True)
        pkg = json.loads(cc.compile(ir, after="dsa@supplied", exit="bangc"))
    src = pkg["source"]
    assert pkg["grid"] == [224, 1, 1]
    assert f"scratch_bytes = {private} ".encode() in ir
    assert f"shared_right = memref<2x{slab*256}xf16".encode() in ir
    assert b"shared_transpose" not in ir and b"shared_left" not in ir
    assert ir.count(b'"dsa.filter_slice"') == ir.count(b'"dsa.panel_contract"') > 0
    assert src.count("__bang_conv(") == ir.count(b'"dsa.panel_contract"')
    assert src.count("__MLU_WRAM_SIZE__") == ir.count(b'"dsa.filter_slice"')
    assert f", 15, {8*k}, 3, {8*k}, 15, {128*k}, 3)" in src
    assert f", {k}, 256, 1, 1, 1, 1, 1, 256)" in src
    assert (", 64, 256, 1, 1, 1, 1, 1, 256)" in src) == (k == 192)
    assert ("tail_filter" in ir.decode()) == (k == 192)
    assert any("__memcpy_async" in line and "GDRAM2NRAM" in line
               for line in src.splitlines()) == overlap


@pytest.mark.parametrize("options", [
    dict(m=4095), dict(n=14335), dict(depth=4033), dict(depth=192), dict(alias=True),
    dict(nram_bytes=753664), dict(sram_bytes=32768), dict(wram_bytes=112640), dict(pitch=1),
])
def test_reject_partial_ownership_alias_and_missing_workspace(options):
    with compiler(**options) as cc, pytest.raises(CompilationError):
        cc.compile(I.canonical_ir(gemm), exit="bangc")


def test_packing_must_immediately_precede_the_same_wide_product():
    with compiler() as cc:
        ir = cc.compile(I.canonical_ir(gemm), exit="bangc", through="dsa@supplied", text=True)
        first = next(line for line in ir.splitlines() if b'"dsa.filter_slice"' in line)
        for replacement in (b"", first.replace(b"slice_depth = 192", b"slice_depth = 64")):
            bad = ir.replace(first, replacement, 1)
            assert ir != bad
            with pytest.raises(CompilationError, match="filter"):
                cc.compile(bad, after="dsa@supplied", exit="bangc")


def test_local_matrix_switch_retains_cluster_traffic():
    with compiler(native=False) as cc:
        source = json.loads(cc.compile(I.canonical_ir(gemm), exit="bangc"))["source"]
    assert "GDRAM2SRAM" in source and "NRAM2WRAM" in source and "__bang_conv" not in source


@pytest.mark.parametrize("k", [128, 192])
@pytest.mark.parametrize("overlap", [False, True])
def test_independent_half_issues_keep_the_supply_and_carry(k, overlap):
    supplied, programs = [], []
    for split in (False, True):
        with compiler(k, overlap, split_matrix_rows=split) as cc:
            ir = I.canonical_ir(gemm)
            supplied.append(cc.compile(ir, exit="bangc", through="dsa@supplied", text=True))
            programs.append(json.loads(cc.compile(ir, exit="bangc")))
    assert supplied[0] == supplied[1]
    full, split = programs
    assert full["grid"] == split["grid"] and full["rows"] == split["rows"]
    for op in ("__bang_conv_partial(", "__bang_conv("):
        assert split["source"].count(op) == 2 * full["source"].count(op) > 0
    for op in ("__memcpy_async(", "__sync", "NRAM2WRAM"):
        assert split["source"].count(op) == full["source"].count(op)
    assert f", {k}, 128, 1, 1, 1, 1, 1, 256)" in split["source"]
    assert f" + {128*k})" in split["source"] and " + 32768)" in split["source"]
    assert (", 64, 128, 1, 1, 1, 1, 1, 256)" in split["source"]) == (k == 192)


def test_split_matrix_rows_rejects_unaligned_resume():
    with compiler(split_matrix_rows=True) as cc:
        ir = cc.compile(I.canonical_ir(gemm), exit="bangc", through="bangc@callable", text=True)
        line = next(l for l in ir.splitlines() if b'"bangc_src.wram_conv"' in l)
        assert b"split_rows = true" in line
        for bad in (b"bm = 255", b"bm = 0", b"bm = 2147483648"):
            changed = ir.replace(line, line.replace(b"bm = 256", bad))
            assert ir != changed
            with pytest.raises(CompilationError):
                cc.compile(changed, exit="bangc", after="bangc@callable")


@pytest.mark.parametrize("k,depth", [(128, 1024), (192, 832), (192, 1408), (192, 1536)])
@pytest.mark.parametrize("overlap", [False, True])
def test_cluster_row_ownership_over_partial_and_complete_slabs(k, depth, overlap):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    if not torch.mlu.is_available():
        pytest.skip("requires a physical MLU")
    g = torch.Generator().manual_seed(319)
    x = torch.randint(-2, 3, (1024, depth), generator=g).half()
    w = torch.randint(-2, 3, (depth, 1088), generator=g).half()
    expected = (x.float() @ w[:, :1024].float()).half()
    for split in (False, True):
        cfg = configuration(k, overlap)
        cfg["exits"]["bangc"]["options"]["split_matrix_rows"] = split
        kernel = I.jit(gemm, backend="bangc", configuration=cfg)
        y = kernel(x.to("mlu"), w.to("mlu")[:, :1024])
        torch.testing.assert_close(y.cpu(), expected, rtol=0, atol=0)
