"""Column owners share an activation stripe without sharing their filters."""
import json

import pytest
import intentdsl as I
from examples import gemm
from intentdsl.native import CompilationError


def schedule(overlap=True, native=True, panel=128):
    return {"nodes": {
        "block": {"decisions": {"levels/execution/block::contraction": {
            "candidate": f"256x256x{panel}"}}},
        "dsa": {"decisions": {"levels/storage/dsa::panel-supply": {
            "candidate": "resident-lhs-16"}}}},
        "exits": {"bangc": {"optimizations": {"exits/bangc::panel-matrix-unit": native},
                             "options": {"matrix_lookahead": overlap}}}}


def compiler(*, m=512, n=512, k=512, panel=128, overlap=True, native=True, alias=False,
             padded=False, **sizes):
    cfg = schedule(overlap, native, panel)
    args = [dict(shape=[r, c], strides=[c, 1], alias_group=i)
            for i, (r, c) in enumerate(((m, k), (k, n), (m, n)))]
    if alias:
        args[2]["alias_group"] = 0
    if padded:
        args[1]["strides"][0] += 16
    opts = cfg["exits"]["bangc"]["options"]
    opts.update(calibration="mlu370", clusters=4, cores=4, isa=372, nram_bytes=786432,
                sram_bytes=4194304, wram_bytes=1048576, arguments=args)
    opts.update(sizes)
    return I.Compiler(configuration=cfg)


def test_activation_stripe_physical_traffic():
    with compiler() as cc:
        src = I.canonical_ir(gemm)
        _, report = cc.compile_measured(src, exit="bangc")
        records = {e["details"]["candidate"]: e["details"]["terms"]
                   for e in report["events"] if e["action"] == "candidate"}
        row = records["resident-lhs-16"]
        assert row["private_bytes_per_core"]["value"] == 163840
        assert row["shared_bytes_per_cluster"]["value"] == 393216
        assert row["global_dma_segments"]["value"] == 5
        ir = cc.compile(src, exit="bangc", through="dsa@supplied", text=True)
        assert b"launch_tiles = 4 " in ir and b"scratch_bytes = 163840 " in ir
        assert b"tile = array<i64: 128, 512, 128>" in ir
        assert ir.count(b'"dsa.filter_slice"') == ir.count(b'"dsa.panel_contract"') == 4
        assert cc.compile(ir, exit="bangc", after="dsa@supplied")
        with pytest.raises(CompilationError):
            cc.compile(ir.replace(b"scratch_bytes = 163840", b"scratch_bytes = 163712"),
                       after="dsa@supplied", exit="bangc")


@pytest.mark.parametrize("options", [
    dict(alias=True), dict(padded=True), dict(m=513), dict(n=768), dict(k=128),
    dict(k=383), dict(sram_bytes=2097152, k=8192), dict(wram_bytes=32767),
])
def test_whole_stripe_needs_legal_geometry_and_full_storage(options):
    with compiler(**options) as cc, pytest.raises(CompilationError):
        cc.compile(I.canonical_ir(gemm), exit="bangc")


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("native", [False, True])
def test_activation_stripe_local_substitution(overlap, native):
    with compiler(overlap=overlap, native=native) as cc:
        source = json.loads(cc.compile(I.canonical_ir(gemm), exit="bangc"))["source"]
    assert source.count("GDRAM2SRAM") == 5
    assert source.count("NRAM2WRAM") == 4
    assert ("__bang_conv(" in source) == native
    assert ("__bang_conv_partial(" in source) == native
    assert "__sync_cluster();" in source


def test_activation_stripe_needs_reassociation_on_resume():
    with compiler() as cc:
        ir = cc.compile(I.canonical_ir(gemm), exit="bangc", through="dsa@formed", text=True)
        bad = ir.replace(b"<reassoc,contract>", b"<contract>")
        assert bad != ir
        with pytest.raises(CompilationError):
            cc.compile(bad, exit="bangc", after="dsa@formed")


@pytest.mark.parametrize("rows,depth,panel", [(512, 256, 128), (640, 384, 128),
                                               (1024, 512, 128), (512, 576, 192)])
@pytest.mark.parametrize("overlap", [False, True])
def test_activation_stripe_reuse_multiple_waves(rows, depth, panel, overlap):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    gen = torch.Generator().manual_seed(526)
    a, b = [torch.randint(-3, 4, shape, generator=gen).half()
            for shape in [(rows, depth), (depth, 512)]]
    ref = (a.float() @ b.float()).half()
    fn = I.jit(gemm, backend="bangc", configuration=schedule(overlap, panel=panel))
    torch.testing.assert_close(fn(a.to("mlu"), b.to("mlu")).cpu(), ref, rtol=0, atol=0)
