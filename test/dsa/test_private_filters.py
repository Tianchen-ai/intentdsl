"""Private multi-bank filters consume a whole contiguous right panel."""
import json

import pytest

import intentdsl as I
from examples import gemm
from intentdsl.native import CompilationError


def setup(rows=128, depth=128, cols=128, *, pitch=None, tile=None, wram=1048576):
    arrays = [(rows, depth), (depth, cols), (rows, cols)]
    arguments = [dict(shape=list(shape), strides=[shape[1], 1], alias_group=i)
                 for i, shape in enumerate(arrays)]
    if pitch is not None:
        arguments[1]["strides"][0] = pitch
    options = dict(arguments=arguments, isa=372, clusters=4, cores=4, wram_bytes=wram,
                   sram_bytes=4194304, nram_bytes=786432, calibration="mlu370")
    config = {"exits": {"bangc": {"options": options}}}
    if tile:
        config["nodes"] = force(tile)
    return I.Compiler(configuration=config), I.canonical_ir(gemm)


def force(tile):
    return {"block": {"decisions": {
        "levels/execution/block::contraction": {"candidate": tile}}}}


@pytest.mark.parametrize("m,k,n", [(97, 128, 128), (64, 64, 128), (32, 128, 256),
                                   (129, 256, 128)])
def test_full_filter_has_one_verified_pack(m, k, n):
    cc, src = setup(m, k, n, tile=f"16x{n}x{k}")
    ir = cc.compile(src, exit="bangc", through="dsa@supplied", text=True)
    assert ir.count(b'"dsa.filter_slice"') == ir.count(b'"dsa.panel_contract"') == 1
    out = json.loads(cc.compile(ir, after="dsa@supplied", exit="bangc"))["source"]
    body = out[out.index("__mlu_global__"):]
    assert "__MLU_WRAM_SIZE__" in body and "__bang_conv(" in body
    assert body.index("NRAM2WRAM") < body.index("__sync_move();") < body.index("__bang_conv(")


def test_complete_filter_cost_counts_segmented_transfers():
    cc, src = setup()
    _, report = cc.compile_measured(src, exit="bangc")
    entries = [e["details"] for e in report["events"] if e["action"] == "candidate"
               and e["family"].endswith("::contraction")]
    selected, = [item for item in entries if item["selected"]]
    assert selected["terms"]["rhs_dma_segments"]["value"] == 1
    by_id = {item["candidate"]: item["terms"] for item in entries}
    assert by_id["32x64x128"]["rhs_dma_segments"]["value"] == 128
    assert by_id["32x128x128"]["rhs_segment_issue_ns"]["value"] == 0


def test_private_output_dma_is_paid_once_per_wave():
    def costs(m, k):
        cc, src = setup(m, k)
        with cc:
            _, report = cc.compile_measured(src, exit="bangc")
        entries = [e["details"] for e in report["events"] if e["action"] == "candidate"
                   and e["family"].endswith("::contraction")]
        selected, = [item["candidate"] for item in entries if item["selected"]]
        return selected, {item["candidate"]: item["terms"] for item in entries}

    selected, one = costs(128, 128)
    # At low occupancy an individual writer's rectangle limits publication.
    assert selected == "16x128x128"
    assert one["16x128x128"]["output_dma_per_wave"]["value"] == 4096
    assert one["32x128x128"]["output_dma_per_wave"]["value"] == 8192
    assert costs(256, 128)[0] == "32x128x128"
    _, two = costs(128, 256)
    narrow = "16x64x128"
    assert two[narrow]["output_dma_per_wave"] == one[narrow]["output_dma_per_wave"]
    assert two[narrow]["output_dma_per_panel"]["value"] * 2 == pytest.approx(
        one[narrow]["output_dma_per_panel"]["value"])


@pytest.mark.parametrize("side,tile,owner", [
    (512, "256x256x128", "resident-lhs-16"),
    (2048, "512x512x256", "resident-filter-16"),
])
def test_shared_output_uses_physical_core_grid(side, tile, owner):
    cc, src = setup(side, side, side)
    with cc:
        _, report = cc.compile_measured(src, exit="bangc")
    chosen = {e["family"].split("::")[-1]: e["details"] for e in report["events"]
              if e["action"] == "candidate" and e["details"]["selected"]}
    assert chosen["contraction"]["candidate"] == tile
    assert chosen["panel-supply"]["candidate"] == owner
    terms = chosen["contraction"]["terms"]
    assert "output_dma_per_wave" not in terms
    rows, cols, depth = map(int, tile.split("x"))
    assert terms["cluster_waves"]["value"] == (side // rows) * (side // cols) // 4
    assert terms["local_filter_pack_bytes"]["value"] == (cols // 2) * depth * 2


@pytest.mark.parametrize("options", [dict(pitch=160), dict(wram=32767),
                                      dict(depth=192), dict(cols=127)])
def test_private_filter_needs_contiguous_whole_panel_and_capacity(options):
    cc, src = setup(tile="16x128x128", **options)
    with pytest.raises(CompilationError):
        cc.compile(src, exit="bangc")


@pytest.mark.parametrize("damage", ["drop", "offset", "partial"])
def test_replay_requires_fresh_complete_filter(damage):
    cc, src = setup(tile="32x128x128")
    ir = cc.compile(src, exit="bangc", through="dsa@supplied", text=True).decode()
    line, = [line for line in ir.splitlines() if '"dsa.filter_slice"' in line]
    changed = {"drop": "", "offset": line.replace("first = 0", "first = 64"),
               "partial": line.replace("slice_depth = 128", "slice_depth = 64")}[damage]
    assert line != changed
    with pytest.raises(CompilationError, match="filter"):
        cc.compile(ir.replace(line, changed), exit="bangc", after="dsa@supplied")


@pytest.mark.parametrize("m,k,n", [(97, 128, 128), (64, 64, 128), (63, 128, 256),
                                   (129, 256, 128)])
def test_native_multi_bank_row_tail(m, k, n):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    gen = torch.Generator().manual_seed(163)
    a, b = [torch.randint(-3, 4, shape, generator=gen).half() for shape in [(m, k), (k, n)]]
    ref = (a.float() @ b.float()).half()
    kernel = I.jit(gemm, backend="bangc", configuration={"nodes": force(f"16x{n}x{k}")})
    result = kernel(a.to("mlu"), b.to("mlu"))
    torch.testing.assert_close(result.cpu(), ref, rtol=0, atol=0)
