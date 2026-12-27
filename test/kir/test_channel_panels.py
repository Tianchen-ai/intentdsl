"""Quotient/remainder projections and uniform counts are independent proofs."""

import json
import re
import intentdsl as I
import pytest
from examples.reductions.ops import batch_norm_training
from test_interval_folds import profile
from test_segmented_programs import specialize


def training(target, spatial=4096, *, strided=False, overlap=None, batch=32, **hints):
    x, channel = (batch, 64, spatial), (64,)
    cc, ir = specialize(target, batch_norm_training,
                        [x, channel, channel, channel, channel, x, channel, channel, None, None])
    cfg = profile(target)
    if overlap is not None:
        cfg.setdefault("nodes", {}).setdefault("block", {})["optimizations"] = {
            "levels/execution/block::member-read-overlap": overlap}
    cfg["exits"][target]["options"].update(hints)
    if strided:
        views = cc.configuration["exits"][target]["options"]["arguments"]
        for i in (0, 5):
            views[i]["strides"] = [64 * spatial * 2, spatial * 2, 2]
        cfg["exits"][target]["options"]["arguments"] = views
    with cc.derive(cfg) as c:
        lowered = c.compile(ir, exit=target, through=target + "@callable", text=True).decode()
        obj = json.loads(c.compile_runtime(ir, exit=target)[0])
    return lowered, obj


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_pair_independent_member_reads_with_sequential_updates(target):
    ir, obj = training(target, overlap=True, registers=65536)
    sweep = ir.split("scf.for ", 1)[1].split("scf.yield", 1)[0]
    reads = (".rect_read" if target == "cutile" else ".tile_read")
    assert sweep.count(reads) == 2
    assert sweep.rindex(reads) < sweep.index("arith.divf")
    assert sweep.count("arith.divf") == 2
    assert "in range(0,131072,8192)" in obj["source"]
    assert obj["source"].count(".reduce((") == 1
    _, default = training(target, registers=65536)
    assert ("in range(0,131072,8192)" in default["source"]) == (target == "triton")
    if target == "cutile":
        assert obj["source"].count("shape=(1,1,4096)") == 2
        assert "ct.gather(v0," not in obj["source"]
    for config in (dict(overlap=False), dict(overlap=True, registers=32768),
                   dict(overlap=True, batch=31), dict(overlap=True, spatial=4093),
                   dict(overlap=True, strided=True)):
        _, control = training(target, **config)
        assert not re.search(r"in range\(0,\d+,8192\)", control["source"])


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_complete_rows_issue_one_uniform_count_and_one_panel(target):
    ir, obj = training(target, overlap=False)
    sweep = ir.split("scf.for ", 1)[1].split("scf.yield", 1)[0]
    division, = [line for line in sweep.splitlines() if "arith.divf" in line]
    assert re.search(r": f32\b", division), division
    assert "arith.shrui" in sweep
    # A subrow packet needs just one scalar remainder. No lane should
    # calculate its own row or column origin.
    residues = [line for line in sweep.splitlines() if "arith.remui" in line]
    assert all("tensor<" not in line for line in residues)
    assert len(residues) == (1 if target == "cutile" else 0)
    assert ".summary_collect" in ir
    if target == "cutile":
        src = obj["source"]
        assert src.count("ct.load(v0,") == 2
        assert src.count("ct.store(v5,") == 1
        assert any(row["native"].get("num_worker_warps") == 8 for row in obj["rows"])


@pytest.mark.parametrize("length", [2048, 4096, 8192])
def test_a_flattened_sweep_uses_complete_packets_inside_each_row(length):
    _, obj = training("cutile", spatial=length)
    src = obj["source"]
    assert f"in range(0,{32 * length},2048)" in src
    assert re.search(r"ct.load\(v0,.*shape=\(1,1,2048\).*allow_tma=True", src)
    assert "ct.gather(v0," not in src


@pytest.mark.parametrize("options", [
    {"allow_tma": False}, {"max_threads": 128}, {"registers": 32768},
    {"dynamic_shared_per_block": 4096}, {"contiguous_owner_rows": False},
])
def test_staged_summary_needs_a_real_packet_budget(options):
    _, obj = training("cutile", **options)
    assert "in range(0,131072,2048)" not in obj["source"]
    assert not re.search(r"ct.load\(v0,.*shape=\(1,1,2048\).*allow_tma=True", obj["source"])


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_nonuniform_tail_retains_per_lane_counts(target):
    ir, _ = training(target, spatial=4093)
    sweep = ir.split("scf.for ", 1)[1].split("scf.yield", 1)[0]
    assert any("arith.divf" in line and "tensor<" in line for line in sweep.splitlines())


def test_row_proof_does_not_override_a_nonunit_last_stride():
    _, obj = training("cutile", strided=True)
    assert "ct.gather(v0," in obj["source"]
    assert "ct.load(v0," not in obj["source"] and "ct.store(v5," not in obj["source"]


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_output_strip_uses_its_live_values_and_exact_inner_extent(target):
    _, full = training(target)
    _, strided = training(target, strided=True)
    def width(artifact):
        loops = re.findall(r"in range\(0,4096,(\d+)\)", artifact["source"])
        return int(loops[-1]) if loops else 4096
    assert 512 < width(full) <= 4096
    assert width(strided) == 512


@pytest.mark.parametrize("max_threads", [256, 512, 1024])
def test_collective_width_respects_the_running_device(max_threads):
    _, obj = training("triton", max_threads=max_threads)
    groups = {r["native"]["num_warps"] for r in obj["rows"]}
    assert max(groups) == max_threads // 32
    assert groups.issuperset({4, 8})


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("spatial", [4096, 4093])
@pytest.mark.parametrize("overlap", [False, True])
def test_horizontal_moments_and_running_updates_on_device(target, spatial, overlap):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile" if target == "cutile" else "triton")
    data = torch.arange(4 * 7 * spatial, device="cuda").reshape(4, 7, spatial)
    x = ((data % 17).half() - 8) * 0.25
    x[:, 1] = 3
    x[-1, 2, -1] = torch.nan
    gain = torch.linspace(0.5, 1.25, 7, device="cuda")
    offset = 0.25 - gain
    previous = gain.clone()
    variance = gain.square()
    y = torch.full_like(x, torch.nan)
    mean, inv = [torch.empty_like(gain) for _ in range(2)]
    config = {"nodes": {"block": {"optimizations": {
        "levels/execution/block::member-read-overlap": overlap}}}}
    kernel = I.jit(batch_norm_training, backend=target, configuration=config)
    kernel.prepare(x, gain, offset, previous, variance, 0.0001, 0.25,
                   outputs=(y, mean, inv)).execute()
    ref = x.double()
    var, center = torch.var_mean(ref, dim=(0, 2), correction=0)
    scale = torch.rsqrt(var + 0.0001)
    expected = (ref - center[None, :, None]) * scale[None, :, None]
    expected = expected * gain[None, :, None] + offset[None, :, None]
    torch.testing.assert_close(y, expected.half(), rtol=2e-3, atol=5e-4, equal_nan=True)
    for observed, truth in (
        (mean, center), (inv, scale),
        (previous, 0.75 * gain.double() + 0.25 * center),
        (variance, 0.75 * gain.double().square() + 0.25 * ref.var((0, 2), correction=1)),
    ):
        torch.testing.assert_close(observed, truth.float(), rtol=2e-5, atol=1e-5, equal_nan=True)
