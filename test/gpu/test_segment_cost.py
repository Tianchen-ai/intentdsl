"""The traffic model follows the same prefix clipping and view layout as lowering."""

import json
import math
from pathlib import Path

import pytest

from compiler_profiles import profile, segment_config, specialize
from examples import attention_statistics, online_attention, online_grouped_causal, online_window_attention


def costs(sm, rows, members, *, bounded=True, padded=False):
    q = (2, 8, rows, 128)
    k = (2, 8, members, 128)
    cc, ir = specialize("triton", online_attention, [q, k, k, q, None])
    cfg = segment_config("triton", **{"bound-segments": bounded})
    opts = cfg["exits"]["triton"]["options"]
    opts.update(profile("triton", sm)["exits"]["triton"]["options"])
    args = cc.configuration["exits"]["triton"]["options"]["arguments"]
    if padded:
        args[2]["strides"][0] += 128
    opts["arguments"] = args
    with cc.derive(cfg) as c:
        _, report = c.compile(ir, exit="triton", through="block@decided", explain=True)
    return {d["candidate"]: {k: v["value"] for k, v in d["terms"].items()}
            for e in report["events"] if e["action"] == "candidate"
            and "visited_members" in (d := e["details"]).get("terms", {})}


@pytest.mark.parametrize("sm", [90, 120])
@pytest.mark.parametrize("rows,members", [(4096, 4096), (513, 385), (385, 513), (193, 64)])
@pytest.mark.parametrize("bounded", [True, False])
def test_panel_counts_match_the_emitted_upper_bound(sm, rows, members, bounded):
    terms = costs(sm, rows, members, bounded=bounded)
    assert terms
    for key, report in terms.items():
        m, n = (int(x) for x in key.split("x"))
        visits = [min(base + m, members) if bounded and members > n else members
                  for base in range(0, rows, m)]
        expected = sum(math.ceil(end / n) for end in visits) / len(visits)
        assert report["segments"] == pytest.approx(expected)
        assert report["visited_members"] == pytest.approx(sum(visits) / len(visits))


@pytest.mark.parametrize("sm", [90, 120])
@pytest.mark.parametrize("padded", [False, True])
def test_bandwidth_uses_the_verified_layout(sm, padded):
    path = Path(__file__).parents[2] / f"exits/triton/capabilities/sm{sm}.calibration.json"
    facts = json.loads(path.read_text())["facts"]
    name = "read_16_dram_bw" if padded else "read_1_dram_bw"
    arms = costs(sm, 4096, 4096, padded=padded)
    assert arms
    for row in arms.values():
        assert row["panel_bandwidth"] == pytest.approx(facts[name]["value"])
        assert row["traffic"] == pytest.approx(
            row["bytes"] / (row["wave_utilization"] * facts[name]["value"])
        )


def test_replicated_panel_cost_is_visible_without_changing_the_native_contract():
    terms = costs(120, 4096, 4096)
    high, low = terms["128x64"], terms["128x32"]
    assert high["warp_rhs_words"] == 128 and low["warp_rhs_words"] == 64
    assert high["warp_peak_words"] == 272 and low["warp_peak_words"] == 184
    assert high["warp_peak_words"] > high["warp_limit_words"] > low["warp_peak_words"]
    assert "warp_rhs_words" not in costs(90, 4096, 4096)["128x64"]


def prefix(groups=4, capacity=96 << 20, padded=False, node=None, local=None, **options):
    q = (2, 32, 4096, 128)
    kv = (2, 32 // groups, 4096, 128)
    fn = online_grouped_causal if groups > 1 else online_attention
    cc, ir = specialize("triton", fn, [q, kv, kv, q, None])
    cfg = profile("triton", 120)
    opts = cfg["exits"]["triton"]["options"]
    opts.pop("host_descriptors")
    args = cc.configuration["exits"]["triton"]["options"]["arguments"]
    if padded:
        args[2]["strides"][0] += 128
    opts.update(host_descriptor_abi=True, l2_cache_bytes=capacity, arguments=args, **options)
    if node:
        cfg["nodes"] = {"block": {"optimizations": node}}
    if local:
        cfg["exits"]["triton"]["optimizations"] = local
    with cc.derive(cfg) as c:
        stage = c.compile(ir, exit="triton", through="block@decided", text=True)
        return stage, json.loads(c.compile_runtime(ir, exit="triton")[0])


@pytest.mark.parametrize("groups", [1, 4])
def test_only_shared_member_panels_sweep_over_complete_outer_groups(groups):
    stage, chosen = prefix(groups)
    assert (b"block.segment_outer_fast" in stage) == (groups > 1)
    assert (b"block.segment_longest_first" in stage) == (groups > 1)
    assert "host_descriptors" not in chosen and "tl.load(" in chosen["source"]
    assert b"block.segment_transfers = false" in stage


@pytest.mark.parametrize("options", [
    dict(capacity=0), dict(capacity=4 << 20), dict(padded=True),
    dict(host_descriptors=True), dict(warp_prefix_loads=False),
])
def test_unconfirmed_or_explicit_transfers_keep_their_original_order(options):
    stage, _ = prefix(**options)
    assert b"block.segment_outer_fast" not in stage
    assert b"block.segment_longest_first" not in stage
    assert b"block.segment_transfers = true" in stage


@pytest.mark.parametrize("node,local,expected", [
    (True, None, True), (None, True, True), (False, None, False),
    (False, True, True), (True, False, False),
])
def test_explicit_transfer_choice_precedes_automatic_placement(node, local, expected):
    key = "levels/execution/block::segment-transfers"
    stage, pkg = prefix(node={key: node} if node is not None else None,
                        local={key: local} if local is not None else None)
    assert (b"block.segment_transfers = true" in stage) == expected
    assert ("host_descriptors" in pkg) == expected
    assert b"block.segment_outer_fast" not in stage


def test_explicit_false_order_is_distinct_from_an_unspecified_policy():
    key = "levels/execution/block::segment-outer-fast"
    stage, _ = prefix(node={key: False})
    assert b"block.segment_outer_fast" not in stage
    assert b"block.segment_transfers = true" in stage


def _automatic(fn, sm, q, kv, tile, *, cache_mib=50, **controls):
    extra = [q[:-1]] * 3 if fn is attention_statistics else []
    cc, source = specialize("triton", fn, [q, kv, kv, q, *extra, None])
    config = profile("triton", sm)
    opts = config["exits"]["triton"]["options"]
    opts.pop("host_descriptors")
    opts.update(host_descriptor_abi=True, registers=65536, l2_cache_bytes=cache_mib << 20)
    config["nodes"] = segment_config("triton", tile, **controls)["nodes"]
    with cc.derive(config) as compiler:
        stage = compiler.compile(source, exit="triton", through="block@segments", text=True)
        native = json.loads(compiler.compile_runtime(source, exit="triton")[0])
    return stage, native


@pytest.mark.parametrize("sm,tile", [(90, "128x128"), (120, "128x64")])
def test_shared_window_sweep_retains_both_edges_and_cache_bound(sm, tile):
    params = online_window_attention, sm, (2, 32, 4096, 128), (2, 8, 4096, 128), tile
    stage, native = _automatic(*params)
    assert b"block.member_band" in stage and b"block.prefix_split" in stage
    assert (b"block.segment_longest_first" in stage) == (sm == 120)
    assert not native.get("host_descriptors")
    assert native["grid"] == [2048, 1, 1]
    for opts in ({"cache_mib": 2}, {"segment-transfers": True}, {"joint-moment": True}):
        stage, native = _automatic(*params, **opts)
        assert b"block.segment_transfers = true" in stage
        if sm == 90:
            assert native["source"].count("tl.make_tensor_descriptor(") == 4
        else:
            assert len(native["host_descriptors"]) == 4
        assert b"block.segment_longest_first" not in stage


@pytest.mark.parametrize("sharing", [2, 4, 8])
def test_staged_sweep_completes_each_sharing_group(sharing):
    stage, native = _automatic(online_grouped_causal, 90, (2, 32, 4096, 128),
                               (2, 32 // sharing, 4096, 128), "128x128", cache_mib=96)
    assert f"block.segment_outer_width = {sharing} :".encode() in stage
    assert b"block.segment_longest_first" in stage and b"block.segment_outer_fast" not in stage
    assert native["host_descriptors"] and native["grid"] == [2048, 1, 1]


@pytest.mark.parametrize("sm", [90, 120])
@pytest.mark.parametrize("fn", [online_attention, attention_statistics])
def test_wide_prefix_direct_loads_are_limited_to_complete_short_grids(sm, fn):
    for heads, rows, pinned, direct, balanced in [
        (8, 1024, {}, True, False),
        (16, 1024, {}, False, True),
        (8, 1024, {"segment-transfers": True}, False, False),
        (16, 1024, {"segment-transfers": True}, False, False),
        (8, 1023, {}, False, False),
    ]:
        q = (1, heads, rows, 64)
        stage, native = _automatic(fn, sm, q, q, "64x128", **pinned)
        assert (b"block.segment_transfers = false" in stage) == direct
        assert ("tl.load(" in native["source"]) if direct else native.get("host_descriptors")
        # A two-wave grid still uses descriptors. Only the independent row
        # owners are reordered, and an explicit transfer control pins both.
        assert (b"block.segment_longest_first" in stage) == balanced
        assert (b"block.segment_outer_fast" in stage) == balanced
