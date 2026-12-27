"""Disjoint causal owners can start longest-first without permuting any reduction."""

import json

import pytest

from compiler_profiles import profile, segment_config, specialize
from examples import attention_power, online_attention
from intentdsl.runtime.kir.binding import schedules


def launch(target, rows, heads, *, program=attention_power, tile="128x64", cache=96,
           processors=170, **policies):
    shape = (1, heads, rows, 64 if tile.startswith("32x") else 128)
    outputs = [shape[:-1]] if program is attention_power else []
    cc, ir = specialize(target, program, [shape] * 4 + outputs + [None])
    cfg = segment_config(target, tile, **policies)
    opts = cfg["exits"][target]["options"]
    opts.update(l2_cache_bytes=cache << 20, sm_count=processors)
    with cc.derive(profile(target, 120)).derive(cfg) as c:
        stage = c.compile(ir, exit=target, through="block@segments", text=True)
        source = json.loads(c.compile(ir, exit=target))["source"]
    return stage, source


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("program", [online_attention, attention_power])
@pytest.mark.parametrize("n,heads,tile", [
    (2048, 16, "128x64"), (1537, 16, "128x64"), (1024, 8, "32x128"),
])
def test_order_preserves_launch_transfers_and_per_owner_code(target, program, n, heads, tile):
    stage, actual = launch(target, n, heads, program=program, tile=tile)
    assert b"block.segment_outer_fast" in stage
    assert b"block.segment_longest_first" in stage
    _, forced = launch(target, n, heads, program=program, tile=tile, **{
        "segment-outer-fast": True, "segment-longest-first": True,
    })
    assert actual == forced
    if target == "cutile":
        assert "ct.load(" in actual


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("opts", [
    {"cache": 4}, {"processors": 256}, {"processors": 127},
    {"segment-outer-fast": False}, {"segment-transfers": True},
    {"bound-segments": True}, {"joint-moment": False},
])
def test_order_requires_cache_capacity_and_an_exposed_second_wave(target, opts):
    stage, _ = launch(target, 2048, 16, **opts)
    assert b"block.segment_outer_fast" not in stage
    assert b"block.segment_longest_first" not in stage


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_underfilled_prefix_can_reach_an_extra_owner_grid_within_budget(target):
    q = (1, 8, 1024, 64)
    cc, ir = specialize(target, attention_power, [q] * 4 + [q[:-1], None])
    with cc.derive(profile(target, 120)) as c:
        _, report = c.compile(ir, exit=target, explain=True)
    ranked = report["alternatives"][0]["ranked"]
    first, second = schedules._structural_order(ranked)[:2]
    head, other = [next(row for row in ranked if row["candidate"] == name)
                   for name in (first, second)]
    assert head["grid_waves"] == 1 and other["grid_waves"] == 2
    assert head["longest_prefix"] > head["segments"]
    assert other["blocks"] > head["blocks"]
    assert schedules._competitive(other, head["ns"], head)
    far = dict(other, ns=10 * head["ns"])
    assert not schedules._competitive(far, head["ns"], head)
