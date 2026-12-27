"""Destination ownership for overlapping ranges carrying an ordinal label."""

import json

import intentdsl as I
import pytest

from compiler_profiles import profile, specialize
from examples.indexing.ops import mark_route_blocks


@I.kernel
def labels(start: I.In[I.i32, ("N",)], end: I.In[I.i32, ("N",)],
           output: I.InOut[I.i32, ("K",)]):
    for i in I.parallel(start.dim(0)):
        output[I.cast(start[i], I.index):I.cast(end[i], I.index)] = I.cast(i, I.i32)


@I.kernel
def different_value(start: I.In[I.i32, ("N",)], end: I.In[I.i32, ("N",)],
                    output: I.InOut[I.i32, ("K",)]):
    for i in I.parallel(start.dim(0)):
        output[I.cast(start[i], I.index):I.cast(end[i], I.index)] = start[i]


def lower(target, fn, *, enabled=True, stride=1, alias=False, capacity=128):
    shapes = [(65,), (capacity,)] if fn is mark_route_blocks else [(64,), (64,), (capacity,)]
    cc, ir = specialize(target, fn, shapes)
    cfg = profile(target)
    views = cc.configuration["exits"][target]["options"]["arguments"]
    views[-1]["strides"] = [stride]
    if alias:
        views[-1]["alias_group"] = views[0]["alias_group"]
    cfg["exits"][target]["options"].update(arguments=views)
    cfg["nodes"] = {"block": {"optimizations": {"levels/execution/block::interval-labels": enabled}}}
    with cc.derive(cfg) as c:
        stage = c.compile(ir, exit=target, through="block@formed", text=True)
        return stage, json.loads(c.compile_runtime(ir, exit=target)[0])["source"]


@pytest.mark.parametrize("target", ["cutile", "triton"])
@pytest.mark.parametrize("fn", [mark_route_blocks, labels])
def test_inverse_projection_is_an_integer_rank_maximum(target, fn):
    stage, source = lower(target, fn)
    original, _ = lower(target, fn, enabled=False)
    assert b"scf.if" in stage and stage.count(b"scf.for ") == 1
    assert original.count(b"scf.for ") == 2
    assert ".max(" in source
    assert "while " not in source


@pytest.mark.parametrize("reason", [dict(stride=2), dict(alias=True), dict(capacity=4096)])
def test_requires_disjoint_views_contiguous_output_and_resident_relation(reason):
    stage, _ = lower("cutile", labels, **reason)
    assert stage.count(b"scf.for ") == 2


def test_labels_must_be_the_ordinal():
    stage, _ = lower("triton", different_value)
    assert stage.count(b"scf.for ") == 2


@pytest.mark.parametrize("target", ["cutile", "triton"])
def test_overlaps_empty_intervals_and_holes_match_original_execution(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    starts, ends = [0] * 65, [0] * 65
    starts[0], ends[0] = 7, 63
    starts[27], ends[27] = 21, 49
    starts[41], ends[41] = 61, 24
    starts[57], ends[57] = -42, -27
    starts[64], ends[64] = 109, 152
    x, y = [torch.tensor(a, device="cuda", dtype=torch.int32) for a in (starts, ends)]
    expected = x.new_full((119,), -12)
    for label, (start, end) in enumerate(zip(starts, ends)):
        expected[start:end] = label
    for enabled in (True, False):
        cfg = {"nodes": {"block": {"optimizations": {
            "levels/execution/block::interval-labels": enabled
        }}}}
        out = x.new_full((119,), -12)
        I.jit(labels, backend=target, configuration=cfg)(x, y, out)
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
