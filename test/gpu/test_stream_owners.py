"""Independent recurrences can share input issues without sharing state."""
import json

import pytest
import intentdsl as I
from compiler_profiles import profile, specialize
from examples import state_passing


@I.kernel
def ordered_difference(x: I.In[I.f32, ("B", "T", "D")],
                       seed: I.In[I.f32, ("B", "D")],
                       prefix: I.Out[I.f32, ("B", "T", "D")],
                       result: I.Out[I.f32, ("B", "D")]):
    for b in I.parallel(x.dim(0)):
        for d in I.parallel(x.dim(2)):
            carry = seed[b, d]
            for t in I.ordered(x.dim(1)):
                prefix[b, t, d] = carry
                carry = x[b, t, d] - carry
            result[b, d] = carry


FAMILY = "levels/execution/block::"


def lower(target, sm=90, *, control=False, width=8192, steps=8, stride=1,
          registers=65536, time_first=False, candidate=None, batches=32):
    if time_first:
        shapes = [(1, steps, batches, width), (1, batches, steps),
                  (1, batches, width), (1, steps, batches, width), (1, batches, width)]
        cc, _ = specialize(target, state_passing, shapes)
        ir = I.canonical_ir(state_passing, dimensions={"Element": "f32"})
    else:
        x, y = (batches, steps, width), (batches, width)
        cc, ir = specialize(target, ordered_difference, [x, y, x, y])
    cfg = profile(target, sm)
    opts = cfg["exits"][target]["options"]
    opts["registers"] = registers
    if stride != 1:
        opts["arguments"] = [
            dict(shape=list(x), strides=[steps * width * stride, width * stride, stride], alias_group=0),
            dict(shape=list(y), strides=[width, 1], alias_group=1),
            dict(shape=list(x), strides=[steps * width, width, 1], alias_group=2),
            dict(shape=list(y), strides=[width, 1], alias_group=3),
        ]
    if control:
        cfg["nodes"] = {"block": {"optimizations": {FAMILY + "group-reads": False}}}
    if candidate:
        cfg["nodes"] = {"block": {"decisions": {FAMILY + "ordered-owners": {"candidate": candidate}}}}
    with cc.derive(cfg) as c:
        artifact, report = c.compile(ir, exit=target, explain=True)
    plans = {d["candidate"]: d for e in report["events"] if e["action"] == "candidate"
             for d in (e["details"],)}
    return json.loads(artifact), plans


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("sm", [90, 120])
@pytest.mark.parametrize("time_first", [False, True])
def test_ordered_stream_charges_actual_transfers(target, sm, time_first):
    artifact, plans = lower(target, sm, time_first=time_first)
    selected, = [d for d in plans.values() if d["selected"]]
    assert selected["candidate"] == "prefetch8-512"
    terms = selected["terms"]
    assert terms["stream_read_groups"]["value"] == 1
    assert plans["prefetch4-512"]["terms"]["stream_read_groups"]["value"] == 2
    assert terms["stream_input_bytes"]["value"] == 9 * 32 * 8192 * 4
    assert terms["stream_output_bytes"]["value"] == 9 * 32 * 8192 * 4
    assert terms["stream_uniform_bytes"]["value"] == (8 * 512 * 4 if time_first else 0)
    assert terms["stream_live_words"]["value"] == 512 * 10 + (8 if time_first else 0)
    assert "sync" not in selected["machine_versions"]
    assert "prefetch4-1024" not in plans
    assert artifact["grid"][0] == 512
    if target == "cutile":
        assert "ct.gather" not in artifact["source"] and "ct.scatter" not in artifact["source"]
        assert artifact["source"].count("ct.load(") == (3 if time_first else 2)
        assert artifact["source"].count("ct.store(") == 9
        assert "ct.where(" not in artifact["source"]
        assert {r["native"]["occupancy"] for r in artifact["rows"]} == {1, 2, 4}
    else:
        assert [r["native"]["num_warps"] for r in artifact["rows"]] == [1, 2, 4, 8]
    _, direct = lower(target, sm, time_first=time_first, control=True)
    assert "owners-1024" in direct and not any(p.startswith("prefetch") for p in direct)


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("limit", [dict(width=8256), dict(steps=7), dict(stride=2),
                                   dict(registers=8192), dict(batches=1)])
def test_prefetch_requires_whole_rows_legal_groups_and_storage(target, limit):
    _, plans = lower(target, **limit)
    assert "prefetch4-512" not in plans
    with pytest.raises(I.CompilationError):
        lower(target, candidate="prefetch4-512", **limit)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_complete_prefetch_needs_a_matching_interval_and_register_budget(target):
    for opts in (dict(steps=16), dict(steps=9), dict(registers=16384)):
        _, plans = lower(target, time_first=True, **opts)
        assert "prefetch8-512" not in plans
        with pytest.raises(I.CompilationError):
            lower(target, time_first=True, candidate="prefetch8-512", **opts)
    p, _ = lower(target, time_first=True, candidate="prefetch4-512")
    assert p["grid"] == [512, 1, 1]


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("steps,width", [(8, 8192), (7, 137), (4, 512)])
def test_publication_order_and_noncommuting_state(target, steps, width):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    g = torch.Generator().manual_seed(371)
    x = torch.randn((32, steps, width), generator=g)
    seed = torch.randn((32, width), generator=g)
    x[0, 0, :5] = torch.tensor([torch.inf, -torch.inf, torch.nan, 0., -0.])
    seed[0, 3:5] = torch.tensor([-0., 0.])
    history, state = [], seed
    for t in range(steps):
        history.append(state)
        state = x[:, t] - state
    history = torch.stack(history, dim=1)
    prefix = torch.empty_like(x, device="cuda")
    result = torch.empty_like(seed, device="cuda")
    I.jit(ordered_difference, backend=target)(x.cuda(), seed.cuda(), prefix, result)
    for output, ref in ((prefix.cpu(), history), (result.cpu(), state)):
        torch.testing.assert_close(output, ref, rtol=0, atol=0, equal_nan=True)
        valid = ~ref.isnan()
        assert torch.equal(output.view(torch.int32)[valid], ref.view(torch.int32)[valid])


@I.kernel
def region_changes(
    x: I.In[I.f32, ("B", "T", "D")],
    labels: I.In[I.i32, ("B", "L")],
    seed: I.In[I.f32, ("B", "D")],
    result: I.Out[I.f32, ("B", "D")],
):
    for batch in I.parallel(x.dim(0)):
        for lane in I.parallel(x.dim(2)):
            y = seed[batch, lane]
            last = I.i32(-1)
            for t in I.ordered(x.dim(1)):
                j = I.minimum(t * 3 + 1, labels.dim(1) - 1)
                tag = labels[batch, j]
                y = x[batch, t, lane] - I.select(tag == last, y, 0.0)
                last = tag
            result[batch, lane] = y


@I.kernel
def varying_gain(x: I.In[I.f32, ("B", "T", "D")],
                 gain: I.In[I.f32, ("B", "L")],
                 seed: I.In[I.f32, ("B", "D")],
                 result: I.Out[I.f32, ("B", "D")]):
    for b in I.parallel(x.dim(0)):
        for d in I.parallel(x.dim(2)):
            y = seed[b, d]
            for t in I.ordered(x.dim(1)):
                index = I.select(y < 0.0, I.index(0), I.index(1))
                y = x[b, t, d] + y * gain[b, index]
            result[b, d] = y


def projected_plans(target, kernel, steps, width=4096):
    shape = (32, steps, width)
    state = (32, width)
    cc, ir = specialize(target, kernel, [shape, (32, 2 * steps), state, state])
    with cc.derive(profile(target)) as compiler:
        _, report = compiler.compile(ir, exit=target, explain=True)
    return {e["details"]["candidate"]: e["details"] for e in report["events"]
            if e["action"] == "candidate"}


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_wide_streams_check_uniform_indices_and_residual_trips(target):
    plans = projected_plans(target, region_changes, 32)
    terms = plans["prefetch4-512"]["terms"]
    assert terms["stream_read_groups"]["value"] == 8
    assert terms["stream_uniform_bytes"]["value"] == 32 * 4 * 256
    assert plans["prefetch16-512"]["terms"]["stream_read_groups"]["value"] == 2
    assert "prefetch32-512" not in plans
    assert "prefetch4-512" not in projected_plans(target, region_changes, 68)
    assert "prefetch4-512" not in projected_plans(target, region_changes, 32, 4097)
    dynamic = projected_plans(target, varying_gain, 32)
    assert "prefetch4-512" not in dynamic
    assert all("stream_uniform_bytes" not in row["terms"] for row in dynamic.values())


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("steps", [17, 32])
def test_projected_uniform_reads_do_not_interchange_ordered_steps(target, steps):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    gen = torch.Generator().manual_seed(792)
    x = torch.randn((32, steps, 4096), generator=gen)
    seed = torch.randn((32, 4096), generator=gen)
    labels = torch.randint(-1, 3, (32, 2 * steps), dtype=torch.int32, generator=gen)
    last = torch.full((32,), -1, dtype=torch.int32)
    expected = seed
    for t in range(steps):
        tag = labels[:, min(t * 3 + 1, 2 * steps - 1)]
        expected = x[:, t, :] - torch.where((tag == last)[:, None], expected, 0.)
        last = tag
    value = I.jit(region_changes, backend=target)(x.cuda(), labels.cuda(), seed.cuda())
    torch.testing.assert_close(value.cpu(), expected, atol=0, rtol=0)
