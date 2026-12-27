"""Clipped member intervals must not publish another group's rows."""

import json
import math
import os
import shutil

import pytest
import intentdsl as I
from examples.attention.windowed import window_partials, windowed_gemma_decode
from test_interval_folds import profile
from test_segmented_programs import specialize


def shapes(keys=8192, batch=32, kv=8, group=4, depth=128, width=128, span=256):
    h = kv * group
    s = math.ceil(keys / span)
    return [(batch, h, 1, depth), (batch, kv, keys, depth), (batch, kv, keys, width),
            (batch, h, s), (batch, h, s, width), None, None, None]


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("sm", [90, 120])
def test_clipped_window_uses_a_runtime_range_for_every_partition(target, sm):
    cc, ir = specialize(target, window_partials, shapes())
    with cc.derive(profile(target, sm)) as c:
        stage = c.compile(ir, exit=target, through="block@segments", text=True)
        artifact = json.loads(c.compile_runtime(ir, exit=target)[0])
    assert b"block.group_rows = 4" in stage and b"block.pair_axis = 1" in stage
    assert b"block.runtime_range" in stage and b"block.complete_intervals" not in stage
    assert b"arith.maxsi" in stage and b"arith.minsi" in stage
    assert artifact["grid"] == [32 * 8 * 32, 1, 1]
    assert artifact["source"].count(".mma(" if target == "cutile" else ".dot(") >= 2
    assert ".tanh(" in artifact["source"]


@pytest.mark.parametrize("target", ["triton", "cutile", "mojo"])
@pytest.mark.parametrize("reason", ["outside", "alias", "wrong_shift", "strict"])
def test_clipped_members_require_an_exact_intersection(target, reason):
    cc, ir = specialize(target, window_partials, shapes())
    cfg = profile(target) if target != "mojo" else {"exits": {target: {"options": {}}}}
    opts = cfg["exits"][target]["options"]
    if reason in ("outside", "wrong_shift"):
        before, marker, after = ir.partition(b'"kir.region_fold"')
        operation = b'opcode = "maximum"' if reason == "outside" else b'opcode = "add"'
        changed = before.replace(operation, b'opcode = "minimum"' if reason == "outside"
                                 else b'opcode = "sub"', 1)
        assert changed != before
        ir = changed + marker + after
    elif reason == "alias":
        args = cc.configuration["exits"][target]["options"]["arguments"]
        args[3]["alias_group"] = args[2]["alias_group"]
        opts["arguments"] = args
    else:
        opts["fpmath_mode"] = "strict"
    with cc.derive(cfg) as c:
        boundary = "cpu@formed" if target == "mojo" else "block@segments"
        stage = c.compile(ir, exit=target, through=boundary, text=True)
    assert b"block.group_rows" not in stage and b"cpu.score_panel" not in stage


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_capped_scores_require_a_local_reciprocal_grant(target):
    cc, ir = specialize(target, window_partials, shapes())
    grant = b'opcode = "fdiv", fastmath = #arith.fastmath<arcp>, "denormal-fp-math" = "preserve-sign"'
    assert ir.count(grant) == 2
    # Remove just the score permission. The final mass division keeps
    # its own grant and cannot lend it to an earlier operation.
    exact = ir.replace(grant, b'opcode = "fdiv"', 1)
    with cc.derive(profile(target, 90)) as compiler:
        for src, ordinary in ((ir, False), (exact, True)):
            code = json.loads(compiler.compile(src, exit=target))["source"]
            computation = code.split(".tanh(", 1)[0]
            precise = "tl.div_rn(" if target == "triton" else "ct.truediv("
            if target == "cutile":
                scale, = [s for s in computation.splitlines() if precise in s]
                assert ("rounding_mode=ct.RoundingMode.RN" in scale) == ordinary
                assert ("rounding_mode=ct.RoundingMode.APPROX" in scale) != ordinary
            else:
                assert (precise in computation) == ordinary


@pytest.mark.parametrize("operation", [b"tanh", b"negate", b"abs"])
def test_cpu_score_transform_precedes_peak_and_is_shared_by_value_columns(operation):
    cc, ir = specialize("mojo", window_partials, shapes())
    src = ir.replace(b'opcode = "tanh"', b'opcode = "' + operation + b'"')
    formed = cc.compile(src, exit="mojo", through="cpu@formed", text=True)
    assert formed.count(b'"cpu.panel_matmul"') == 2
    assert b"cpu.score_panel = array<i64: 4, 128>" in formed
    assert b"arith.maxsi" in formed and b"arith.minsi" in formed
    assert b"f32 to bf16" in formed and b"f32 to f16" not in formed
    # Full and boundary fragments each retain the grant. Neither may
    # transfer it to the final, independently rounded mass division.
    vectorized = cc.compile(src, exit="mojo", through="cpu@vectorized", text=True)
    for stage, pattern in ((formed, b'opcode = "fdiv"'), (vectorized, b"arith.divf")):
        divisions = [op for op in stage.splitlines() if pattern in op]
        assert sum(b"fastmath<arcp>" in op and b'"denormal-fp-math" = "preserve-sign"' in op
                   for op in divisions) == 2
    assert formed.index(b'"cpu.panel_matmul"') < formed.index(b'opcode = "' + operation + b'"')
    assert formed.index(b'opcode = "' + operation + b'"') < formed.index(b"arith.maxnumf")
    assert cc.compile(formed, exit="mojo", after="cpu@formed")


@pytest.mark.parametrize("invalid", [None, "column", "overlap", "overflow", "store"])
def test_projection_requires_contiguous_features_but_not_compact_heads(invalid):
    cc, ir = specialize("mojo", window_partials, shapes(keys=1280, width=64))
    args = cc.configuration["exits"]["mojo"]["options"]["arguments"]
    # Discarding whole empty partitions changes the visible length. The
    # physical head pitches can differ for the two member views.
    for i, length, width in ((1, 8192, 128), (2, 4096, 64)):
        args[i]["strides"] = [8 * length * width, length * width, width, 1]
    if invalid == "column":
        args[2]["strides"][-2:] = [128, 2]
    elif invalid == "overlap":
        args[1]["strides"][1] = 1279 * 128
    elif invalid == "overflow":
        args[1]["strides"][0] = 1 << 61
    elif invalid == "store":
        args[4]["strides"][0] += 64
    with cc.derive({"exits": {"mojo": {"options": {"arguments": args}}}}) as c:
        stage = c.compile(ir, exit="mojo", through="cpu@formed", text=True)
    assert (b"cpu.score_panel" in stage) == (invalid is None)
    if invalid is None:
        assert stage.count(b'"cpu.panel_matmul"') == 2


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_clipped_unary_absolute_value_reaches_native_panel_arithmetic(target):
    cc, ir = specialize(target, window_partials, shapes())
    with cc.derive(profile(target, 90)) as c:
        src = ir.replace(b'opcode = "tanh"', b'opcode = "abs"')
        assert src != ir
        core = c.compile(src, exit=target, through="block@segments", text=True)
        assert b"block.runtime_range" in core
        code = json.loads(c.compile(src, exit=target))["source"]
        assert ".abs(" in code and ".tanh(" not in code


@pytest.mark.parametrize("keys,window,skip", [
    (8192, 1024, 27), (513, 0, 2), (513, 1, 1), (511, 254, 1),
    (511, 255, 0), (511, 511, 0), (511, 9000, 0),
])
def test_decode_skips_only_complete_empty_partitions(keys, window, skip):
    torch = pytest.importorskip("torch")
    sizes = shapes(keys=keys, batch=2, kv=2, group=3, depth=64, width=32)
    q, k, v = [torch.empty(s, dtype=torch.bfloat16) for s in sizes[:3]]
    steps, y = I.jit(windowed_gemma_decode, backend="mojo").bind(q, k, v, 0.125, window, 50.)
    assert len(steps) == 2
    partials, merge = [step for _, step in steps]
    for view, base in zip(partials.inputs[1:3], (k, v), strict=True):
        assert view.shape[2] == keys - skip * 256
        assert view.data_ptr() == base[:, :, skip * 256:, :].data_ptr()
        assert view.stride() == base.stride()
    assert partials.outputs[0].shape[2] == partials.outputs[1].shape[2] == sizes[3][2] - skip
    assert merge.inputs[0] is partials.outputs[1] and merge.inputs[1] is partials.outputs[0]
    assert y.shape == (2, 6, 1, 32)


@pytest.mark.parametrize("target", ["triton", "cutile", "mojo"])
@pytest.mark.parametrize("window", [0, 127, 256, 1024])
def test_grouped_windows_keep_empty_and_clipped_splits_on_device(target, window):
    torch = pytest.importorskip("torch")
    device = "cpu" if target == "mojo" else "cuda"
    if device == "cpu":
        if not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
            pytest.skip("requires Mojo")
    else:
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA")
        pytest.importorskip("cuda.tile" if target == "cutile" else "triton")
    sizes = shapes(keys=511, batch=2, kv=2, group=3, depth=64, width=32, span=128)
    gen = torch.Generator().manual_seed(173)
    q, k, v = [(torch.randint(-6, 7, size, generator=gen) / 8).to(device, torch.bfloat16)
               for size in sizes[:3]]
    if device == "cpu" and window < 510:
        # Excluded values do not participate even as zero-weight inputs.
        v[:, :, :510-window] = torch.nan
        k[:, :, :510-window] = torch.inf
    if device == "cpu" and window == 127:
        # Different leading, trailing and inter-head gaps. A flattened
        # copy would consume the poison values after the first head.
        def pitched(x, left, right):
            owner = torch.full((*x.shape[:2], left + x.shape[2] + right, x.shape[3]),
                               torch.nan, dtype=x.dtype)
            return owner[:, :, left:left + x.shape[2]].copy_(x)
        k = pitched(k, 257, 11)
        v = pitched(v, 67, 8)
    logs = torch.full(sizes[3], torch.nan, device=device)
    part = torch.full(sizes[4], torch.nan, device=device, dtype=v.dtype)
    fn = I.jit(window_partials, backend=target)
    fn.prepare(q, k, v, 0.125, window, 1.25, 128, outputs=(logs, part)).execute()
    for i, start in enumerate(range(0, 511, 128)):
        stop = min(start + 128, 511)
        start = min(stop, max(start, 510 - window))
        if start == stop:
            assert torch.isneginf(logs[:, :, i]).all()
            assert (part[:, :, i] == 0).all()
            continue
        keys = k[:, :, start:stop].double().repeat_interleave(3, 1)
        values = v[:, :, start:stop].double().repeat_interleave(3, 1)
        logits = torch.tanh((q.double() @ keys.mT) * 0.125 / 1.25) * 1.25
        peak = logits.logsumexp(-1).squeeze(-1) / math.log(2)
        expected = (logits.softmax(-1) @ values).squeeze(-2)
        torch.testing.assert_close(logs[:, :, i], peak.float(), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(part[:, :, i], expected.to(v.dtype), rtol=0.02, atol=0.005)
