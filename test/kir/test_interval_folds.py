"""Contiguous split ownership and row-to-interval access proofs."""

import json
import math

import pytest
from compiler_profiles import profile
import intentdsl as I
from examples.attention.context import online_context_partials
from test_interval_products import inputs
from test_segmented_programs import specialize


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("sm", [90, 120])
@pytest.mark.parametrize("length", [8192, 955])
def test_contiguous_partition_uses_the_existing_segment_owner(target, sm, length):
    cc, ir = specialize(target, online_context_partials, inputs(length))
    with cc.derive(profile(target, sm)) as c:
        stage = c.compile(ir, exit=target, through="block@segments", text=True)
        artifact = json.loads(c.compile_runtime(ir, exit=target)[0])
    assert b"block.joint_moment" in stage
    assert b"block.group_rows = 64" in stage and b"block.pair_axis = 1" in stage
    assert b"axes = array<i64: 0, 1, 2>" in stage
    assert b"block.runtime_range" in stage
    assert (b"block.complete_intervals" in stage) == (length % 512 == 0)
    source = artifact["source"]
    assert "tl.static_range(" not in source
    assert source.count(".dot(" if target == "triton" else ".mma(") >= 3
    if target == "cutile":
        assert "ct.gather(" not in source and "ct.scatter(" not in source
        assert source.count("ct.store(") == 2
        assert source.count("ct.load(") >= 4
        if length % 512 == 0:
            assert artifact["grid"] == [8 * 16 * 4, 1, 1]
            assert "shape=(1,64,512)" in source
            assert "while " not in source and source.count("ct.mma(") == 3


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("reason", ["alias", "row_alias", "strict", "wrong_step", "wrong_member_origin"])
def test_partition_proof_cannot_be_inferred_from_shapes_alone(target, reason):
    cc, ir = specialize(target, online_context_partials, inputs(955))
    cfg = profile(target)
    options = cfg["exits"][target]["options"]
    if reason in ("alias", "row_alias"):
        args = cc.configuration["exits"][target]["options"]["arguments"]
        if reason == "alias":
            args[5]["alias_group"] = args[2]["alias_group"]
        else:
            args[5]["strides"][1] = 0
        options["arguments"] = args
    if reason == "strict":
        options["fpmath_mode"] = "strict"
    if reason in ("wrong_step", "wrong_member_origin"):
        before, marker, suffix = ir.partition(b'"kir.region_fold"')
        original = b'opcode = "mul"' if reason == "wrong_step" else b'opcode = "add"'
        changed = before.replace(original, b'opcode = "sub"', 1)
        assert changed != before
        ir = changed + marker + suffix
    with cc.derive(cfg) as c:
        stage = c.compile(ir, exit=target, through="block@segments", text=True)
    assert b"block.group_rows" not in stage


@pytest.mark.parametrize("available,expected", [(101376, "32x16"), (102400, "32x32")])
def test_reused_operand_staging_includes_the_transposed_layout(available, expected):
    cc, ir = specialize("triton", online_context_partials, inputs(8192))
    cfg = profile("triton", 120)
    cfg["exits"]["triton"]["options"]["dynamic_shared_per_block"] = available
    with cc.derive(cfg) as c:
        _, why = c.compile(ir, exit="triton", explain=True)
    chosen, = [e["details"] for e in why["events"] if e["action"] == "candidate"
               and e["details"]["selected"] and "peak_staging" in e["details"]["terms"]]
    assert chosen["candidate"] == expected
    terms = chosen["terms"]
    m, k = map(int, expected.split("x"))
    assert terms["operand_panels"]["value"] == 2 * (m + k) * (512 + 64)
    assert terms["layout_conversion"]["value"] == 2 * (m * (512 + 64) + 2 * k * 512)
    assert terms["peak_staging"]["value"] <= available


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("length", [512, 955, 1024, 1025])
@pytest.mark.parametrize("span", [127, 512])
def test_online_contiguous_partition_on_device(target, length, span):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile" if target == "cutile" else "triton")
    shapes = inputs(length, rows=17, payload=64, side=16, batch=2, span=span)
    rng = torch.Generator().manual_seed(length)
    q, qr, k, kr = [(torch.randint(-5, 6, size, generator=rng) / 8).to("cuda", torch.float16)
                    for size in shapes[:4]]
    logs = torch.full(shapes[4], torch.nan, device="cuda")
    y = torch.full(shapes[5], torch.nan, dtype=k.dtype, device="cuda")
    scale = 0.125
    kernel = I.jit(online_context_partials, backend=target)
    kernel.prepare(q, qr, k, kr, scale, span, outputs=(logs, y)).execute()
    for i, start in enumerate(range(0, length, span)):
        keys, rotary = k[:, start:start+span].double(), kr[:, start:start+span].double()
        scores = (q.double() @ keys.mT + qr.double() @ rotary.mT) * scale
        torch.testing.assert_close(logs[:, :, i], (scores.logsumexp(-1) / math.log(2)).float(),
                                   rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(y[:, :, i], (scores.softmax(-1) @ keys).half(),
                                   rtol=0.005, atol=0.00025)
