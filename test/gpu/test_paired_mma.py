"""One outstanding contraction, complete descriptors and guarded carry use."""

import json

import intentdsl as I
import pytest

from examples import online_attention, online_grouped_causal
from compiler_profiles import profile, segment_config, specialize


def paired(size, enabled=True):
    cfg = segment_config("triton", f"{size}x{size}", **{"segment-score-lookahead": True})
    cfg["exits"]["triton"]["options"].update(host_descriptors=True, paired_warpgroup=enabled)
    return cfg


def context(size=128, dtype="f16", *, grouped=True, rows=4096):
    q = (2, 32, rows, size)
    kv = (2, 8 if grouped else 32, 4096, size)
    kernel = online_grouped_causal if grouped else online_attention
    cc, ir = specialize("triton", kernel, [q, kv, kv, q, None])
    if grouped:
        ir = I.canonical_ir(kernel, dimensions={"Element": dtype})
    config = paired(size)
    config["exits"]["triton"]["options"].update(profile("triton")["exits"]["triton"]["options"])
    return cc, ir, config


@pytest.mark.parametrize("size", [64, 128])
@pytest.mark.parametrize("grouped,dtype", [(True, "bf16"), (False, "f16")])
def test_paired_issue_changes_only_the_local_contract(size, grouped, dtype):
    cc, ir, cfg = context(size, dtype, grouped=grouped)
    with cc.derive(cfg) as c, cc.derive(paired(size, False)) as plain:
        block = c.compile(ir, exit="triton", through="block@segments", text=True)
        assert b"block.segment_score_lookahead" in block
        stage = c.compile(ir, exit="triton", through="triton@callable", text=True)
        assert stage.count(b'"triton_src.paired_mma"') == 1
        assert b'intent.implementation = "exits/triton::paired-mma"' in stage
        assert b"triton_src.pending_result" in stage
        rendered = json.loads(c.compile_runtime(ir, exit="triton")[0])
        control = json.loads(plain.compile_runtime(ir, exit="triton")[0])
    assert rendered["paired_warpgroup"]
    assert "paired_warpgroup" not in control
    assert rendered["grid"] == control["grid"] and rendered["abi"] == control["abi"]
    assert rendered["host_descriptors"] == control["host_descriptors"]
    assert rendered["rows"][0]["native"] == {"num_warps": size // 16, "num_stages": 2}
    assert any(row["native"] == rendered["rows"][0]["native"] for row in control["rows"])
    source = rendered["source"].split("def kernel(")[-1]
    assert source.count("hg_initial(") == source.count("hg_pair(") == source.count("hg_finish(") == 1
    assert source.count("hg_alternate(") == 2
    assert source.index("hg_pair(") < source.index("hg_finish(") < source.index("hg_store(")
    assert "hg_pair(" not in control["source"]


@pytest.mark.parametrize("reason", ["chip", "storage", "transfer", "guard", "alignment", "strict", "no_pair"])
def test_unsupported_paired_issues_are_rejected(reason):
    cc, ir, cfg = context(rows=4095 if reason == "alignment" else 4096)
    options = cfg["exits"]["triton"]["options"]
    if reason == "chip":
        options.update(sm=120, calibration="sm120")
    if reason == "storage":
        options["dynamic_shared_per_block"] = 100000
    if reason == "transfer":
        options["host_descriptors"] = False
    if reason == "guard":
        options["guard_empty_prefix"] = False
    if reason == "strict":
        options["fpmath_mode"] = "strict"
    if reason == "no_pair":
        cfg["nodes"]["block"]["optimizations"]["levels/execution/block::segment-score-lookahead"] = False
    with pytest.raises((RuntimeError, ValueError), match=r"paired|unavailable|segment-partition"):
        with cc.derive(cfg) as c:
            c.compile_runtime(ir, exit="triton")


@pytest.mark.parametrize("reason", ["drain", "buffer", "implementation", "storage",
                                    "guard", "pitch", "transpose", "hold"])
def test_paired_dependency_is_verified_at_replay(reason):
    cc, ir, cfg = context()
    with cc.derive(cfg) as c:
        stage = c.compile(ir, exit="triton", through="triton@callable", text=True)
        old, new = {
            "drain": (b"triton_src.pending_result = 3", b"triton_src.pending_result = 2"),
            "buffer": (b"triton_src.alternating_panel", b"triton_src.not_alternating"),
            "implementation": (b"exits/triton::paired-mma", b"exits/triton::native-dot"),
            "storage": (b"triton_src.pending_type = f16", b"triton_src.pending_type = bf16"),
            "guard": (b"arith.cmpi slt", b"arith.cmpi sgt"),
            "pitch": (b"524288, 128, 1>", b"524288, 127, 1>"),
            "transpose": (b"transpose_rhs = false", b"transpose_rhs = true"),
            "hold": (b"triton_src.held_panel", b"triton_src.not_held"),
        }[reason]
        edited = stage.replace(old, new)
        assert edited != stage
        with pytest.raises((RuntimeError, ValueError)):
            c.compile(edited, exit="triton", after="triton@callable")


@pytest.mark.parametrize("size", [64, 128])
@pytest.mark.parametrize("grouped", [False, True])
def test_empty_prefix_first_tile_final_drain_and_alternating_banks(size, grouped):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires Hopper")
    pytest.importorskip("triton.experimental.gluon")
    kernel = online_grouped_causal if grouped else online_attention
    dtype = torch.bfloat16 if grouped else torch.float16
    rng = torch.Generator().manual_seed(341)

    def panel(heads):
        return (torch.randn(2, heads, size * 5, size, generator=rng) * .25).to("cuda", dtype)

    q, k, v = panel(8), panel(2 if grouped else 8), panel(2 if grouped else 8)
    scale = size ** -.5
    keys, values = (x.double().repeat_interleave(4 if grouped else 1, 1) for x in (k, v))
    scores = q.double() @ keys.mT * scale
    scores.masked_fill_(torch.ones_like(scores, dtype=torch.bool).triu(1), -torch.inf)
    expected = scores.softmax(-1) @ values
    actual = I.jit(kernel, backend="triton", configuration=paired(size))(q, k, v, scale)
    torch.testing.assert_close(actual, expected.to(dtype), rtol=.02, atol=.003)
    # Summing powers of two deliberately makes each previous value panel
    # distinguishable. An early register use or wrong bank corrupts a prefix.
    q.zero_()
    for tile in range(5):
        v[:, :, tile * size:(tile + 1) * size].fill_(2. ** tile)
    output = I.jit(kernel, backend="triton", configuration=paired(size))(q, k, v, scale)
    ends = output[:, :, size - 1::size, :]
    ref = torch.tensor([(2. ** n - 1) / n for n in range(1, 6)], device=q.device, dtype=dtype)
    torch.testing.assert_close(ends, ref[None, None, :, None].expand_as(ends), rtol=0, atol=0)
