"""Dispatch the same FP32 carry along consecutive warp-level K panels."""

import json
import re

import intentdsl as I
import pytest

from compiler_profiles import profile, segment_config, specialize
from examples import online_attention, online_grouped_causal


def configuration(split=True, host=None, span=64):
    cfg = segment_config("triton", f"128x{span}", **{"joint-moment": True})
    options = cfg["exits"]["triton"]["options"]
    if split is not None:
        options["split_warp_products"] = split
    if host is not None:
        options["host_descriptors"] = host
    return cfg


def render(grouped, *, sm=120, width=128, split=None, host=None, span=64, strict=False):
    fn = online_grouped_causal if grouped else online_attention
    q = (2, 32, 4096, width)
    kv = (2, 8, 4096, width) if grouped else q
    cc, ir = specialize("triton", fn, [q, kv, kv, q, None])
    if grouped:
        ir = I.canonical_ir(fn, dimensions={"Element": "bf16"})
    cfg = configuration(split, host, span)
    opts = cfg["exits"]["triton"]["options"]
    machine = profile("triton", sm)["exits"]["triton"]["options"]
    machine.pop("host_descriptors")
    opts.update(machine, host_descriptor_abi=True)
    if strict:
        opts["fpmath_mode"] = "strict"
    with cc.derive(cfg) as c:
        stage = c.compile(ir, exit="triton", through="triton@callable", text=True)
        return stage, json.loads(c.compile_runtime(ir, exit="triton")[0])


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("host", [False, True])
def test_native_warp_product_halves_share_the_carry(grouped, host):
    stage, package = render(grouped, split=True, host=host)
    plain, control = render(grouped, split=False, host=host)
    assert package["grid"] == control["grid"]
    assert package["rows"] == control["rows"]
    assert package.get("host_descriptors") == control.get("host_descriptors")
    assert b"triton_src.warp_panels" in stage and b"triton_src.warp_panels" not in plain
    assert stage.count(b'"triton_src.tile_half"') == 8
    dots = [line for line in stage.splitlines() if b'"triton_src.tile_dot"' in line]
    assert len(dots) == 6
    for query, lower, upper in (dots[:3], dots[3:]):
        assert b"transpose_rhs = true" in query
        assert b"tensor<128x32x" in lower and b"tensor<32x128x" in upper
        assert b"tensor<128x128xf32>" in lower and b"tensor<128x128xf32>" in upper
        result = re.match(rb"\s*(%\w+) =", lower).group(1)
        assert b", " + result + b")" in upper
    assert package["source"].count("tl.dot(") == 6
    assert control["source"].count("tl.dot(") == 4


def test_host_descriptor_abi_is_used_only_for_the_eligible_plan():
    _, chosen = render(True)
    assert len(chosen["host_descriptors"]) == 4
    _, disabled = render(True, host=False)
    assert "host_descriptors" not in disabled


@pytest.mark.parametrize("settings", [{"sm": 90}, {"span": 32}, {"width": 64}])
def test_small_live_sets_and_warp_groups_keep_full_depth(settings):
    stage, _ = render(False, split=None if settings.get("sm") == 90 else True, **settings)
    assert b"triton_src.warp_panels" not in stage


def test_invalid_resource_policy_is_rejected():
    with pytest.raises((RuntimeError, ValueError), match="split_warp_products"):
        render(False, split="on")
    with pytest.raises((RuntimeError, ValueError), match="SM120"):
        render(False, sm=90, split=True)


@pytest.mark.parametrize("marker,replacement", [
    (b"side = 1 : i64", b"side = 0 : i64"),
    (b"side = 1 : i64, ", b""),
    (b"triton_src.warp_half = 1 : i64", b"triton_src.warp_half = 0 : i64"),
])
def test_replay_rejects_malformed_halves(marker, replacement):
    x = (4, 32, 4096, 128)
    cc, ir = specialize("triton", online_attention, [x, x, x, x, None])
    cfg = configuration()
    cfg["exits"]["triton"]["options"].update(profile("triton", 120)["exits"]["triton"]["options"])
    with cc.derive(cfg) as c:
        stage = c.compile(ir, exit="triton", through="triton@callable", text=True)
        edited = stage.replace(marker, replacement, 1)
        assert stage != edited
        with pytest.raises((ValueError, RuntimeError)):
            c.compile(edited, exit="triton", after="triton@callable")


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("length", [256, 513])
def test_warp_products_preserve_the_native_sequence(grouped, length):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires SM120")
    fn = online_grouped_causal if grouped else online_attention
    dtype = torch.bfloat16 if grouped else torch.float16
    rng = torch.Generator().manual_seed(901)

    def tensor(heads):
        return (torch.randn(2, heads, length, 128, generator=rng) * .125).to("cuda", dtype)

    q = tensor(8)
    k, v = (tensor(2 if grouped else 8) for _ in range(2))
    args = q, k, v, 128 ** -.5
    control = I.jit(fn, backend="triton", configuration=configuration(False, False))(*args)
    for host in (False, True):
        computed = I.jit(fn, backend="triton", configuration=configuration(True, host))(*args)
        torch.testing.assert_close(computed, control, rtol=0, atol=0)
