"""The empty visible prefix must return every initial field unchanged."""
import json

import pytest

import intentdsl as I
from examples import attention_entropy, attention_power, attention_statistics, online_attention
from test_segmented_programs import specialize


def config(guard, host=False, *, tile="64x64", pipeline=True, bounded=True, transfer=True):
    block = "levels/execution/block::"
    return {
        "nodes": {"block": {
            "decisions": {block + "segment-partition": {"candidate": tile}},
            "optimizations": {
                block + "bound-segments": bounded,
                block + "segment-pipeline": pipeline,
                block + "segment-transfers": transfer,
            },
        }},
        "exits": {"triton": {"options": {
            "host_descriptors": host, "guard_empty_prefix": guard,
        }}},
    }


@pytest.mark.parametrize("guard,pipeline,bounded,transfer,sm,want", [
    (True, True, True, True, 90, True),
    (True, True, True, False, 90, True),
    (False, True, True, True, 90, False),
    (True, False, True, True, 90, False),
    (True, True, False, True, 90, False),
    (True, True, True, True, 120, False),
])
def test_pipeline_guard_targets_only_a_dynamic_warp_group_accumulator(
    guard, pipeline, bounded, transfer, sm, want,
):
    dims = (2, 4, 257, 64)
    cc, ir = specialize("triton", online_attention, [dims] * 4 + [None])
    cfg = config(guard, pipeline=pipeline, bounded=bounded, transfer=transfer)
    cfg["exits"]["triton"]["options"].update(sm=sm, calibration=f"sm{sm}", allow_tma=True)
    with cc.derive(cfg) as c:
        source = json.loads(c.compile_runtime(ir, exit="triton")[0])["source"]
    assert ("    if " in source) == want
    assert source.count("tl.dot(") == (4 if bounded else 2)
    if want:
        prefix, rest = source.split("    else:")
        assert "        for " in prefix and prefix.count("tl.dot(") == 2
        assert rest.count("tl.dot(") == 2


def test_pipeline_preserves_an_independent_moment_guard():
    dims = (2, 4, 257, 64)
    cc, ir = specialize("triton", attention_statistics, [dims] * 4 + [dims[:-1]] * 3 + [None])
    with cc.derive(config(True)) as c:
        source = json.loads(c.compile_runtime(ir, exit="triton")[0])["source"]
    assert "    if " not in source and source.count("tl.dot(") == 4


@pytest.mark.parametrize("program,extra", [
    (attention_entropy, 1), (attention_power, 1), (attention_statistics, 3),
])
@pytest.mark.parametrize("abi,allow,override,expected", [
    (True, True, None, True), (False, True, None, False),
    (True, False, None, False), (True, True, False, False),
])
def test_descriptor_placement_is_independent_of_the_moment_select(
    program, extra, abi, allow, override, expected,
):
    dims = (2, 4, 2048, 128)
    cc, ir = specialize("triton", program, [dims] * 4 + [dims[:-1]] * extra + [None])
    cfg = config(True, tile="128x128")
    opts = cfg["exits"]["triton"]["options"]
    opts.update(sm=90, allow_tma=allow, host_descriptor_abi=abi)
    if override is None:
        opts.pop("host_descriptors")
    else:
        opts["host_descriptors"] = override
    with cc.derive(cfg) as c:
        data = json.loads(c.compile_runtime(ir, exit="triton")[0])
    assert sorted(d["slot"] for d in data.get("host_descriptors", ())) == (
        [0, 1, 2, 3] if expected else [])
    assert data["source"].count("tl.make_tensor_descriptor(") == (4 if allow and not expected else 0)
    assert "    if " not in data["source"]
    # An empty statistical contribution can occur even in a full prefix.
    import re
    products = re.findall(r"(v\d+) = tl.dot\([^\n]*?,v\d+,input_precision", data["source"])
    assert len(products) == 2
    for product in products:
        assert re.search(rf"tl.where\(v\d+, {product}, v\d+\)", data["source"])


@pytest.mark.parametrize("abi,override,guard,want", [
    (False, None, True, False), (True, None, True, True), (True, False, True, False),
    (True, None, False, False), (True, True, False, True),
])
def test_automatic_descriptor_placement_requires_runtime_support(abi, override, guard, want):
    dims = (2, 4, 257, 64)
    cc, ir = specialize("triton", online_attention, [dims] * 4 + [None])
    cfg = config(guard)
    opts = cfg["exits"]["triton"]["options"]
    opts.update(sm=90, allow_tma=True, host_descriptor_abi=abi)
    if override is None:
        opts.pop("host_descriptors")
    else:
        opts["host_descriptors"] = override
    with cc.derive(cfg) as c:
        data = json.loads(c.compile_runtime(ir, exit="triton")[0])
    assert ("host_descriptors" in data) == want
    assert ("tl.make_tensor_descriptor(" in data["source"]) != want


@pytest.mark.parametrize("program,extra", [
    (attention_power, 1), (attention_entropy, 1), (attention_statistics, 3),
])
@pytest.mark.parametrize("sm,tile,abi,local,expect", [
    (120, "128x64", True, True, 2),
    (120, "128x64", True, False, 0),
    (120, "128x64", False, True, 0),
    (120, "64x64", True, True, 0),
    (120, "128x32", True, True, 0),
    (90, "128x64", True, True, 0),
])
def test_panel_hoisting_requires_register_pressure_and_language_support(
    program, extra, sm, tile, abi, local, expect,
):
    from compiler_profiles import profile, segment_config, specialize as bind

    shape = (2, 8, 2048, 128)
    cc, _ = bind("triton", program, [shape] * 4 + [shape[:-1]] * extra + [None])
    cfg = profile("triton", sm)
    cfg["nodes"] = segment_config("triton", tile)["nodes"]
    cfg["exits"]["triton"]["options"].update(
        range_licm_abi=abi, limit_panel_hoisting=local)
    with cc.derive(cfg) as compiler:
        ir = I.canonical_ir(program, by_members=True)
        source = json.loads(compiler.compile(ir, exit="triton"))["source"]
    assert source.count("disable_licm=True") == expect
    assert source.count("tl.dot(") == 4
    if expect:
        # One unguarded prefix, followed by the partially active diagonal.
        import re
        products = re.findall(r"(v\d+) = tl.dot\([^\n]*?,v\d+,input_precision", source)
        assert len(products) == 2
        assert re.search(rf"tl.where\(v\d+, {products[-1]}, v\d+\)", source)


@pytest.mark.parametrize("n,expected", [(256, 2), (257, 0)])
def test_panel_hoisting_keeps_empty_rows_with_nonfinite_payload_on_device(n, expected):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires SM120")
    from intentdsl.runtime.triton.binding.target import _range_licm_abi
    if not _range_licm_abi():
        pytest.skip("target range does not expose LICM")
    q = torch.zeros((1, 2, n, 128), dtype=torch.float16, device="cuda")
    k = torch.zeros_like(q)
    v = torch.ones_like(q)
    v[:, :, 64, 0] = torch.nan
    kernel = I.jit(attention_power, backend="triton", tuning="launch",
                   configuration=config(False, tile="128x64"))
    p = kernel.prepare(q, k, v, 128**-.5, True)
    assert p.artifact.data["source"].count("disable_licm=True") == expected
    p.execute()
    out, power = p.result()
    assert (out[..., :64, :] == 1).all()
    assert out[..., 64:, 0].isnan().all()
    assert (out[..., 1:] == 1).all()
    count = torch.arange(1, n + 1, dtype=torch.float32, device=q.device)
    torch.testing.assert_close(power, (1 / count).expand_as(power), atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("n,keys,host,transfer", [
    (257, 257, False, True), (257, 193, True, True), (257, 385, False, False),
])
def test_pipeline_guard_on_device(n, keys, host, transfer):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("requires Hopper")
    generator = torch.Generator().manual_seed(782)
    q, k, v = [torch.randn((1, 2, length, 128), dtype=torch.float16, generator=generator).cuda()
               for length in (n, keys, keys)]
    cfg = config(True, host=host, tile="128x128", transfer=transfer)
    kernel = I.jit(online_attention, backend="triton", configuration=cfg)
    scale = 128**-.5
    actual = kernel(q, k, v, scale).clone()
    scores = (q.double() @ k.double().mT) * scale
    mask = torch.ones(n, keys, dtype=torch.bool, device=q.device).tril()
    expected = scores.masked_fill(~mask, -torch.inf).softmax(-1) @ v.double()
    torch.testing.assert_close(actual, expected.half(), atol=.002, rtol=.002)
    v[..., 128:, 0] = torch.nan
    again = kernel(q, k, v, scale)
    torch.testing.assert_close(again[..., :128, :], actual[..., :128, :], atol=0, rtol=0)
    assert again[..., 128:, 0].isnan().all()
