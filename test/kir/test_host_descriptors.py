"""Segment TMA descriptors may move to the launch boundary per view."""
import json

import pytest

import intentdsl as I
from examples import attention_statistics, grouped_attention, online_attention
from test_segmented_programs import specialize


def config(host=True):
    return {
        "nodes": {"block": {"decisions": {
            "levels/execution/block::segment-partition": {"candidate": "64x64"},
        }}},
        "exits": {"triton": {"options": {"host_descriptors": host}}},
    }


def lower(kernel, shapes, *, host=True, tma=True, pitch=None, strict=False):
    cc, ir = specialize("triton", kernel, shapes)
    cfg = config(host)
    options = cfg["exits"]["triton"]["options"]
    options["allow_tma"] = tma
    if pitch is not None:
        args = cc.configuration["exits"]["triton"]["options"]["arguments"]
        args[1]["strides"][-2] = pitch
        options["arguments"] = args
    if strict:
        ir = ir.replace(b"kir.structured,", b"kir.structured, kir.strict_numerics,")
    with cc.derive(cfg) as selected:
        return json.loads(selected.compile_runtime(ir, exit="triton")[0])


@pytest.mark.parametrize("length", [256, 257])
def test_host_binding_keeps_scalar_and_statistic_outputs(length):
    dims = (1, 4, length, 64)
    shapes = [dims] * 4 + [dims[:-1]] * 3 + [None]
    host = lower(attention_statistics, shapes)
    device = lower(attention_statistics, shapes, host=False)
    assert host["abi"] == device["abi"] and host["rows"] == device["rows"]
    assert "host_descriptors" not in device and device["source"].count("tl.make_tensor_descriptor(") == 4
    assert "tl.make_tensor_descriptor(" not in host["source"]
    assert host["source"].count("tl.store(") == 3
    bindings = host["host_descriptors"]
    assert sorted(b["slot"] for b in bindings) == list(range(4))
    for b in bindings:
        assert b["shape"] == list(dims)
        assert b["strides"] == [4 * length * 64, length * 64, 64, 1]
        assert b["block_shape"] == [1, 1, 64, 64]


@pytest.mark.parametrize("sm,tile,stages", [
    (90, "64x128", {1, 2, 3}),
    (120, "64x128", {1, 2}),
    (120, "128x64", {2, 3}),
    (120, "64x64", {1, 2, 3}),
])
def test_member_pipeline_fits_the_descriptor_staging_budget(sm, tile, stages):
    from compiler_profiles import profile, segment_config, specialize as specialize_target

    dims = (2, 8, 2048, 128)
    shapes = [dims] * 4 + [dims[:-1]] * 3 + [None]
    cc, _ = specialize_target("triton", attention_statistics, shapes)
    cfg = profile("triton", sm)
    cfg["nodes"] = segment_config("triton", tile)["nodes"]
    with cc.derive(cfg) as selected:
        ir = I.canonical_ir(attention_statistics, by_members=True)
        data = json.loads(selected.compile(ir, exit="triton"))
    assert len(data["host_descriptors"]) == 4
    assert {r["native"]["num_stages"] for r in data["rows"]} == stages


@pytest.mark.parametrize("sm,expected", [(90, {1, 2, 3}), (120, {1, 2})])
def test_masked_grouped_rhs_reads_also_need_staging(sm, expected):
    from compiler_profiles import profile, segment_config, specialize as bind
    from examples.attention.windowed import window_partials

    kv = (32, 8, 1280, 128)
    cc, ir = bind("triton", window_partials, [
        (32, 32, 1, 128), kv, kv, (32, 32, 5), (32, 32, 5, 128), None, None, None])
    cfg = profile("triton", sm)
    cfg["nodes"] = segment_config("triton", "16x128")["nodes"]
    with cc.derive(cfg) as selected:
        data = json.loads(selected.compile(ir, exit="triton"))
    assert not data.get("host_descriptors")
    assert {r["native"]["num_stages"] for r in data["rows"]} == expected


@pytest.mark.parametrize("task", ["ordinary", "grouped", "statistics"])
@pytest.mark.parametrize("tile", [64, 128])
def test_pair_independent_prefix_transfers_before_first_mma(task, tile):
    from compiler_profiles import profile, segment_config, specialize as bound
    from examples import online_grouped_causal

    dims = (2, 8, 4096, 128)
    kv = (2, 2, 4096, 128) if task == "grouped" else dims
    extra = [dims[:-1]] * 3 if task == "statistics" else []
    kernel = dict(ordinary=online_attention, grouped=online_grouped_causal,
                  statistics=attention_statistics)[task]
    cc, ir = bound("triton", kernel, [dims, kv, kv, dims, *extra, None])
    if task == "statistics":
        ir = I.canonical_ir(kernel, by_members=True)
    if task == "grouped":
        ir = I.canonical_ir(kernel, dimensions={"Element": "bf16"})

    def lower(enabled):
        cfg = profile("triton", 90)
        cfg["nodes"] = segment_config("triton", f"{tile}x{tile}")["nodes"]
        cfg["exits"]["triton"]["options"]["parallel_panel_reads"] = enabled
        with cc.derive(cfg) as c:
            code = json.loads(c.compile(ir, exit="triton"))
            stage = c.compile(ir, exit="triton", through="triton@callable", text=True)
        assert (b"triton_src.parallel_panel_reads" in stage) == enabled
        prefix = code["source"].split("for ", 1)[1].split("tl.dot(", 1)[0]
        assert prefix.count(".load(") == (2 if enabled else 1)
        return code

    original, scheduled = lower(False), lower(True)
    for field in ("grid", "rows", "host_descriptors", "abi"):
        assert scheduled[field] == original[field]
    for token in (".load(", ".store(", "tl.dot(", "tl.sum(", "tl.where("):
        assert original["source"].count(token) == scheduled["source"].count(token)


@pytest.mark.parametrize("case", ["no_tma", "device_descriptor", "inactive", "other_arch", "rectangular"])
def test_read_pair_requires_independent_host_transfers_in_an_active_prefix(case):
    from compiler_profiles import profile, segment_config, specialize as bound

    dims = (4, 32, 4096, 128)
    cc, ir = bound("triton", online_attention, [dims] * 4 + [None])
    cfg = profile("triton", 120 if case == "other_arch" else 90)
    cfg["nodes"] = segment_config("triton", "64x128" if case == "rectangular" else "64x64")["nodes"]
    opts = cfg["exits"]["triton"]["options"]
    if case == "no_tma":
        opts["allow_tma"] = False
    elif case == "device_descriptor":
        opts["host_descriptors"] = False
    elif case == "inactive":
        opts["guard_empty_prefix"] = False
    with cc.derive(cfg) as c:
        stage = c.compile(ir, exit="triton", through="triton@callable", text=True)
    assert b"triton_src.parallel_panel_reads" not in stage


def test_host_binding_is_per_view_and_needs_a_legal_transfer():
    q, kv = (2, 8, 257, 64), (2, 2, 513, 64)
    shapes = [q, kv, kv, q, None]
    mixed = lower(grouped_attention, shapes, pitch=65)
    assert sorted(d["slot"] for d in mixed["host_descriptors"]) == [0, 2, 3]
    assert "tl.load(v1+" in mixed["source"]
    assert "host_descriptors" not in lower(grouped_attention, shapes, tma=False)
    assert "host_descriptors" not in lower(online_attention, [q] * 4 + [None], strict=True)


def test_companion_stage_keeps_original_pointer_slots():
    from examples import attention

    q, kv = (2, 8, 2048, 64), (2, 2, 2048, 64)
    cc, _ = specialize("triton", attention, [q, kv, kv, q, None])
    ir = I.canonical_ir(attention, dimensions={
        "*B": (2,), "HQ": 8, "HK": 2, "Q": 2048, "K": 2048,
        "D": 64, "DV": 64, "Element": "bf16"})
    cfg = {"exits": {"triton": {"options": {"allow_tma": True, "host_descriptors": True}}}}
    with cc.derive(cfg) as selected:
        data = json.loads(selected.compile_runtime(ir, exit="triton")[0])
    assert data["pre_stage"]["entry"] == "value_bounds"
    assert "host_descriptors" not in data


def test_host_binding_checks_the_actual_view_and_uses_each_trial_output():
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton.tools.tensor_descriptor")
    from intentdsl.runtime.triton.launch.call import Artifact

    dims = (1, 2, 129, 64)
    data = lower(online_attention, [dims] * 4 + [None])
    views = [torch.empty(dims, dtype=torch.float16) for _ in range(4)]
    call = Artifact(data).bind((*views, .125), (views[3],), torch.device("cpu"), (258, 64), None)
    assert all(d.base is t for d, t in zip(call.flat[:4], views, strict=True))
    view = torch.empty(8 + views[3].numel(), dtype=views[3].dtype)[8:].view(dims)
    rebind = call.flatten((*views[:3], view, .25))
    assert rebind[3].base is view and rebind[4] == .25 and call.flat[3].base is views[3]
    for invalid in (view.float(), view[..., :-1], torch.empty((*dims[:-1], 65), dtype=view.dtype)[..., :64],
                    torch.empty(view.numel() + 1, dtype=view.dtype)[1:].view(dims)):
        with pytest.raises(ValueError, match="slot 3"):
            call.flatten((*views[:3], invalid, .125))


@pytest.mark.parametrize("kernel", [online_attention, grouped_attention, attention_statistics])
def test_segment_descriptor_on_device(kernel):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("requires CUDA with TMA")
    pytest.importorskip("triton.tools.tensor_descriptor")
    generator = torch.Generator().manual_seed(781)
    qs = (1, 4, 257, 64)
    kv = (1, 2, 193, 64) if kernel is grouped_attention else qs
    q, k, v = [torch.randn(dims, dtype=torch.float16, generator=generator).cuda() for dims in (qs, kv, kv)]
    host = I.jit(kernel, backend="triton", configuration=config())
    device = I.jit(kernel, backend="triton", configuration=config(False))
    call = host.prepare(q, k, v, .125)
    assert len(call.artifact.data["host_descriptors"]) == 4
    call.enqueue()
    expected = device(q, k, v, .125)
    torch.testing.assert_close(call.result(), expected, rtol=.002, atol=.002)
    changed = tuple(torch.empty_like(t) if isinstance(t, torch.Tensor) else t for t in call.values)
    for src, dst in zip((q, k, v), changed[:3], strict=True):
        dst.copy_(src)
    changed[2].fill_(1)
    call.launch_bound(changed)
    torch.testing.assert_close(changed[3], torch.ones_like(q), rtol=.002, atol=.002)
    torch.testing.assert_close(call.result(), expected, rtol=.002, atol=.002)
    if kernel is online_attention:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call.enqueue()
        v.zero_()
        graph.replay()
        torch.testing.assert_close(call.result(), torch.zeros_like(q), rtol=0, atol=0)
