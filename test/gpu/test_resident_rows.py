"""Wide complete rows share an input across reductions and map publication."""

import json

import intentdsl as I
import pytest

from compiler_profiles import profile, specialize
from examples import softmax
from examples.reductions.ops import softmax_exp2


@I.kernel
def relative_amplitude(x: I.In[I.f16, ("M", "N")], out: I.Out[I.f16, ("M", "N")]):
    v = I.cast(x[..., :], I.f32)
    peak = I.reduce(v, axis=-1, combine=I.max_num, init=I.neg_inf(I.f32))
    out[..., :] = I.cast(v / peak[..., None], I.f16)


@I.kernel
def relative_amplitude_f32(x: I.In[I.f16, ("M", "N")], out: I.Out[I.f32, ("M", "N")]):
    v = I.cast(x[..., :], I.f32)
    peak = I.reduce(v, axis=-1, combine=I.max_num, init=I.neg_inf(I.f32))
    out[..., :] = v / peak[..., None]


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("fn", [softmax, relative_amplitude, relative_amplitude_f32])
def test_wide_division_requires_a_single_half_consumer_and_resident_registers(fn, target):
    def emit(sm=90, width=8192, *, strict=False, enabled=True):
        cc, src = specialize(target, fn, [(512, width)] * 2)
        cfg = profile(target, sm)
        opts = cfg["exits"][target]["options"]
        opts.update(registers=65536, max_threads=1024, wide_broadcast_division=enabled)
        if target == "cutile":
            opts["contiguous_owner_rows"] = True
        if strict:
            opts["fpmath_mode"] = "strict"
        with cc.derive(cfg) as driver:
            return json.loads(driver.compile(src, exit=target))["source"]

    source = emit()
    if fn is relative_amplitude_f32:
        assert "float64" not in source
    elif target == "triton":
        assert "tl.full((1,),1.0,tl.float64)" in source
        assert "libdevice.div_rn(" in source
        tail = source.split("libdevice.div_rn(", 1)[1]
        assert tail.index("*") < tail.index("tl.float32") < tail.index("tl.float16")
    else:
        assert "ct.full((1,),1.0,ct.float64)" in source
        tail = source.split("ct.truediv(", 1)[1]
        assert "ct.RoundingMode.RN" in tail.splitlines()[0]
        assert tail.index("ct.mul(") < tail.index("ct.float32") < tail.index("ct.float16")
    assert "float64" not in emit(enabled=False)
    assert "float64" not in emit(sm=120)
    assert "float64" not in emit(strict=True)
    assert "float64" not in emit(width=16384)


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("fn", [softmax, relative_amplitude])
def test_wide_half_publication_preserves_rounding_on_device(fn, target):
    torch = pytest.importorskip("torch")
    pytest.importorskip("cuda.tile" if target == "cutile" else "triton")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("requires SM90")
    x = torch.randn((40, 8192), generator=torch.Generator().manual_seed(718)).half()
    x[:8] = torch.arange(65536, dtype=torch.int32).short().view(torch.float16).view(8, 8192)
    x[8] = 0.
    x[9] = -0.
    x[10] = -x[10].abs() - 1
    x[11, 0] = float("inf")
    x[12] = -float("inf")
    x[13, 1] = float("nan")
    x[14, ::2] = 2. ** -24
    x = x.cuda()
    def launch(enable):
        cfg = {"exits": {target: {"options": {"wide_broadcast_division": enable}}}}
        return I.jit(fn, backend=target, configuration=cfg)(x)

    baseline, wide = launch(False), launch(True)
    torch.testing.assert_close(wide, baseline, rtol=0, atol=0, equal_nan=True)
    live = ~baseline.isnan()
    assert torch.equal(wide.view(torch.int16)[live], baseline.view(torch.int16)[live])


@I.kernel
def normalized_energy(x: I.In[I.bf16, ("M", "N")], out: I.Out[I.bf16, ("M", "N")]):
    v = I.cast(x[..., :], I.f32)
    energy = I.sum(v * v, axis=-1, acc=I.f32)
    out[..., :] = I.cast(v * I.rsqrt(energy + 1.)[..., None], I.bf16)


def lower(kernel=softmax, *, width=32768, sm=90, stride=1, registers=65536,
          workers=1024, dense=True, forced=None, strict=False, online=None, override=None,
          tma=True, shared=232448):
    dims = (8192, width)
    cc, ir = specialize("cutile", kernel, [dims, dims])
    if kernel is not normalized_energy:
        ir = I.canonical_ir(kernel, dimensions={"Element": "bf16"})
    cfg = profile("cutile", sm)
    args = cc.configuration["exits"]["cutile"]["options"]["arguments"]
    args[0]["strides"] = [width * stride, stride]
    cfg["exits"]["cutile"]["options"].update(
        arguments=args, registers=registers, max_threads=workers, contiguous_owner_rows=dense,
        allow_tma=tma, dynamic_shared_per_block=shared,
    )
    if strict:
        cfg["exits"]["cutile"]["options"]["fpmath_mode"] = "strict"
    if forced:
        cfg["nodes"] = {"block": {"decisions": {
            "levels/execution/block::ordered-owners": {"candidate": forced}
        }}}
    key = "levels/execution/block::online-reduction"
    if online is not None:
        cfg["nodes"]["block"]["optimizations"] = {key: online}
    if override is not None:
        cfg["exits"]["cutile"]["optimizations"] = {key: override}
    with cc.derive(cfg) as c:
        native, report = c.compile(ir, exit="cutile", explain=True)
    candidates = {
        e["details"]["candidate"]: e["details"]["terms"] for e in report["events"]
        if e["action"] == "candidate"
    }
    return json.loads(native), candidates


@pytest.mark.parametrize("fn", [softmax, relative_amplitude])
@pytest.mark.parametrize("width,workers,occupancy", [(4096, 4, 4), (8192, 8, 2)])
def test_complete_row_prices_live_streams_and_keeps_the_original_launch(fn, width, workers, occupancy):
    shape = (512, width)
    cc, ir = specialize("cutile", fn, [shape, shape])

    def rows(**options):
        cfg = profile("cutile")
        cfg["exits"]["cutile"]["options"].update(**options)
        with cc.derive(cfg) as compiler:
            pkg = json.loads(compiler.compile(ir, exit="cutile"))
        return pkg["source"], [(r["native"].get("num_worker_warps"), r["native"]["occupancy"])
                               for r in pkg["rows"]]

    src, launches = rows()
    assert launches == [(workers, occupancy), (8, 1)]
    manual, fixed = rows(wide_group_workers=False)
    assert src == manual and fixed == [(8, 1)]
    assert src.count("ct.load(") == 1


@pytest.mark.parametrize("options,stage,publish", [
    ({}, True, True), (dict(tma=False), False, False), (dict(shared=49152), False, False),
    (dict(width=8192), False, False), (dict(shared=98304), True, False),
    (dict(shared=131072), True, True),
])
def test_resident_row_stages_transfers_only_with_room_for_each_stream(options, stage, publish):
    native, _ = lower(**options)
    lines = native["source"].splitlines()
    reads = [s for s in lines if "ct.load(" in s]
    (write,) = [s for s in lines if "ct.store(" in s]
    # Disabling asynchronous transfer preserves the same resident row.
    assert len(reads) == 1
    assert "ct.gather(" not in native["source"] and "ct.scatter(" not in native["source"]
    assert all(f"allow_tma={stage}" in read for read in reads)
    assert f"allow_tma={publish}" in write


def test_resident_store_rechecks_both_streams_at_the_callable_boundary():
    dims = (512, 32768)
    cc, ir = specialize("cutile", normalized_energy, [dims, dims])
    cfg = profile("cutile", 90)
    opts = cfg["exits"]["cutile"]["options"]
    opts.update(registers=65536, max_threads=1024, contiguous_owner_rows=True)
    with cc.derive(cfg) as compiler:
        src = compiler.compile(ir, exit="cutile", through="cutile@callable", text=True)
        assert src.count(b"ct_src.bulk_store") == 1
        compiler.compile(src, exit="cutile", after="cutile@callable")
        missing = src.replace(b"allow_tma = true", b"allow_tma = false")
        with pytest.raises(I.CompilationError, match="bulk store"):
            compiler.compile(missing, exit="cutile", after="cutile@callable")
    opts["dynamic_shared_per_block"] = 98304
    with cc.derive(cfg) as small:
        with pytest.raises(I.CompilationError, match="bulk store"):
            small.compile(src, exit="cutile", after="cutile@callable")


def test_staged_bfloat16_rows_share_a_compensated_reciprocal():
    src = lower()[0]["source"]
    assert src.count("ct.truediv(") == 1 and "ct.bitcast(" in src
    assert "ct.full((1,),1.0,ct.float64)" in src
    # Both products are added before RN32, then and only then narrowed.
    assert src.count("ct.mul(") >= 4
    assert src.rindex("ct.add(") < src.rindex("ct.float32") < src.rindex("ct.bfloat16")
    for options in (dict(sm=120), dict(strict=True), dict(shared=49152), dict(tma=False)):
        assert "ct.float64" not in lower(**options)[0]["source"]


@I.kernel
def scaled_row(x: I.In[I.bf16, ("M", "N")], out: I.Out[I.bf16, ("M", "N")]):
    v = I.cast(x[..., :], I.f32)
    peak = I.reduce(v, axis=-1, combine=I.max_num, init=I.neg_inf(I.f32))
    out[..., :] = I.cast(v / peak[..., None], I.bf16)


@pytest.mark.parametrize("program", [softmax, scaled_row])
def test_bfloat16_row_reciprocal_matches_rn32_including_underflow(program):
    torch = pytest.importorskip("torch")
    pytest.importorskip("cuda.tile")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("requires SM90")
    n = 32768
    gen = torch.Generator().manual_seed(1431)
    x = torch.randn((48, n), generator=gen).bfloat16()
    x[:2] = torch.arange(65536, dtype=torch.int32).short().view(torch.bfloat16).view(2, n)
    x[2] = 0.
    x[3] = -0.
    x[4] = -x[4].abs() - 1
    x[5] = -float("inf")
    x[6, 0] = float("inf")
    x[7, 0] = float("nan")
    x[8:12] = torch.tensor([2. ** -133, -2. ** -133, 2. ** -126, -2. ** -126])[:, None]
    x[8:12, 0] = torch.tensor([2., 2., 256., 256.]).bfloat16()
    x[12:16, ::2] = -90.
    x = x.cuda()

    def run(enabled):
        cfg = {"exits": {"cutile": {"options": {"wide_broadcast_division": enabled}}}}
        return I.jit(program, backend="cutile", configuration=cfg)(x)

    actual, reference = run(True), run(False)
    torch.testing.assert_close(actual, reference, atol=0, rtol=0, equal_nan=True)
    finite_or_inf = ~reference.isnan()
    assert torch.equal(actual.view(torch.int16)[finite_or_inf], reference.view(torch.int16)[finite_or_inf])


@pytest.mark.parametrize("kernel", [softmax, softmax_exp2, normalized_energy])
@pytest.mark.parametrize("sm,shared", [(90, 232448), (120, 101376)])
def test_complete_reduction_reuses_one_load_and_keeps_author_rounding(kernel, sm, shared):
    native, candidates = lower(kernel, sm=sm, shared=shared)
    src = native["source"]
    assert src.count("ct.load(") == 1 and src.count("ct.store(") == 1
    assert " in range(" not in src and "ct.gather(" not in src
    workers = native["rows"][0]["native"]
    assert workers["num_worker_warps"] == 8 and workers["occupancy"] == 1
    assert candidates["owners-1"]["row_input_sweeps"]["value"] == 1
    if kernel is softmax:
        assert candidates["tokens-4096"]["row_input_sweeps"]["value"] == 2
        assert "ct.truediv(" in src and "rounding_mode=ct.RoundingMode.RN" in src
        assert src.count("ct.exp(") == 1 and "ct.exp2(" not in src
    if kernel is softmax_exp2:
        assert src.count("ct.exp2(") == 1


@pytest.mark.parametrize("options", [
    dict(width=32767), dict(width=65536), dict(stride=2),
    dict(sm=120, registers=49152), dict(sm=120, workers=128), dict(sm=120, width=65536),
    dict(registers=32768), dict(workers=128), dict(dense=False), dict(strict=True),
])
def test_residency_requires_complete_direct_rows_and_the_register_budget(options):
    native, candidates = lower(**options)
    assert all("row_input_sweeps" not in row for row in candidates.values())
    assert " in range(" in native["source"]


@pytest.mark.parametrize("online,override,loops", [(True, None, 2), (False, None, 3),
                                                   (False, True, 2), (True, False, 3)])
def test_pinned_control_counts_the_actual_streaming_passes(online, override, loops):
    native, terms = lower(forced="tokens-4096", online=online, override=override)
    assert native["source"].count(" in range(") == loops
    assert terms["tokens-4096"]["row_input_sweeps"]["value"] == loops


@pytest.mark.parametrize("kernel", [softmax, normalized_energy])
def test_wide_complete_row_numeric_and_special_values(kernel):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile")
    width = 32768 if torch.cuda.get_device_capability()[0] in (9, 12) else 16384
    rng = torch.Generator().manual_seed(73)
    x = torch.randn((31, width), generator=rng).to(device="cuda", dtype=torch.bfloat16)
    x[0] = 0
    x[1, ::2] = 12
    if kernel is softmax:
        x[2] = -float("inf")
        x[3, 0] = float("inf")
        x[4, 0] = float("nan")
        expected = torch.softmax(x.float(), dim=1)
    else:
        v = x.double()
        expected = v / (v.square().sum(1, keepdim=True) + 1.).sqrt()
    out = torch.empty_like(x)
    I.jit(kernel, backend="cutile")(x, out)
    torch.testing.assert_close(out, expected.to(x.dtype), rtol=0.01, atol=1.e-7, equal_nan=True)
