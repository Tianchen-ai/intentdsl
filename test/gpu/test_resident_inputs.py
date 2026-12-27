"""Row collectives with read-only vectors used by the final map."""
import json
import math

import intentdsl as I
import pytest

from compiler_profiles import profile, specialize
from examples.reductions.ops import layer_norm, rms_norm, softmax


@I.kernel
def projection(x: I.In[I.f32, ("M", "N")], a: I.In[I.f32, ("N",)],
               out: I.Out[I.f32, ("M", "N")]):
    values = x[..., :]
    total = I.sum(values, axis=-1, acc=I.f32)
    out[..., :] = values + total[..., None] * a[:]


@I.kernel
def independent_folds(x: I.In[I.f32, ("M", "N")], out: I.Out[I.f32, ("M", "N")]):
    values = x[..., :]
    peak = I.reduce(values, axis=-1, combine=I.max_num, init=-I.inf)
    total = I.sum(values, axis=-1, acc=I.f32)
    out[..., :] = values + (total - peak)[..., None]


@I.kernel
def varying_input(x: I.In[I.f32, ("M", "N")], a: I.In[I.f32, ("M", "N")],
                  out: I.Out[I.f32, ("M", "N")]):
    values = x[..., :]
    total = I.sum(values, axis=-1, acc=I.f32)
    out[..., :] = values + total[..., None] * a[..., :]


def paired_owners():
    return {"nodes": {"block": {"decisions": {
        "levels/execution/block::ordered-owners": {"candidate": "owners-2"}}}}}


@pytest.mark.parametrize("fn,columns", [(layer_norm, 4096), (projection, 1024)])
@pytest.mark.parametrize("scheme", ["owners-1", "tokens"])
@pytest.mark.parametrize("stride", [1, 2])
def test_independent_vectors_can_issue_alongside_the_complete_row(fn, columns, scheme, stride):
    matrix = (257, columns)
    tail = [(columns,), matrix, None, None] if fn is layer_norm else [matrix]
    cc, ir = specialize("cutile", fn, [matrix, (columns,), *tail])
    if fn is layer_norm:
        ir = I.canonical_ir(fn, dimensions={"Element": "bf16"})
    cfg = profile("cutile", 120)
    args = cc.configuration["exits"]["cutile"]["options"]["arguments"]
    args[1]["strides"] = [stride]
    cfg["exits"]["cutile"]["options"].update(arguments=args, contiguous_owner_rows=True)
    tile = f"tokens-{columns}" if scheme == "tokens" else scheme
    cfg["nodes"] = {"block": {"decisions": {
        "levels/execution/block::ordered-owners": {"candidate": tile}}}}
    with cc.derive(cfg) as c:
        src = json.loads(c.compile(ir, exit="cutile"))["source"]
    if stride == 1:
        assert src.index("ct.load(v0,") < src.index("ct.load(v1,") < src.index("ct.sum(")
        if fn is layer_norm:
            assert src.index("ct.load(v2,") < src.index("ct.sum(")
        assert "ct.gather(" not in src
        side = next(line for line in src.splitlines() if "ct.load(v1," in line)
        assert "allow_tma=False" in side and f"shape=({columns},)" in side
    else:
        assert "ct.gather(v1," in src and "ct.load(v1," not in src


@pytest.mark.parametrize("stride", [1, 2])
def test_narrow_view_replay_with_a_shared_row_parameter(stride):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile")
    cfg = {"nodes": {"block": {"decisions": {
        "levels/execution/block::ordered-owners": {"candidate": "tokens-1024"}}}}}
    x = torch.randint(-2, 3, (257, 1024), device="cuda").float()
    parameter = torch.arange(1024 * stride, device="cuda", dtype=torch.float32)[::stride]
    y = I.jit(projection, backend="cutile", configuration=cfg)(x, parameter)
    torch.testing.assert_close(y, x + x.sum(1, keepdim=True) * parameter, rtol=0, atol=0)


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("fn", [rms_norm, projection])
@pytest.mark.parametrize("rows,columns", [(8192, 4096), (8193, 4096), (8192, 4093)])
def test_only_a_complete_row_pair_drops_the_extent_guard(target, fn, rows, columns):
    matrix = (rows, columns)
    args = [matrix, (columns,), matrix] + ([None, None] if fn is rms_norm else [])
    cc, ir = specialize(target, fn, args)
    if fn is rms_norm:
        ir = I.canonical_ir(fn, dimensions={"Element": "bf16", "*M": (rows,), "N": columns})
    cfg = profile(target, 120)
    cfg.update(paired_owners())
    with cc.derive(cfg) as compiler:
        program = json.loads(compiler.compile(ir, exit=target))
    body = program["source"]
    assert program["grid"] == [math.ceil(rows / 2), 1, 1]
    if columns == 4096 and rows % 2 == 0:
        assert "mask=" not in body
        assert body.count("load(v0") + body.count("gather(v0") == 1
    else:
        assert "mask=" in body


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_owner_pair_reuses_values_without_losing_the_last_row(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    kernel = I.jit(projection, backend=target, configuration=paired_owners())
    gen = torch.Generator().manual_seed(884)
    for r, c in [(512, 512), (513, 512), (512, 509)]:
        x = torch.randint(-2, 3, (r, c), generator=gen).float()
        weight = torch.arange(c).float() - 7
        expected = x + x.sum(-1, keepdim=True) * weight
        torch.testing.assert_close(kernel(x.cuda(), weight.cuda()).cpu(), expected, atol=0, rtol=0)


def lower(fn=layer_norm, target="cutile", *, n=8192, stride=1, alias=False, **hints):
    matrix = (4096, n)
    shapes = ([matrix, (n,), (n,), matrix, None, None] if fn is layer_norm else
              [matrix, matrix] if fn in (softmax, independent_folds) else
              [matrix, matrix if fn is varying_input else (n,), matrix])
    cc, ir = specialize(target, fn, shapes)
    if fn is layer_norm:
        ir = I.canonical_ir(fn, dimensions={"Element": "f32"})
    cfg = profile(target)
    views = cc.configuration["exits"][target]["options"]["arguments"]
    views[1]["strides"][-1] = stride
    if alias:
        views[1]["alias_group"] = 3 if fn is layer_norm else 2
    cfg["exits"][target]["options"].update(arguments=views, **hints)
    with cc.derive(cfg) as c:
        prog, report = c.compile(ir, exit=target, explain=True)
    rows = {e["details"]["candidate"]: e["details"]["terms"] for e in report["events"]
            if e["action"] == "candidate"}
    return json.loads(prog), rows


@pytest.mark.parametrize("fn,count", [(layer_norm, 2), (projection, 1)])
def test_single_row_broadcast_inputs_do_not_multiply_with_sweep_count(fn, count):
    program, rows = lower(fn)
    source = program["source"]
    assert " in range(" not in source and "ct.gather(" not in source
    assert source.count("ct.load(") == 1 + count and source.count("ct.store(") == 1
    resident = rows["owners-1"]
    assert resident["row_panel_words"]["value"] == (2 + count) * 8192
    assert resident["row_input_sweeps"]["value"] == 1
    assert resident["row_epilogue_read_bytes"]["value"] == count * 8192 * 4
    streamed = rows["tokens-4096"]
    assert streamed["row_epilogue_read_bytes"] == resident["row_epilogue_read_bytes"]
    assert streamed["row_input_sweeps"]["value"] == (3 if fn is layer_norm else 2)
    assert "row_panel_words" not in streamed


def test_two_reorderable_collectives_do_not_imply_an_online_pair():
    _, rows = lower(independent_folds)
    assert rows["tokens-4096"]["row_input_sweeps"]["value"] == 3


def test_table_width_reuses_the_exact_exponential():
    optimized, _ = lower(softmax, n=4096)
    src = optimized["source"]
    assert src.count("ct.load(") == src.count("ct.exp(") == src.count("ct.truediv(") == 1
    assert "ct.RoundingMode.RN" in src
    assert "ct.exp2(" not in src


@pytest.mark.parametrize("kw", [
    {"stride": 2}, {"alias": True}, {"n": 8191}, {"n": 16384},
    {"max_threads": 128}, {"registers": 65534}, {"fpmath_mode": "strict"},
    {"resident_row_inputs": False}, {"fn": varying_input},
])
def test_residency_does_not_cross_shape_effect_or_budget_boundaries(kw):
    _, choices = lower(**kw)
    assert all("row_panel_words" not in terms for terms in choices.values())


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_profile_switch_is_typed(target):
    with pytest.raises(I.CompilationError, match="resident_row_inputs must be a boolean"):
        lower(target=target, resident_row_inputs="true")


@pytest.mark.parametrize("fn", [projection, layer_norm])
@pytest.mark.parametrize("n", [4096, 8192])
def test_row_vectors_on_device(fn, n):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile")
    rng = torch.Generator().manual_seed(914)
    x, a, b = [torch.randn(s, generator=rng).cuda() for s in ((13, n), (n,), (n,))]
    x[2, 5], x[7, 19] = math.nan, math.inf
    config = {"exits": {"cutile": {"options": {"resident_row_inputs": True}}}}
    op = I.jit(fn, backend="cutile", configuration=config)
    if fn is layer_norm:
        out = op(x, a, b, 1. / n, 1.e-5)
        ref = torch.nn.functional.layer_norm(x.double(), (n,), a.double(), b.double(), 1.e-5)
    else:
        out = op(x, a)
        ref = x.double() + x.double().sum(dim=-1, keepdim=True) * a.double()
    torch.testing.assert_close(out, ref.float(), rtol=3.e-5, atol=2.e-4, equal_nan=True)


@pytest.mark.parametrize("fn,reads,words", [
    (softmax, 1, 8192), (projection, 2, 24576), (layer_norm, 3, 32768),
    (independent_folds, 1, 16384),
])
def test_sm90_full_strip_keeps_one_image_across_all_consumers(fn, reads, words):
    package, terms = lower(fn, target="triton", registers=65536, max_threads=1024)
    src = package["source"]
    assert src.count("tl.load(") == reads and src.count("tl.store(") == 1
    assert terms["owners-1"]["row_panel_words"]["value"] == words
    assert terms["owners-1"]["row_input_sweeps"]["value"] == 1
    assert all(row["rows"] == 1 for row in package["rows"])
    if fn is softmax:
        assert src.count("libdevice.exp(") == src.count("libdevice.div_rn(") == 1
        assert "tl.full((1,),1.0,tl.float64)" in src and "tl.exp2(" not in src
        direct, _ = lower(fn, target="triton", registers=65536, max_threads=1024,
                          wide_broadcast_division=False)
        control = direct["source"]
        assert control.count("libdevice.exp(") == control.count("tl.div_rn(") == 1
        assert control.count("tl.load(") == 1 and "tl.float64" not in control
    # A caller may still compare the original schedule at fixed semantics.
    _, without = lower(fn, target="triton", registers=65536, max_threads=1024,
                       resident_row_inputs=False)
    assert "row_input_sweeps" not in without["owners-1"]


@pytest.mark.parametrize("hints", [
    {"stride": 2}, {"alias": True}, {"max_threads": 256}, {"registers": 65535},
    {"fpmath_mode": "strict"}, {"fn": varying_input}, {"n": 8191},
])
def test_sm90_resident_rows_require_exact_independent_inputs(hints):
    _, terms = lower(target="triton", **dict({"max_threads": 1024, "registers": 65536}, **hints))
    assert all("row_panel_words" not in item for item in terms.values())


def test_sm90_full_strip_matches_ieee_on_every_launch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("requires SM90")
    # A very short grid may legitimately use independent token partitions.
    x = torch.randn((513, 8192), generator=torch.Generator().manual_seed(498)).half()
    x[0].fill_(-torch.inf)
    x[1, 7] = torch.inf
    x[2, 113] = torch.nan
    x[3, ::2] = -torch.inf
    x[4, 0] = 65504.
    x = x.cuda()
    out = torch.empty_like(x)
    ref = torch.softmax(x.double(), dim=1).half()
    call = I.jit(softmax, backend="triton").prepare(x, outputs=(out,))
    assert call.artifact.data["source"].count("tl.load(") == 1
    for row in call.artifact.data["rows"]:
        out.fill_(4)
        call.bind_row(row["id"]).execute()
        torch.testing.assert_close(out, ref, rtol=.001, atol=2**-24, equal_nan=True)
