"""A complete narrow row has one expanded value per reduction lane."""

import json

import intentdsl as I
import pytest

from compiler_profiles import profile, specialize
from examples import softmax
from examples.attention.context import merge_context
from examples.attention.decode import merge_context_exp2
from examples.reductions.ops import softmax_exp2


def column_warps(fn, width, *, span=16, sm=120, registers=65536):
    cc, ir = specialize("triton", fn, [(8, 32, span, width), (8, 32, span), (8, 32, width)])
    cfg = profile("triton", sm)
    cfg["exits"]["triton"]["options"]["registers"] = registers
    with cc.derive(cfg) as compiler:
        data = json.loads(compiler.compile_runtime(ir, exit="triton")[0])
    return [row["native"]["num_warps"] for row in data["rows"]]


@pytest.mark.parametrize("fn", [merge_context, merge_context_exp2])
def test_full_column_reduction_has_warp_local_candidate_within_budget(fn):
    assert column_warps(fn, 128) == [1, 2, 4]
    assert column_warps(fn, 128, span=8) == [1, 2, 4]
    assert column_warps(fn, 128, span=15) == [1, 2, 4]
    assert column_warps(fn, 128, span=8, registers=32768)[0] > 1
    assert column_warps(fn, 64, registers=32768) == [1, 2, 4]
    assert column_warps(fn, 128, sm=90)[0] > 1
    assert column_warps(fn, 128, registers=32768)[0] > 1
    assert column_warps(fn, 128, span=17)[0] > 1
    assert column_warps(fn, 128, span=32)[0] > 1
    assert column_warps(fn, 256)[0] > 1


def lower(fn=softmax, *, width=32768, sm=120, stride=1, **hints):
    shape = (8192, width)
    cc, _ = specialize("triton", fn, [shape, shape])
    ir = I.canonical_ir(fn, dimensions={"Element": "bf16"})
    cfg = profile("triton", sm)
    views = cc.configuration["exits"]["triton"]["options"]["arguments"]
    views[0]["strides"] = [width * stride, stride]
    cfg["exits"]["triton"]["options"].update(arguments=views, **hints)
    with cc.derive(cfg) as c:
        return json.loads(c.compile_runtime(ir, exit="triton")[0])


@pytest.mark.parametrize("fn", [softmax, softmax_exp2])
@pytest.mark.parametrize("sm", [90, 120])
def test_expanded_single_owner_reuses_the_input_and_respects_warp_limits(fn, sm):
    data = lower(fn, sm=sm)
    source = data["source"]
    assert " in range(" not in source
    assert source.count("tl.load(") == source.count("tl.store(") == 1
    assert source.count("tl.sum(") == 1
    assert {r["native"]["num_warps"] for r in data["rows"]} == {8, 16, 32}
    assert all(r["native"]["num_warps"] <= 16 for r in lower(fn, sm=sm, max_threads=512)["rows"])


@pytest.mark.parametrize("kwargs", [
    dict(width=32767), dict(width=65536), dict(registers=32768), dict(max_threads=256),
    dict(stride=2), dict(fpmath_mode="strict"), dict(resident_row_reductions=False)
])
def test_nonresident_rows_do_not_claim_a_single_sweep(kwargs):
    data = lower(**kwargs)
    assert " in range(" in data["source"]


def test_all_full_row_launches_against_wide_precision_with_nonfinite_values():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    x = torch.randn((9, 32768), dtype=torch.bfloat16, device="cuda")
    x[0, :] = -torch.inf
    x[1, 79] = torch.inf
    x[2, 111] = torch.nan
    x[3, 2::3] = -torch.inf
    expected = torch.softmax(x.double(), dim=1).bfloat16()
    out = torch.empty_like(x)
    cfg = {"nodes": {"block": {"decisions": {
        "levels/execution/block::ordered-owners": {"candidate": "owners-1"}
    }}}}
    call = I.jit(softmax, backend="triton", configuration=cfg).prepare(x, outputs=(out,))
    assert call.artifact.data["source"].count("tl.load(") == 1
    for row in call.artifact.data["rows"]:
        out.fill_(1.)
        call.bind_row(row["id"]).execute()
        torch.testing.assert_close(out, expected, rtol=.008, atol=1e-7, equal_nan=True)
