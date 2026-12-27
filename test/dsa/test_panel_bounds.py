"""Only a checked panel and its complete reaching definitions justify range reuse."""
import json
import re

import pytest
import intentdsl as I
from compiler_profiles import specialize
from examples import softmax, softmax_exp2

PASS = "exits/bangc::share-checked-panel-bounds"
OFF = {"exits": {"bangc": {"optimizations": {PASS: False}}}}
SPLIT = {"exits": {"bangc": {"optimizations": {"exits/bangc::combine-row-scales": False}}}}


@I.kernel
def shifted_weights(x: I.In[I.f16, ("M", "N")], y: I.Out[I.f16, ("M", "N")]):
    v = I.cast(x[..., :], I.f32)
    m = I.reduce(v, axis=-1, combine=I.max_num, init=I.neg_inf(I.f32))
    y[..., :] = I.cast(I.exp((v - m[..., None]) * 0.375), I.f16)


@I.kernel
def tempered_weights(x: I.In[I.f16, ("M", "N")], y: I.Out[I.f16, ("M", "N")]):
    values = I.cast(x[..., :], I.f32)
    peak = I.reduce(values, axis=-1, combine=I.max_num, init=-I.inf)
    z = (values - peak[..., None]) * 0.375
    weights = I.exp2(z, approximate=True, flush_to_zero=True)
    scale = I.fdiv(I.f32(1), I.sum(weights, axis=-1), approximate=True, flush_to_zero=True)
    y[..., :] = I.cast(weights * scale[..., None], I.f16)


@I.kernel
def large_scale(x: I.In[I.f16, ("M", "N")], y: I.Out[I.f16, ("M", "N")]):
    v = I.cast(x[..., :], I.f32)
    m = I.reduce(v, axis=-1, combine=I.max_num, init=I.neg_inf(I.f32))
    y[..., :] = I.cast(I.exp((v - m[..., None]) * 4.0), I.f16)


def panel(fn, rows=512, width=4096):
    return specialize("bangc", fn, [(rows, width)] * 2)


def ir(cc, source):
    return cc.compile(source, exit="bangc", through="bangc@callable", text=True).decode()


@pytest.mark.parametrize("fn", [softmax_exp2, tempered_weights])
def test_complete_row_scales_require_in_place_private_addresses(fn):
    cc, src = panel(fn)
    with cc:
        text = ir(cc, src)
        pairs = re.findall(r'"bangc_src.vec_shift_scale"\((%\w+), (%\w+),', text)
        assert len(pairs) == 4
        assert "bangc_src.vec_add_negated_scalar" not in text
        with cc.derive(SPLIT) as plain:
            original = ir(plain, src)
            assert original.count("bangc_src.vec_add_negated_scalar") == 4
            assert "bangc_src.vec_shift_scale" not in original
        _, right = pairs[0]
        # Use the earlier source on a later destination to preserve dominance.
        cross_row = text.replace(f"vec_shift_scale\"({pairs[1][0]}, {pairs[1][1]},",
                                 f"vec_shift_scale\"({pairs[1][0]}, {right},")
        assert cross_row != text
        with pytest.raises(I.CompilationError, match="row intervals"):
            cc.compile(cross_row, after="bangc@callable", exit="bangc")


def test_no_shift_scale_through_a_distinct_output_panel():
    cc, src = panel(shifted_weights)
    with cc:
        text = ir(cc, src)
        assert "bangc_src.vec_shift_scale" not in text
        assert "bangc_src.vec_add_negated_scalar" in text


@pytest.mark.parametrize("fn", [tempered_weights, softmax_exp2])
def test_device_packed_shift_retains_both_rounding_steps(fn):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    if not torch.mlu.is_available():
        pytest.skip("requires MLU")
    x = torch.randn((512, 4096), generator=torch.Generator().manual_seed(2037)).half()
    x[:16] = torch.arange(65536, dtype=torch.int32).short().view(torch.float16).view(16, -1)
    x[16, :2] = torch.tensor([0., -0.])
    x[19, 3] = -127.
    x = x.mlu()
    lhs = I.jit(fn, backend="bangc")(x).cpu()
    rhs = I.jit(fn, backend="bangc", configuration=SPLIT)(x).cpu()
    assert torch.equal(lhs.isnan(), rhs.isnan())
    assert torch.equal(lhs[~lhs.isnan()].view(torch.int16), rhs[~rhs.isnan()].view(torch.int16))


@pytest.mark.parametrize("fn", [softmax, softmax_exp2, shifted_weights])
def test_finite_bound_is_an_ssa_value_and_a_separate_optimization(fn):
    cc, source = panel(fn)
    text = ir(cc, source)
    assert text.count('"bangc_src.checked_panel_max"') == 1
    token = re.search(r'(%\w+) = "bangc_src.checked_panel_max"', text).group(1)
    lines = [s for s in text.splitlines() if '"bangc_src.row_exp' in s
             or '"bangc_src.vec_div_half_rn"' in s]
    assert lines and all(f", {token})" in line for line in lines)
    if fn is softmax:
        assert any("vec_div_half_rn" in line for line in lines)
    body = json.loads(cc.compile(text, exit="bangc", after="bangc@callable"))["source"]
    assert "checked_group_max_num(" in body.split("__mlu_global__")[-1]
    with cc.derive(OFF) as plain:
        unguarded = ir(plain, source)
        assert '"bangc_src.checked_panel_max"' not in unguarded
        assert '"bangc_src.row_reduce"' in unguarded


@pytest.mark.parametrize("fn,rows,width", [(large_scale, 512, 4096), (softmax, 513, 4096),
                                           (softmax, 512, 4113)])
def test_large_intervals_or_ragged_rows_do_not_share_the_predicate(fn, rows, width):
    cc, source = panel(fn, rows, width)
    assert '"bangc_src.checked_panel_max"' not in ir(cc, source)


@pytest.mark.parametrize("fn,limit,bits", [
    (softmax, 8, "0x4800"), (softmax_exp2, 16, "0x4c00"), (shifted_weights, 16, "0x4c00")
])
def test_choose_the_widest_valid_half_interval(fn, limit, bits):
    cc, source = panel(fn)
    with cc:
        text = ir(cc, source)
        assert f"magnitude_limit = {limit} : i64" in text
        body = json.loads(cc.compile(text, after="bangc@callable", exit="bangc"))["source"]
        assert bits in next(line for line in body.splitlines() if "= checked_group_max_num(" in line)


@pytest.mark.parametrize("limit", [0, 9, 16, 32])
def test_replay_rejects_unproved_or_unrepresentable_panel_limits(limit):
    cc, source = panel(softmax)
    with cc:
        text = ir(cc, source)
        edited = text.replace("magnitude_limit = 8 :", f"magnitude_limit = {limit} :")
        assert edited != text
        with pytest.raises(I.CompilationError, match="unproven finite panel bound|magnitude limit"):
            cc.compile(edited, exit="bangc", after="bangc@callable")


@pytest.mark.parametrize("bad", ["constant", "source", "missing_row", "expanded", "clobber"])
def test_replay_reconstructs_the_bound(bad):
    fn = softmax_exp2 if bad == "expanded" else softmax
    cc, source = panel(fn)
    text = ir(cc, source)
    token = re.search(r'(%\w+) = "bangc_src.checked_panel_max"', text).group(1)
    line = next(s for s in text.splitlines() if '"bangc_src.row_exp' in s)
    if bad == "constant":
        replacement = "            %forged = arith.constant true\n" + line.replace(
            f", {token})", ", %forged)")
        edited = text.replace(line, replacement)
    elif bad == "source":
        check = next(s for s in text.splitlines() if '"bangc_src.checked_panel_max"' in s)
        raw = re.search(r'"bangc_src.checked_panel_max"\((?:%\w+, ){3}(%\w+)', check).group(1)
        others = re.findall(r'(%\w+) = "bangc_src.address".*? -> memref<\?xf16, 1 : i32>', text)
        new = next(value for value in others if value != raw and text.index(value+" = ") < text.index(check))
        edited = text.replace(check, check.replace(f", {raw},", f", {new},"))
    elif bad == "missing_row":
        edited = re.sub(r'^.*"bangc_src.vec_add_negated_scalar".*\n', '', text, count=1, flags=re.M)
    elif bad == "expanded":
        edited = text.replace("1.44269502 : f32", "4.000000e+00 : f32")
    else:
        widen = next(s for s in text.splitlines() if '"bangc_src.vec_f16_to_f32"' in s)
        edited = text.replace(line, line + "\n" + widen)
    assert edited != text
    with pytest.raises(I.CompilationError, match="unproven finite panel bound|complete disjoint"):
        cc.compile(edited, exit="bangc", after="bangc@callable")


@pytest.mark.parametrize("fn", [softmax, softmax_exp2, shifted_weights])
def test_panel_guard_and_fallback_are_bit_exact_on_mlu(fn):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    if not torch.mlu.is_available():
        pytest.skip("requires a physical MLU")
    x = torch.randn((512, 4096), generator=torch.Generator().manual_seed(217)).half()
    x[:16] = torch.arange(65536, dtype=torch.int32).short().view(torch.float16).reshape(16, -1)
    x[16:24] = -0.
    x[17, -1] = 0.
    x[18, -1] = 2**-24
    x[19] = -2**-24
    x[24, -1] = 16.
    x[25, -2] = -16.
    x[32:40, ::2] = -15.9921875
    x[32:40, 1::2] = 15.9921875
    x[48, 0] = torch.nan
    x[49, -1] = torch.inf
    x[50] = -torch.inf
    x[51, 7] = -65504.
    on_device = x.to("mlu")
    out = torch.empty_like(on_device)
    plain = torch.empty_like(on_device)
    I.jit(fn, backend="bangc", configuration=OFF)(on_device, outputs=[plain])
    I.jit(fn, backend="bangc")(on_device, outputs=[out])
    actual, expected = out.cpu(), plain.cpu()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)
    keep = ~expected.isnan()
    assert torch.equal(actual.view(torch.int16)[keep], expected.view(torch.int16)[keep])
