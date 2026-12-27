"""Recheck complete FP32 panel definitions when restarting at BANG C IR."""

import math
import re

import pytest

import intentdsl as I
from examples import softmax, softmax_exp2
from intentdsl.native import CompilationError


def compiler(**kwargs):
    opts = dict(calibration="mlu370", clusters=4, cores=4, isa=372,
                nram_bytes=786432, sram_bytes=4194304, wram_bytes=1048576,
                arguments=[dict(shape=[512, 1024], strides=[1024, 1], alias_group=i)
                           for i in range(2)])
    return I.Compiler(configuration={"exits": {"bangc": {"options": opts, **kwargs}}})


def callable_ir(c):
    return c.compile(I.canonical_ir(softmax_exp2), exit="bangc",
                     through="bangc@callable", text=True).decode()


def test_sign_repair_elision_can_be_disabled():
    with compiler(optimizations={"exits/bangc::elide-proven-half-sign-repair": False}) as c:
        original = callable_ir(c)
        assert "bangc_src.vec_half_rn" in original
        assert b"narrow_half_rn(" in c.compile(original, exit="bangc", after="bangc@callable")
    with compiler() as c:
        selected = callable_ir(c)
        assert "bangc_src.vec_half_no_neg_zero" in selected
        source = c.compile(selected, exit="bangc", after="bangc@callable")
        assert b"__bang_float2half_rn(" in source and b"narrow_half_rn(" not in source


@pytest.mark.parametrize("width", [4096, 8192])
def test_strict_division_retains_its_rounding_and_certifies_the_result(width):
    # Exercise the independent sign proof on the unfused two-map schedule.
    opts = dict(calibration="mlu370", clusters=4, cores=4, isa=372, half_quotient=False,
                nram_bytes=786432, sram_bytes=4194304, wram_bytes=1048576,
                arguments=[dict(shape=[512, width], strides=[width, 1], alias_group=i)
                           for i in range(2)])
    with I.Compiler(configuration={"exits": {"bangc": {"options": opts}}}) as cc:
        ir = cc.compile(I.canonical_ir(softmax), exit="bangc",
                        through="bangc@callable", text=True).decode()
        assert '"bangc_src.vec_div_rn"' in ir
        assert '"bangc_src.vec_half_no_neg_zero"' in ir
        assert '"bangc_src.row_exp"' in ir
        bad = ir.replace("0.000000e+00 : f32", "-0.000000e+00 : f32")
        assert bad != ir
        with pytest.raises(CompilationError, match="negative zero"):
            cc.compile(bad, exit="bangc", after="bangc@callable")


def test_strict_division_sign_at_underflow_and_nonfinite_rows():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    if not torch.mlu.is_available():
        pytest.skip("requires a physical MLU")
    rng = torch.Generator().manual_seed(419)
    x = torch.randn((512, 4096), generator=rng).half()
    x[0].fill_(-math.inf)
    x[1, 1] = math.inf
    x[2, 2] = math.nan
    x[3, 0] = -0.0
    x[3, 1] = 0.0
    x[4, 1::2] = -103.0
    x[5, 1::2] = -105.0
    x[6, 0] = 65504.
    cfg = {"exits": {"bangc": {"options": {"half_quotient": False}, "optimizations": {
        "exits/bangc::elide-proven-half-sign-repair": False}}}}
    device = x.to("mlu")
    observed = I.jit(softmax, backend="bangc")(device).cpu()
    repaired = I.jit(softmax, backend="bangc", configuration=cfg)(device).cpu()
    torch.testing.assert_close(observed, repaired, rtol=0, atol=0, equal_nan=True)
    assert not torch.signbit(observed[observed == 0]).any()
    assert observed[:3].isnan().all()
    torch.testing.assert_close(observed, x.float().softmax(-1).half(),
                               rtol=.002, atol=2**-23, equal_nan=True)


def test_negative_zero_scale_keeps_full_conversion():
    with compiler() as c:
        text = c.compile(I.canonical_ir(softmax_exp2), exit="bangc",
                         through="dsa@supplied", text=True).decode()
        altered = text.replace("1.000000e+00 : f32", "-0.000000e+00 : f32")
        assert altered != text
        source = c.compile(altered, exit="bangc", after="dsa@supplied")
        assert b"narrow_half_rn(" in source


@pytest.mark.parametrize("factor, safe", [
    ("-0.000000e+00", False), ("-1.000000e+00", False), ("0xFF800000", False),
    ("0.000000e+00", True), ("0x7F800000", True), ("0x7FC00000", True),
])
def test_resumed_half_cast_rechecks_scalar_sign(factor, safe):
    with compiler() as c:
        text = callable_ir(c)
        altered = text.replace("1.000000e+00 : f32", factor + " : f32")
        assert altered != text
        if safe:
            c.compile(altered, exit="bangc", after="bangc@callable")
        else:
            with pytest.raises(CompilationError, match="without negative zero"):
                c.compile(altered, exit="bangc", after="bangc@callable")


@pytest.mark.parametrize("rows", [2, 4])
@pytest.mark.parametrize("mutation", ["alias", "missing", "duplicate", "empty"])
@pytest.mark.parametrize("checked", [False, True])
def test_resumed_half_cast_needs_complete_rows(mutation, rows, checked):
    cfg = {"nodes": {"dsa": {"decisions": {
        "levels/storage/dsa::ordered-supply": {"candidate": f"double-buffer-16-b{rows}"}
    }}}}
    opts = {"exits/bangc::share-checked-panel-bounds": checked}
    with compiler(optimizations=opts) as base, base.derive(cfg) as c:
        text = callable_ir(c)
        assert ('"bangc_src.checked_panel_max"' in text) == checked
        maps = re.findall(r' *"bangc_src.vec_scalar"[^\n]+', text)
        assert len(maps) >= 2
        if mutation == "alias":
            scratch = re.search(r'"bangc_src.row_exp2_ftz"\(%\w+, (%\w+),', text)[1]
            offset = re.search(rf'{scratch} = "bangc_src.nram_ptr"\(%\w+, (%\w+)\)', text)[1]
            altered = re.sub(rf"{offset} = arith.constant \d+ : i64",
                             f"{offset} = arith.constant 0 : i64", text)
        elif mutation == "empty":
            row_count = re.findall(r'"bangc_src.row_reduce"\([^,]+,[^,]+,[^,]+, (%\w+),', text)[-1]
            altered = text.replace(row_count + f" = arith.constant {rows}",
                                   row_count + " = arith.constant 0")
        else:
            altered = text.replace(maps[-1], maps[-2] if mutation == "duplicate" else "")
        assert altered != text
        # The shared scratch and row count are verified at the first
        # producer. Disable range sharing above to test the cast alone.
        reason = ("complete disjoint FP16" if checked and mutation in ("alias", "empty")
                  else "without negative zero")
        with pytest.raises(CompilationError, match=reason):
            c.compile(altered, exit="bangc", after="bangc@callable")
