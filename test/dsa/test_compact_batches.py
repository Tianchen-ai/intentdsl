"""One live FP32 value panel and one drain bank for dense row batches."""
import json
import re

import pytest
import intentdsl as I
from compiler_profiles import specialize
from examples import softmax, softmax_exp2
from intentdsl.native import CompilationError


def config(rows):
    suffix = f"-b{rows}" if rows != 1 else ""
    return {"nodes": {"dsa": {"decisions": {
        "levels/storage/dsa::ordered-supply": {"candidate": f"double-buffer-16{suffix}"}
    }}}}


@pytest.mark.parametrize("rows", [4096, 4095])
def test_widening_cache_is_charged_for_the_exact_batch_size(rows):
    cc, source = specialize("bangc", softmax, [(rows, 8192)] * 2)
    code, report = cc.compile_measured(source, exit="bangc")
    choices = {e["details"]["candidate"]: e["details"] for e in report["events"]
               if e.get("action") == "candidate" and e["family"].endswith("::ordered-supply")}
    def terms(label):
        return {k: t["value"] for k, t in next(iter(choices[label]["rows"].values()))["terms"].items()}
    wide = "double-buffer-16-b2"
    if rows % 2:
        # A final singleton requires ordinary strip lowering, including
        # the cached widening. The second input bank would exceed NRAM.
        assert terms("direct-16-b2")["widened_row_bytes"] == 8192 * 4
        assert terms("direct-16-b2")["prefix_reuse"] == 0
        assert wide not in choices
        with cc.derive(config(2)) as fixed, pytest.raises(CompilationError, match="unavailable"):
            fixed.compile(source, exit="bangc")
    else:
        assert choices[wide]["selected"] and terms(wide)["widened_row_bytes"] == 0
        assert terms(wide)["working_set"] == (12 * 8192 * 4 + 128) + 3 * 2 * 8192 * 2
        ir = cc.compile(source, exit="bangc", through="dsa@supplied", text=True)
        assert b"dsa.cached_row" not in ir
        assert b"owner_batch_0 = memref<1x32768xf16" in ir
        assert b"certified_div_rn(" in code


@pytest.mark.parametrize("batch,overlap,fused", [(1, False, False), (2, True, False), (2, True, True)])
def test_widened_panel_fences_the_output_bank_only_before_reuse(batch, overlap, fused):
    cc, source = specialize("bangc", softmax, [(98, 8192)] * 2)
    policy = dict(config(batch), exits={"bangc": {"options": {"half_quotient": fused}}})
    with cc.derive(policy) as fixed:
        code = json.loads(fixed.compile(source, exit="bangc"))["source"]
    body = code.split("__mlu_global__ void tile(", 1)[1]
    assert body.count("NRAM2GDRAM") == 1 + int(overlap)
    assert body.count("__sync_io();") == 2 + int(overlap)
    assert body.rindex("NRAM2GDRAM") < body.rindex("__sync_io();")
    if overlap:
        assert body.index("NRAM2GDRAM") < body.index("__bang_half2float(")
        if fused:
            narrow = body.index("divide_half_rn(")
            assert body.count("divide_half_rn(") == batch
            assert body.index("group_sum(") < body.rindex("__sync_io();", 0, narrow) < narrow
        else:
            quotient = body.rindex("certified_div_rn(")
            narrow = body.index("__bang_float2half_rn(")
            assert quotient < body.index("__sync_io();", quotient) < narrow
        assert narrow < body.index("__sync_compute();", narrow) < body.rindex("NRAM2GDRAM")


# At stride 16, 17 and 49 jobs give participants different final drains.
@pytest.mark.parametrize("rows", [34, 64, 98])
def test_complete_two_row_schedule_keeps_strict_division_results(rows):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    if not torch.mlu.is_available():
        pytest.skip("requires a physical MLU")
    x = torch.randn((rows, 8192), generator=torch.Generator().manual_seed(192)).half()
    x[0].fill_(0)
    x[1, -1] = -150.
    x[2, 7] = torch.inf
    x[3, 11] = torch.nan
    device = x.to("mlu")
    a = I.jit(softmax, backend="bangc", configuration=config(1))(device).cpu()
    b = I.jit(softmax, backend="bangc", configuration=config(2))(device).cpu()
    torch.testing.assert_close(b, a, atol=0, rtol=0, equal_nan=True)
    torch.testing.assert_close(b, x.float().softmax(-1).half(), atol=2**-23, rtol=.002, equal_nan=True)


def test_prefix_work_and_bank_lifetimes_follow_the_selected_schedule():
    cc, source = specialize("bangc", softmax_exp2, [(8192, 8192)] * 2)
    code, report = cc.compile_measured(source, exit="bangc")
    choices = {event["details"]["candidate"]: event["details"]
               for event in report["events"] if event.get("action") == "candidate"
               and event.get("family") == "levels/storage/dsa::ordered-supply"}
    wide = choices["double-buffer-16-b4"]
    assert wide["selected"]
    terms = next(iter(wide["rows"].values()))["terms"]
    assert 0 < terms["overlapped"]["value"] < terms["fetch"]["value"]
    assert terms["prefix_reuse"]["value"] > 0
    assert terms["working_set"]["value"] <= 512 * 1024
    placed = cc.compile(source, exit="bangc", through="dsa@supplied", text=True)
    assert b'owner_batch_0 = memref<1x65536xf16' in placed
    assert b'owner_batch_1 = memref<1x32768xf16' in placed
    assert b"vector<32768xf32>" in placed
    assert b"__bang_float2half_rn(" in code
    with cc.derive(config(2)) as small:
        other = small.compile(source, exit="bangc", through="dsa@supplied", text=True)
        assert b'owner_batch_0 = memref<1x32768xf16' in other
        assert b'owner_batch_1 = memref<1x16384xf16' in other


@pytest.mark.parametrize("rows,width,batch", [(64, 256, 4), (128, 512, 8), (512, 4096, 4)])
def test_regular_batch_reserves_the_same_panels_in_prediction_and_lowering(rows, width, batch):
    cc, source = specialize("bangc", softmax, [(rows, width)] * 2)
    with cc.derive(config(batch)) as fixed:
        _, report = fixed.compile_measured(source, exit="bangc")
        details = next(e["details"] for e in report["events"]
                       if e["action"] == "candidate" and e["details"].get("selected")
                       and e["family"].endswith("::ordered-supply"))
        terms = next(iter(details["rows"].values()))["terms"]
        pool = (2 * batch + max(batch, 6)) * width * 4 + 128
        assert terms["working_set"]["value"] == pool + batch * width * 6
        assert terms["prefix_reuse"]["value"] > 0
        supplied = fixed.compile(source, exit="bangc", through="dsa@supplied", text=True)
        assert f"vector_pool = memref<1x{pool}xi8".encode() in supplied
        code = json.loads(fixed.compile(source, exit="bangc"))["source"].split("__mlu_global__")[-1]
        assert code.count("row_exp(") == code.count("group_sum(") == 1
        assert code.count("divide_half_rn(") == batch


@pytest.mark.parametrize("width,batch", [(256, 4), (512, 8), (4096, 4)])
def test_expanded_quotient_panels_preserve_each_rows_rounding(width, batch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    if not torch.mlu.is_available():
        pytest.skip("requires a physical MLU")
    x = torch.randn((48 * batch, width), generator=torch.Generator().manual_seed(103)).half()
    x[0] = 0
    x[1, 1] = -150.
    x[batch - 1, -1] = torch.inf
    x[batch, 7] = torch.nan
    x[-1] = -torch.inf
    device = x.to("mlu")
    plain = I.jit(softmax, backend="bangc", configuration=config(1))(device).cpu()
    grouped = I.jit(softmax, backend="bangc", configuration=config(batch))(device).cpu()
    torch.testing.assert_close(grouped, plain, atol=0, rtol=0, equal_nan=True)


def test_no_compact_power_without_explicit_numerical_permission():
    cc, source = specialize("bangc", softmax_exp2, [(8192, 8192)] * 2)
    ieee = source.replace(b"preserve-sign", b"ieee")
    assert ieee != source
    with cc.derive(config(4)) as fixed:
        placed = fixed.compile(ieee, exit="bangc", through="dsa@supplied", text=True)
        assert b"vector<32768xf32>" not in placed
        assert b"row_exp2_ftz(" not in fixed.compile(ieee, exit="bangc")


def test_resumed_power_panel_may_only_update_the_same_row_once():
    cc, source = specialize("bangc", softmax_exp2, [(8192, 8192)] * 2)
    ir = cc.compile(source, exit="bangc", through="bangc@callable", text=True).decode()
    assert re.search(r'"bangc_src.row_exp2_ftz"\((%\w+), %\w+, \1,', ir)
    assert "bangc_src.vec_half_no_neg_zero" in ir
    updates = re.findall(r'"bangc_src.vec_scalar"\(%\w+, (%\w+),',
                         ir.split('"bangc_src.row_exp2_ftz"', 1)[1])
    assert len(updates) == 4
    altered = ir.replace(f", {updates[-1]},", f", {updates[0]},")
    assert altered != ir
    with pytest.raises(CompilationError, match="without negative zero"):
        cc.compile(altered, exit="bangc", after="bangc@callable")


def test_device_bank_rotation_and_in_place_power():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    if not torch.mlu.is_available():
        pytest.skip("requires MLU")
    gen = torch.Generator().manual_seed(937)
    x = torch.randn((1024, 8192), generator=gen).half()
    x[0, 0] = torch.nan
    x[66, 1] = torch.inf
    x[128] = -torch.inf
    x[192, 0] = -0.0
    x[328, 1] = -105.0
    x[1023, 7] = 65504.
    device = x.to("mlu")
    small = I.jit(softmax_exp2, backend="bangc", configuration=config(2))(device).cpu()
    wide = I.jit(softmax_exp2, backend="bangc", configuration=config(4))(device).cpu()
    torch.testing.assert_close(wide, small, atol=0, rtol=0, equal_nan=True)
    torch.testing.assert_close(wide, x.float().softmax(-1).half(),
                               rtol=.002, atol=2**-23, equal_nan=True)
    assert not torch.signbit(wide[wide == 0]).any()
