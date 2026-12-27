"""Native base-two exponentials must repair every subnormal result."""
import json
import math
import struct

import pytest
import intentdsl as I
from compiler_profiles import specialize
from examples import softmax_exp2
from intentdsl.native import CompilationError


@I.kernel
def row_powers(x: I.In[I.f32, ("M", "N")], y: I.Out[I.f32, ("M", "N")]):
    for row in I.parallel(x.dim(0)):
        y[row, :] = I.exp2(x[row, :], approximate=True, flush_to_zero=True)


@I.kernel
def widened_powers(x: I.In[I.f16, ("M", "N")], y: I.Out[I.f32, ("M", "N")]):
    for row in I.parallel(x.dim(0)):
        v = I.cast(x[row, :], I.f32)
        y[row, :] = I.exp2(v, approximate=True, flush_to_zero=True)


@pytest.mark.parametrize("fn", [widened_powers, softmax_exp2])
def test_segmented_exp2_respects_fastmath_and_private_capacity(fn):
    cc, src = specialize("bangc", fn, [(512, 4096)] * 2)
    with cc:
        ir = cc.compile(src, exit="bangc", through="bangc@callable", text=True)
        assert b"exits/bangc::power2-table-ftz" in ir
        emit = json.loads(cc.compile(ir, after="bangc@callable", exit="bangc"))["source"]
        assert "row_exp2_table_ftz(" in emit.split("__mlu_global__")[-1]
        ieee = src.replace(b"preserve-sign", b"ieee")
        assert ieee != src
        assert b"row_exp2_table_ftz" not in cc.compile(ieee, exit="bangc")
        with cc.derive({"exits": {"bangc": {"options": {"nram_bytes": 458752}}}}) as small:
            body = json.loads(small.compile(src, exit="bangc"))["source"].split("__mlu_global__")[-1]
            assert "row_exp2_ftz(" in body and "row_exp2_table_ftz(" not in body
            with pytest.raises(CompilationError, match="NRAM|unavailable"):
                small.compile(ir, after="bangc@callable", exit="bangc")


def test_segmented_exp2_table_matches_shifted_secants():
    cc, src = specialize("bangc", widened_powers, [(128, 8192)] * 2)
    with cc:
        code = json.loads(cc.compile(src, exit="bangc"))["source"]
    bank = code.split("float power2_cells[128] = {")[1].split("};")[0]
    actual = [float(x.strip()[:-1]) for x in bank.split(",") if x.strip()]
    ln2 = math.log(2.)

    def remainder(x):
        return (math.expm1(x * ln2) - x * ln2) / (x * x) if x else ln2 * ln2 / 2

    slopes, offsets = [], []
    for i in range(-32, 32):
        mid = (i + .5) / 64
        low, high = remainder(i / 64), remainder((i + 1) / 64)
        slope = (high - low) * 64
        slopes.append(slope / 512)
        offsets.append(((low + high + 2 * remainder(mid)) / 4 - mid * slope) / 64)
    assert struct.pack("128f", *actual) == struct.pack("128f", *slopes, *offsets)


def test_device_segmented_exp2_cells_and_fallback():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    if not torch.mlu.is_available():
        pytest.skip("requires MLU")
    # Preserve complete all-normal panels before mixing exceptional values.
    half_values = torch.arange(65536, dtype=torch.int32).short().view(torch.float16)
    x = half_values.repeat(16).reshape(128, 8192)
    x[:96] = torch.nan_to_num(x[:96], nan=0.).clamp(-48., 48.)
    x[96, :6] = torch.tensor([-126., -127., -149., 48., 48.03125, -48.03125])
    y = I.jit(widened_powers, backend="bangc")(x.mlu()).cpu()
    ref = torch.where(x < -126., 0., x.double().exp2()).float()
    torch.testing.assert_close(y, ref, rtol=2**-21, atol=0., equal_nan=True)
    assert not y[y == 0].signbit().any()
    # Ordinary lanes must not switch approximations when another lane
    # forces the native exceptional path in the same private strip.
    x[:96, 0] = -torch.inf
    x[:96, 1] = torch.nan
    mixed = I.jit(widened_powers, backend="bangc")(x.mlu()).cpu()
    assert torch.equal(mixed[:96, 2:], y[:96, 2:])
    assert not mixed[:96, 0].count_nonzero()
    assert mixed[:96, 1].isnan().all()


def test_result_screen_does_not_replace_the_ftz_permission():
    opts = dict(calibration="mlu370", clusters=4, cores=4, isa=372,
                nram_bytes=786432, sram_bytes=4194304, wram_bytes=1048576,
                arguments=[dict(shape=[8, 1024], strides=[1024, 1], alias_group=i)
                           for i in range(2)])
    src = I.canonical_ir(row_powers)
    with I.Compiler(configuration={"exits": {"bangc": {"options": opts}}}) as cc:
        code = cc.compile(src, exit="bangc")
        assert b"if (bounded && live == lanes && lanes > 0)" in code
        assert b"__bang_pow2(out, in, lanes)" in code
        assert b"__cn_vector_exp2_f32(lanes, out, in)" in code
        assert b"__bang_count(scratch, lanes)" in code
        assert b"0x7f800000" in code
        ieee = src.replace(b"preserve-sign", b"ieee")
        assert src != ieee
        ir = cc.compile(ieee, exit="bangc", through="bangc@callable", text=True)
        assert b"bangc_src.row_exp2_ftz" not in ir


@pytest.mark.parametrize("width", [1024, 1027, 8192])
def test_device_normal_partial_nan_and_underflow(width):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    if not torch.mlu.is_available():
        pytest.skip("requires MLU")
    x = torch.zeros((32, width))
    x[0, :3] = torch.tensor([-125., -126., 1.])
    x[2, -1] = -127.
    x[4, 0] = -149.
    x[7, 17] = -128.
    x[7, 0] = torch.nan
    x[10, 1] = torch.inf
    x[10, -1] = -torch.inf
    x[12, -2] = -127.
    x[12, -1] = torch.nan
    y = I.jit(row_powers, backend="bangc")(x.mlu()).cpu()
    ref = torch.where(x < -126., 0., x.exp2())
    torch.testing.assert_close(y, ref, rtol=2**-21, atol=0., equal_nan=True)
    assert not y[y == 0].signbit().any()
