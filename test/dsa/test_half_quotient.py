"""A quotient visible only through RN32 followed by RN16."""
import json
import re

import numpy as np
import pytest

import intentdsl as I
from compiler_profiles import specialize
from examples import softmax
from intentdsl.native import CompilationError


@I.kernel
def relative_scale(x: I.In[I.f16, ("M", "N")], y: I.Out[I.f16, ("M", "N")]):
    v = I.cast(x[..., :], I.f32)
    scale = I.reduce(v, axis=-1, combine=I.max_num, init=I.neg_inf(I.f32))
    y[..., :] = I.cast(v / scale[..., None], I.f16)


@I.kernel
def use_quotient(x: I.In[I.f16, ("M", "N")], y: I.Out[I.f16, ("M", "N")]):
    v = I.cast(x[..., :], I.f32)
    scale = I.reduce(v, axis=-1, combine=I.max_num, init=I.neg_inf(I.f32))
    y[..., :] = I.cast((v / scale[..., None]) * I.cast(0.25, I.f32), I.f16)


@pytest.mark.parametrize("bias_center", [False, True])
def test_center_residual_at_half_midpoints_and_divisor_carries(bias_center):
    # Include the first subnormal, transition to normal and last finite value.
    half = np.arange(0x7c00, dtype=np.uint16).view(np.float16).astype(np.float32)
    mid = (half + np.append(half[1:], np.float32(65536))) * np.float32(.5)
    mask = np.uint32(0xfffff000)
    for upper in (0, 0x3fe000, 0x7fe000):
        for lower in (0, 1, 2, 4095, 4096, 4097, 8190, 8191):
            divisor = np.uint32(0x3f800000 + upper + lower)
            d = divisor.view(np.float32)
            y = np.float32(1) / d
            bias = 4 if lower & 4096 else -4
            adjusted = np.uint32(int(y.view(np.uint32)) + bias).view(np.float32)
            a = ((mid*d).view(np.uint32)[:, None] +
                 np.arange(-2, 3, dtype=np.int32).astype(np.uint32)).view(np.float32)
            a[::2] *= -1
            if bias_center:
                rounded = a * (y * np.float32(1 + 2**-13))
                center = (rounded.view(np.uint32) & mask).view(np.float32)
            else:
                center = (((a*y).view(np.uint32) + np.uint32(2048)) & mask).view(np.float32)
            high = ((divisor + np.uint32(2048)) & mask).view(np.float32)
            residual = (center*high - a) + center*(d - high)
            np.testing.assert_array_equal(residual, center.astype(np.float64)*d - a)
            result = center - residual*adjusted
            with np.errstate(over="ignore"):
                np.testing.assert_array_equal(result.astype(np.float16).view(np.uint16),
                                              (a/d).astype(np.float16).view(np.uint16))


def test_biased_centers_cover_both_sides_of_a_power_of_two():
    # The spacing below a binade boundary is half the spacing above it.
    offsets = np.arange(-8192, 8193, dtype=np.int32)
    for power in (-24, -10, 0, 12, 23):
        for significand in (0x000001, 0x3fffff, 0x400001, 0x7fffff):
            bits = np.uint32(((127 + power) << 23) + significand)
            d = bits.view(np.float32)
            y = np.float32(1) / d
            high = ((bits + np.uint32(2048)) & np.uint32(0xfffff000)).view(np.float32)
            adjusted = np.uint32(int(y.view(np.uint32)) + (4 if bits & 4096 else -4)).view(np.float32)
            a = (int(bits) + offsets).astype(np.uint32).view(np.float32)
            a[::2] *= -1
            p = a * (y * np.float32(1 + 2**-13))
            c = (p.view(np.uint32) & np.uint32(0xfffff000)).view(np.float32)
            delta = (c * high - a) + c * (d - high)
            np.testing.assert_array_equal(delta, c.astype(np.float64) * d - a)
            np.testing.assert_array_equal((c - delta * adjusted).astype(np.float16),
                                          (a / d).astype(np.float16))


def cfg(enable):
    return {"exits": {"bangc": {"options": {"half_quotient": enable}}}}


@pytest.mark.parametrize("op", [softmax, relative_scale, use_quotient])
def test_only_an_unobserved_final_division_can_fuse(op):
    cc, root = specialize("bangc", op, [(512, 8192)]*2)
    with cc.derive(cfg(True)) as enabled, cc.derive(cfg(False)) as disabled:
        before = json.loads(disabled.compile(root, exit="bangc"))["source"]
        assert "divide_half_rn(" not in before
        ir = enabled.compile(root, exit="bangc", through="bangc@callable", text=True).decode()
        after = json.loads(enabled.compile(ir, exit="bangc", after="bangc@callable"))["source"]
        body = after.split("__mlu_global__ void tile(")[1]
        if op is use_quotient:
            assert "divide_half_rn(" not in body and "certified_div_rn(" in body
            return
        assert "exits/bangc::ieee-div-half-rn" in ir
        assert "void narrow_half_rn(" in after and "void certified_div_rn(" in after
        assert body.count("divide_half_rn(") >= 1
        # The private input panel cannot double as conversion scratch.
        bad = re.sub(r'("bangc_src.vec_div_half_rn"\(%\w+, )(%\w+)(, %\w+, )%\w+,',
                     r'\1\2\3\2,', ir, count=1)
        assert bad != ir
        with pytest.raises(CompilationError, match="scratch strips"):
            enabled.compile(bad, exit="bangc", after="bangc@callable")
        for helper in ("ieee-half-rn", "ieee-div-rn-vs"):
            missing = "\n".join(line for line in ir.splitlines()
                                if "runtime_source" not in line or helper not in line)
            assert len(missing.splitlines()) + 1 == len(ir.splitlines())
            with pytest.raises(CompilationError, match="preceding runtime source"):
                enabled.compile(missing, exit="bangc", after="bangc@callable")


@pytest.mark.parametrize("op", [softmax, relative_scale])
def test_device_half_publication_matches_the_complete_division(op):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    if not torch.mlu.is_available():
        pytest.skip("requires a physical MLU")
    x = torch.randn((128, 8192), generator=torch.Generator().manual_seed(469)).half()
    x[:8] = torch.arange(65536, dtype=torch.int32).short().view(torch.float16).view(8, 8192)
    x[8] = -0.
    x[9] = 0.
    x[10, 0] = float("nan")
    x[11, ::2] = 2.**-24
    x[12] = -x[12].abs() - 1
    x[13, ::2] = -0.
    x[14, -1] = 65504.
    x[15, 0] = float("inf")
    x[16].fill_(-float("inf"))
    x = x.to("mlu")
    def run(enable):
        return I.jit(op, backend="bangc", configuration=cfg(enable))(x).cpu()
    ref, actual = run(False), run(True)
    torch.testing.assert_close(actual, ref, rtol=0., atol=0., equal_nan=True)
    valid = ~ref.isnan()
    assert torch.equal(actual.view(torch.int16)[valid], ref.view(torch.int16)[valid])
