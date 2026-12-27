"""The first NaN is an ordered choice, including across SIMD batches."""
import math
import os
import shutil

import numpy as np
import pytest

import intentdsl as I
from intentdsl.native import CompilationError
from examples.quantization.ops import groupwise_e4m3
from rvv_support import require_rvv, vector_options


@I.kernel
def absolute_peak(x: I.In[I.f32, ("M", "N")], out: I.Out[I.f32, ("M",)]):
    for i in I.parallel(x.dim(0)):
        out[i] = I.max(I.abs(x[i, :]), axis=0)


def stages(backend, n, *, row_stride=1, restriction=""):
    shapes = [(33, n), (33, n), (33, math.ceil(n / 128))]
    args = [dict(shape=list(s), strides=[s[1], 1], alias_group=i) for i, s in enumerate(shapes)]
    args[0]["strides"] = [row_stride * n, row_stride]
    machine = (vector_options() if backend == "rvv" else
               dict(vector_bits=512, vector_registers=32, workers=8, calibration="x86"))
    with I.Compiler(configuration={"exits": {backend: {"options": dict(arguments=args + [None], **machine)}}}) as cc:
        owner = cc.compile(I.canonical_ir(groupwise_e4m3), exit=backend, through="cpu@tasked", text=True)
        if restriction:
            if restriction == "kir.strict_numerics":
                owner = owner.replace(b'kir.fp_contract = "on"',
                                      b'kir.fp_contract = "off", kir.strict_numerics')
            else:
                start = owner.index(b"scf.for")
                end = owner.index(b"\n        }", owner.index(b"scf.yield", start)) + len(b"\n        }")
                owner = owner[:end] + b" {" + restriction.encode() + b"}" + owner[end:]
            assert restriction.encode() in owner
        buf = cc.compile(owner, exit=backend, after="cpu@tasked", through="cpu@buffers", text=True)
        ir = cc.compile(buf, exit=backend, after="cpu@buffers", through="cpu@vectorized", text=True)
        cc.compile(ir, exit=backend, after="cpu@vectorized")
        return ir


@pytest.mark.parametrize("backend", ["mojo", "rvv"])
def test_complete_group_has_integer_peak_and_contiguous_store(backend):
    ir = stages(backend, 4096)
    assert b"cpu.magnitude_key" in ir and b"vector.reduction <maxsi>" in ir
    assert b"vector.transfer_write" in ir and b"arith.trunci" in ir
    assert ir.count(b"scf.if") == 1  # only the exceptional reload
    assert b"cpu.magnitude_key" not in stages(backend, 129)
    assert b"cpu.magnitude_key" not in stages(backend, 256, row_stride=2)


@pytest.mark.parametrize("restriction", ["kir.strict_numerics", "kir.sequential_state"])
def test_ordered_or_strict_fold_is_never_replaced(restriction):
    assert b"cpu.magnitude_key" not in stages("mojo", 256, restriction=restriction)


def test_first_nan_select_is_not_a_reorderable_floating_maximum():
    with pytest.raises(CompilationError, match="each fold state must feed only"):
        stages("mojo", 256, restriction="kir.reassociate")


def native(backend):
    if backend == "rvv":
        require_rvv()
    elif not (os.environ.get("INTENT_MOJO") or shutil.which("mojo")):
        pytest.skip("requires Mojo")


@pytest.mark.parametrize("backend", ["mojo", "rvv"])
def test_earliest_payload_wins_independently_of_lane_and_tail(backend):
    native(backend)
    opts = vector_options() if backend == "rvv" else dict(vector_bits=512, workers=1, calibration="x86")
    opts["arguments"] = [dict(shape=[9, 137], strides=[137, 1], alias_group=0),
                         dict(shape=[9], strides=[1], alias_group=1)]
    with I.Compiler(configuration={"exits": {backend: {"options": opts}}}) as cc:
        code = cc.compile(I.canonical_ir(absolute_peak), exit=backend, through="cpu@vectorized", text=True)
        assert b"cpu.magnitude_key" in code and b"vector.reduction <maxsi>" in code
    x = np.full((9, 137), -0., dtype=np.float32)
    x[1, -1] = -np.inf
    x[2, 5] = np.float32(1.25)
    x[3, 32] = -np.finfo(np.float32).max
    x[4, 47] = -np.nextafter(np.float32(0), np.float32(1))
    for row, first, second in ((5, 15, 16), (6, 0, 135), (7, 122, 136), (8, 135, 136)):
        x[row, 0] = np.inf
        x.view(np.uint32)[row, [first, second]] = [0xffc02345, 0x7fc45678]
    out = I.jit(absolute_peak, backend=backend)(x)
    ref = np.abs(x[:5]).max(axis=1)
    np.testing.assert_array_equal(out[:5].view(np.uint32), ref.view(np.uint32))
    np.testing.assert_array_equal(out[5:].view(np.uint32), 0x7fc02345)


@pytest.mark.parametrize("dtype,n,width", [("bfloat16", 256, 128), ("float32", 4096, 4096),
                                            ("float32", 257, 128)])
def test_group_boundary_preserves_rounding_and_scale(dtype, n, width):
    native("mojo")
    torch = pytest.importorskip("torch")
    x = torch.randn((17, n), generator=torch.Generator().manual_seed(61)).to(getattr(torch, dtype))
    x[0] = -0.
    x[1, -1] = 448.
    x[1, :6] = torch.tensor([0., 2.**-10, 2.**-9, 1.0625, -1.1875, -448.])
    peaks = torch.stack([p.abs().float().amax(1) for p in x.split(width, 1)], 1)
    scale = (peaks.clamp_min(1.e-12).double() / 448.).float()
    code, actual = I.jit(groupwise_e4m3, backend="mojo")(x, torch.empty_like(peaks), 1.e-12, width)
    expected = (x.float() / scale.repeat_interleave(width, 1)[:, :n]).clamp(-448., 448.)
    torch.testing.assert_close(actual, scale, rtol=0, atol=0)
    assert torch.equal(code.view(torch.uint8), expected.to(torch.float8_e4m3fn).view(torch.uint8))
