"""Native host wrappers and Python frames must agree on every scalar slot."""
import ctypes as ct
import json
import math
import os
import shutil

import numpy as np
import pytest

import intentdsl as I
from compiler_profiles import specialize
from intentdsl.runtime.cpu.binding.frame import frame
from rvv_support import require_rvv


@I.kernel
def mixed(x: I.In[I.i64, ("N",)], bias: I.i64, gain: I.f64, start: I.index,
          shifted: I.Out[I.i64, ("N",)], scaled: I.Out[I.f64, ("N",)]):
    for i in I.parallel(x.dim(0)):
        shifted[i] = x[i] + bias + I.cast(start, I.i64)
        scaled[i] = I.cast(x[i], I.f64) * gain


@I.kernel
def narrow(x: I.In[I.f32, ("N",)], a: I.f16, b: I.bf16,
           half: I.Out[I.f32, ("N",)], brain: I.Out[I.f32, ("N",)]):
    for i in I.parallel(x.dim(0)):
        half[i] = I.cast(a, I.f32)
        brain[i] = I.cast(b, I.f32)


def require(target):
    if target == "rvv":
        require_rvv()
    elif not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")


@pytest.mark.parametrize("target", ["mojo", "rvv"])
@pytest.mark.parametrize("fn, types", [
    (mixed, ["int64_t", "double", "int64_t"]),
    (narrow, ["uint16_t", "uint16_t"]),
])
def test_entry_scalar_declarations(target, fn, types):
    cc, src = specialize(target, fn, [(19,), *([None] * len(types)), (19,), (19,)])
    with cc:
        blob = json.loads(cc.compile(src, exit=target))
    entry = next(row for row in blob["host"].splitlines() if "intent_entry(" in row)
    params = entry.split("(", 1)[1].split(")", 1)[0].split(",")
    assert [p.split()[0] for p in params[2:2 + len(types)]] == types
    if fn is narrow:
        if target == "rvv":
            assert "__builtin_memcpy" in blob["host"] and "_bits" in blob["host"]
        else:
            assert "bitcast[DType.bfloat16]" in blob["source"]
            assert "bitcast[DType.float16]" in blob["source"]


@pytest.mark.parametrize("target", ["mojo", "rvv"])
def test_native_mixed_width_and_replay(target):
    require(target)
    x = np.arange(19, dtype=np.int64)
    op = I.jit(mixed, backend=target)
    for data in (x, x + 3):
        args = (data, -(1 << 46) + 17, 1. + 2. ** -37, (1 << 34) + 3)
        shifted, scaled = op.run(*args)
        np.testing.assert_array_equal(shifted, data + args[1] + args[3])
        np.testing.assert_array_equal(scaled, data * args[2])
    assert len(op._fast_table) == 1


@pytest.mark.parametrize("target", ["mojo", "rvv"])
def test_native_half_transport_including_zero_sign(target):
    require(target)
    op = I.jit(narrow, backend=target)
    x = np.zeros(19, np.float32)
    for a, b, expected in [(1.25, -1.25, -1.25), (-.25, 1.00390625, 1.),
                           (0., 0., 0.), (-0., -0., -0.)]:
        half, brain = op.run(x, a, b)
        for result, value in ((half, a), (brain, expected)):
            np.testing.assert_array_equal(result.view("u4"), np.full_like(x, value).view("u4"))


@pytest.mark.parametrize("dtype,kind,number", [
    ("i8", ct.c_int8, -127), ("u8", ct.c_uint8, 255),
    ("i16", ct.c_int16, -32000), ("u16", ct.c_uint16, 65535),
    ("i32", ct.c_int32, -1), ("u32", ct.c_uint32, 2**32 - 1),
    ("i64", ct.c_int64, -2**51), ("index", ct.c_int64, 2**42),
    ("u64", ct.c_uint64, 2**64 - 1), ("bool", ct.c_int32, True),
    ("f32", ct.c_float, -0.5), ("f64", ct.c_double, 1. + 2. ** -39),
])
def test_bound_and_rebound_slots(dtype, kind, number):
    saved = frame((number,), [{"direction": "Scalar", "dtype": dtype}], ())
    slot, = saved.slots
    assert type(slot) is kind and slot.value == number
    fresh, = saved.rebind((0,), saved.slots)
    assert type(fresh) is kind and fresh.value == 0 and slot.value == number


@pytest.mark.parametrize("dtype,value,bits", [
    ("f16", -0., 0x8000), ("f16", 65520., 0x7c00), ("f16", 2. ** -24, 1),
    ("bf16", -0., 0x8000), ("bf16", float("-inf"), 0xff80),
    ("bf16", 2. ** -133, 1), ("bf16", 2. ** -134, 0),
    ("bf16", 1. + 2. ** -8, 0x3f80),
    ("bf16", math.nextafter(1. + 2. ** -8, 2.), 0x3f81),
    ("bf16", float("nan"), 0x7fc0),
])
def test_replay_encodes_instead_of_casting_values_to_uint16(dtype, value, bits):
    saved = frame((1.,), [{"direction": "Scalar", "dtype": dtype}], ())
    fresh, = saved.rebind((value,), saved.slots)
    assert type(fresh) is ct.c_uint16 and fresh.value == bits


def test_unsupported_scalar_is_not_passed_as_a_float():
    with pytest.raises(ValueError, match="unsupported native CPU scalar"):
        frame((1.,), [{"direction": "Scalar", "dtype": "f8e5m2"}], ())


def test_scoped_replay_owns_fresh_slots_and_propagates_native_status():
    from types import SimpleNamespace
    from intentdsl.runtime.cpu.binding.frame import HostVariants
    saved = frame((9,), [{"direction": "Scalar", "dtype": "i32"}], ())
    seen = []
    def check(status, slots):
        seen.append((status, slots))
    selected = SimpleNamespace(arguments=saved.slots, function=lambda arg: arg.value, check_status=check)
    bound = SimpleNamespace(bound=saved, scope=(2, 5), artifact=SimpleNamespace(workers=2),
                            selected=selected)
    assert HostVariants._replay_for_scope(bound, ((2, 4), "2")) is None
    assert HostVariants._replay_for_scope(bound, ((2, 5), "1")) is None
    execute = HostVariants._replay_for_scope(bound, ((2, 5), None))
    execute((13,))
    execute((21,))
    assert [(code, slots[0].value) for code, slots in seen] == [(13, 13), (21, 21)]
    assert seen[0][1] is not seen[1][1] and saved.slots[0].value == 9
