"""The public queue and its split device parameters must preserve every bit."""
import json

import pytest

import intentdsl as I
from compiler_profiles import specialize
from intentdsl.native import CompilationError


@I.kernel
def copy_integers(x: I.In[I.i32, ("N",)], a: I.i8, b: I.i64, c: I.index,
                  octets: I.Out[I.i8, ("N",)], words: I.Out[I.i64, ("N",)],
                  sizes: I.Out[I.i64, ("N",)]):
    for i in I.parallel(x.dim(0)):
        octets[i] = a
        words[i] = b
        sizes[i] = I.cast(c, I.i64)


@I.kernel
def copy_with_sentinel(x: I.In[I.i64, ("N",)], y: I.Out[I.i64, ("N",)],
                       empty: I.Out[I.i64, ("N",)]):
    for i in I.parallel(x.dim(0)):
        y[i] = x[i]
        empty[i] = I.cast(-1, I.i64)


@I.kernel
def copy_double(x: I.In[I.i32, ("N",)], a: I.f64, y: I.Out[I.f64, ("N",)]):
    for i in I.parallel(x.dim(0)):
        y[i] = a


def test_binary64_does_not_fall_through_to_float_in_device_declarations():
    cc, src = specialize("bangc", copy_double, [(19,), None, (19,)])
    with cc, pytest.raises(CompilationError, match="binary64 queue arguments"):
        cc.compile(src, exit="bangc")


def test_wide_operands_use_two_device_words_each():
    cc, src = specialize("bangc", copy_integers, [(19,), None, None, None, (19,), (19,), (19,)])
    with cc:
        p = json.loads(cc.compile(src, exit="bangc"))
    assert [slot["dtype"] for slot in p["abi"][1:4]] == ["i8", "i64", "index"]
    device = next(line for line in p["source"].splitlines() if "__mlu_global__ void tile" in line)
    for n in ("v2", "v3"):
        assert f"unsigned {n}_lo, unsigned {n}_hi" in device


def test_device_rebind_signed_and_high_words():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    if not torch.mlu.is_available():
        pytest.skip("MLU required")
    x = torch.zeros(19, dtype=torch.int32, device="mlu")
    op = I.jit(copy_integers, backend="bangc")
    for args in ((-127, -(1 << 60) + 7, (1 << 59) + 13),
                 (127, (1 << 58) + 9, (1 << 50) + 3)):
        for _ in range(2):
            for data, expected in zip(op.run(x, *args), args, strict=True):
                assert torch.equal(data.cpu(), torch.full((19,), expected, dtype=data.dtype))


def test_read_and_write_both_words_of_external_values_and_constants():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    if not torch.mlu.is_available():
        pytest.skip("MLU required")
    x = torch.tensor([0, -1, 1 << 60, -(1 << 62), (1 << 63) - 1, -(1 << 63)])
    data, empty = I.jit(copy_with_sentinel, backend="bangc").run(x.to("mlu"))
    assert torch.equal(data.cpu(), x)
    assert torch.equal(empty.cpu(), torch.full_like(x, -1))
