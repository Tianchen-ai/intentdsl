"""The scalar argument is rounded to its KIR type before a widening cast."""
import json
import math

import pytest

import intentdsl as I
from compiler_profiles import specialize


@I.kernel
def widen(x: I.In[I.f32, ("N",)], a: I.f16, b: I.bf16,
          half: I.Out[I.f32, ("N",)], brain: I.Out[I.f32, ("N",)]):
    for i in I.parallel(x.dim(0)):
        half[i] = I.cast(a, I.f32)
        brain[i] = I.cast(b, I.f32)


def test_mlu_16_bit_transport():
    cc, src = specialize("bangc", widen, [(19,), None, None, (19,), (19,)])
    with cc:
        p = json.loads(cc.compile(src, exit="bangc"))
    assert [arg["dtype"] for arg in p["abi"][1:3]] == ["f16", "bf16"]
    code = p["source"]
    entry = next(line for line in code.splitlines() if "intent_enqueue(" in line)
    assert "unsigned short v1, unsigned short v2," in entry
    assert "__builtin_memcpy(&v1, &v1_bits" in code and "widen_bf16(v2)" in code


@pytest.mark.parametrize("backend,cast,namespace", [
    ("triton", "tl.cast", "tl"), ("cutile", "ct.astype", "ct"),
])
def test_gpu_widened_slots_recover_declared_type(backend, cast, namespace):
    cc, src = specialize(backend, widen, [(19,), None, None, (19,), (19,)])
    with cc:
        code = json.loads(cc.compile(src, exit=backend))["source"]
    for param, dtype in (("v1", "float16"), ("v2", "bfloat16")):
        assert f"{param} = {cast}({param}_wide,{namespace}.{dtype})" in code


@pytest.mark.parametrize("backend", ["bangc", "triton", "cutile"])
def test_scalar_round_once_and_replay(backend):
    torch = pytest.importorskip("torch")
    if backend == "bangc":
        pytest.importorskip("torch_mlu")
        device = "mlu"
    else:
        device = "cuda"
    if not getattr(torch, device).is_available():
        pytest.skip(f"{device} required")
    x = torch.zeros(19, dtype=torch.float32, device=device)
    op = I.jit(widen, backend=backend)
    h, b = 1. + 2. ** -11, 1. + 2. ** -8
    for a, v, expected in [
        (-1.25, .5, (-1.25, .5)),
        (h, b, (1., 1.)),
        (math.nextafter(h, 2.), math.nextafter(b, 2.), (1. + 2. ** -10, 1. + 2. ** -7)),
        (0., 0., (0., 0.)),
        (-0., 0., (-0., 0.)),
    ]:
        results = op.run(x, a, v)
        for result, value in zip(results, expected, strict=True):
            ref = torch.full((19,), value, dtype=torch.float32)
            assert torch.equal(result.cpu().view(torch.int32), ref.view(torch.int32))
    assert len(op._fast_table) == 4  # positive and negative zero share the replay key
