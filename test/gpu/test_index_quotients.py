"""Fixed-divisor address arithmetic preserves the IR's signedness and rounding."""

import json

import intentdsl as I
import pytest

from compiler_profiles import profile, specialize
from examples import attention


@I.kernel
def index_op(x: I.In[I.i32, ("N",)], out: I.Out[I.i32, ("N",)],
             op: I.Constexpr[I.index], divisor: I.Constexpr[I.index]):
    v = x[:]
    k = I.i32(divisor)
    if op == 0:
        r = v // k
    elif op == 1:
        r = v % k
    elif op == 2:
        r = I.ceildiv(v, k)
    elif op == 3:
        r = I.bitcast(I.bitcast(v, I.u32) // I.bitcast(k, I.u32), I.i32)
    else:
        r = I.bitcast(I.bitcast(v, I.u32) % I.bitcast(k, I.u32), I.i32)
    out[:] = r


@I.kernel
def signed_index64(x: I.In[I.i64, ("N",)], out: I.Out[I.i64, ("N",)],
                   op: I.Constexpr[I.index], divisor: I.Constexpr[I.index]):
    v = x[:]
    k = I.i64(divisor)
    if op == 0:
        r = v // k
    elif op == 1:
        r = v % k
    else:
        r = I.ceildiv(v, k)
    out[:] = r


def test_grouped_causal_indices_do_not_expand_scalar_division():
    q, k = (2, 8, 512, 64), (2, 2, 512, 64)
    cc, _ = specialize("cutile", attention, [q, k, k, q, None])
    ir = I.canonical_ir(attention, dimensions={"Element": "bf16", "*B": (2,), "HQ": 8,
                                               "HK": 2, "Q": 512, "K": 512, "D": 64, "DV": 64})
    with cc.derive(profile("cutile")) as compiler:
        src = json.loads(compiler.compile_runtime(ir, exit="cutile")[0])["source"]
    assert "ct.mma(" in src and ">>" in src
    assert "//" not in src and "%" not in src


@pytest.mark.parametrize("op", range(5))
def test_constant_vector_quotient_keeps_a_general_path_for_other_divisors(op):
    # An unaligned outer length has an independent bounds remainder.
    cc, _ = specialize("cutile", index_op, [(512,), (512,)])
    with cc.derive(profile("cutile")) as compiler:
        def lower(k):
            ir = I.canonical_ir(index_op, op=op, divisor=k)
            return json.loads(compiler.compile_runtime(ir, exit="cutile")[0])["source"]
        folded, general = lower(8), lower(7)
    assert "//" not in folded and "%" not in folded
    assert "//" in general or "%" in general


@pytest.mark.parametrize("k", [1, 8, 7])
def test_constant_vector_quotients_match_signed_and_unsigned_extrema(k):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile")
    data = [-(1 << 31), -(1 << 31) + 1, -81, -9, -8, -7, -1, 0, 1, 7, 8, 9, (1 << 31) - 1]
    x = torch.tensor((data * 40)[:513], dtype=torch.int32, device="cuda")
    wide = x.long()
    u = wide & 0xffffffff
    # KIR rem follows the truncating quotient even when floor differs.
    expected = [wide // k, torch.fmod(wide, k), -((-wide) // k), u // k, u % k]
    fn = I.jit(index_op, backend="cutile")
    for op, ref in enumerate(expected):
        out = torch.full_like(x, -77)
        fn(x, out, op, k)
        torch.testing.assert_close(out, ref.int(), rtol=0, atol=0)


@pytest.mark.parametrize("k", [8, -8, 1 << 34])
def test_wide_floor_ceiling_and_signed_remainder_match_python_integer_oracles(k):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile")
    values = [-(1 << 63), -(1 << 63) + 1, -(1 << 34) - 1, -9, -8, -1,
              0, 1, 7, 8, 9, 1 << 34, (1 << 63) - 1] * 11
    x = torch.tensor(values, dtype=torch.int64, device="cuda")
    fn = I.jit(signed_index64, backend="cutile")
    for op, oracle in enumerate((lambda a: a // k,
                                 lambda a: (abs(a) % abs(k)) * (-1 if a < 0 else 1),
                                 lambda a: -((-a) // k))):
        out = torch.full_like(x, 71)
        fn(x, out, op, k)
        expected = torch.tensor([oracle(a) for a in values], dtype=torch.int64)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@I.kernel
def selected_coordinate(x: I.In[I.i32, ("N",)], quotient: I.Out[I.i64, ("N",)],
                        residue: I.Out[I.i64, ("N",)], bound: I.Constexpr[I.index],
                        divisor: I.Constexpr[I.index]):
    for i in I.parallel(x.dim(0)):
        flag = x[i]
        v = I.select(flag < I.i32(0), I.i64(bound),
                     I.select(flag == I.i32(0), I.i64(0), I.i64(31)))
        quotient[i] = v // I.i64(divisor)
        residue[i] = v % I.i64(divisor)


@pytest.mark.parametrize("bound,divisor,reduced", [
    (36, 3, True), (53, 7, True), (31, 97, True), (32767, 9, True),
    (65537, 9, False),
    (-1, 7, False), ((1 << 31) - 1, 3, False), (1 << 34, 7, False),
])
def test_exact_division_requires_all_alternatives_and_product_to_fit(bound, divisor, reduced):
    cc, _ = specialize("cutile", selected_coordinate, [(512,)] * 3)
    with cc:
        src = I.canonical_ir(selected_coordinate, bound=bound, divisor=divisor)
        code = json.loads(cc.compile(src, exit="cutile"))["source"]
    # The index projection itself uses 32-bit coordinates.
    assert ("ct.uint64" not in code) == reduced


@pytest.mark.parametrize("bound,divisor", [
    (36, 3), (53, 7), (31, 97), (32767, 9), (65537, 9), (-1, 7), ((1 << 31) - 1, 3), (1 << 34, 7),
])
def test_selected_division_and_remainder_on_tail(bound, divisor):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile")
    x = torch.tensor(([-1, 0, 1] * 174)[:521], dtype=torch.int32, device="cuda")
    expected = torch.tensor(([bound, 0, 31] * 174)[:521], dtype=torch.int64)
    fn = I.jit(selected_coordinate, backend="cutile")
    q, r = fn.run(x, bound, divisor)
    assert torch.equal(q.cpu(), expected // divisor)
    assert torch.equal(r.cpu(), torch.fmod(expected, divisor))
