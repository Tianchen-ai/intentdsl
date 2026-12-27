"""A prefix can cross a strip only through the incoming contiguous prefix."""

import ast
import json

import intentdsl as I
import pytest

from examples.indexing.ops import cumsum


@I.kernel
def shifted_scan(values: I.In[I.f32, ("B", "N")], out: I.Out[I.f32, ("B", "N")]):
    for i in I.parallel(values.dim(0)):
        out[i, :] = I.cumsum(values[i, :] + I.f32(0.5), axis=0)


@I.kernel
def reverse_exclusive(values: I.In[I.f32, ("B", "N")], out: I.Out[I.f16, ("B", "N")]):
    for i in I.parallel(values.dim(0)):
        out[i, :] = I.cast(I.cumsum(values[i, :], axis=0, inclusive=False, reverse=True), I.f16)


@I.fn
def first(lhs, rhs):
    return I.where(lhs != I.i32(0), lhs, rhs)


@I.kernel
def first_nonzero(values: I.In[I.i32, ("B", "N")], out: I.Out[I.i32, ("B", "N")]):
    for i in I.parallel(values.dim(0)):
        out[i, :] = I.scan(values[i, :], axis=0, init=I.i32(0), combine=first)


@I.kernel
def dependent(values: I.In[I.f32, ("B", "N")], out: I.Out[I.f32, ("B", "N")]):
    for i in I.parallel(values.dim(0)):
        s = I.f32(0)
        for j in I.ordered(values.dim(1)):
            s = s + values[i, j]
            out[i, j] = s


def lower(target, kernel, *, width=8192, rows=37, strict=False, local=False, bound=False,
          dtype="f32", strides=None, **hints):
    options = dict(sm=90, calibration="sm90", sm_count=132, warp_size=32,
                   index_bits=32, max_threads=1024, registers=65536,
                   shared_per_block=49152, dynamic_shared_per_block=232448)
    options["arguments"] = [
        dict(shape=[rows, width], strides=strides or [width, 1], alias_group=i) for i in range(2)
    ]
    options.update(hints)
    if strict:
        options["fpmath_mode"] = "strict"
    dims = ({"*M": (rows,), "N": width} if bound else {})
    if kernel is cumsum:
        dims["Element"] = dtype
    ir = I.canonical_ir(kernel, dimensions=dims or None)
    if local:
        before, marker, body = ir.partition(b'"kir.scan"')
        changed = body.replace(b'opcode = "add"', b'opcode = "add", fastmath = #arith.fastmath<none>', 1)
        assert changed != body
        ir = before + marker + changed
    with I.Compiler(configuration={"exits": {target: {"options": options}}}) as cc:
        formed = cc.compile(ir, exit=target, through="block@formed", text=True)
        emitted = json.loads(cc.compile(ir, exit=target))["source"]
    return formed, emitted


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("bound,width", [(False, 8192), (True, 8192), (False, 16387)])
def test_contiguous_tiles_carry_last_active_inclusive_sum(target, bound, width):
    ir, code = lower(target, cumsum, width=width, bound=bound)
    assert ir.count(b"scf.for ") == 1 and b"fastmath<reassoc>" in ir
    assert b"kir.permutable_reduction" not in ir and b"kir.reassociate" not in ir
    assert code.count(".cumsum(") == 1
    assert sum(isinstance(n, ast.For) for n in ast.walk(ast.parse(code))) <= 1
    if width > 8192:
        # An arbitrary second FP reduction over the same terms could give
        # a different answer from the prefix used at the previous boundary.
        assert (".gather(" if target == "triton" else ".bitcast(") in code


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_reuse_adjacent_pointwise_input_and_preserve_public_narrowing(target):
    ir, code = lower(target, shifted_scan)
    assert b"fastmath<reassoc>" in ir and ".cumsum(" in code
    ir, code = lower(target, cumsum, dtype="f16", width=16387)
    assert b"arith.extf" in ir and b"arith.truncf" in ir
    assert ir.count(b"scf.for ") == 1 and b"-> (f32)" in ir
    assert ".cumsum(" in code


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("case", ["strict", "local", "reverse", "noncommuting", "ordered"])
def test_source_order_keeps_one_traversal_without_lane_permutation(target, case):
    kernel = {"noncommuting": first_nonzero, "ordered": dependent,
              "reverse": reverse_exclusive}.get(case, cumsum)
    ir, code = lower(target, kernel, width=67, strict=case == "strict", local=case == "local")
    assert ir.count(b"scf.for ") == 1
    assert b"kir.permutable_reduction" not in ir and b"fastmath<reassoc>" not in ir
    assert ".cumsum(" not in code


@pytest.mark.parametrize("width", [4096, 8192, 16384])
def test_complete_member_tiles_keep_native_transfers(width):
    kwargs = dict(width=width, allow_tma=True)
    ir, code = lower("cutile", cumsum, **kwargs)
    original, indexed = lower("cutile", cumsum, contiguous_owner_rows=False, **kwargs)
    assert ir == original
    assert "ct.gather(" in indexed and "ct.scatter(" in indexed
    assert code.count("ct.load(") == code.count("ct.store(") == code.count("ct.cumsum(") == 1
    assert "ct.gather(" not in code and "ct.scatter(" not in code
    assert (" in range(" in code) == (width > 8192)
    if width == 8192:
        assert "ct.sum(" not in code and "shape=(1,8192)" in code
        _, smaller = lower("cutile", cumsum, registers=32768, **kwargs)
        assert " in range(" in smaller and "shape=(1,4096)" in smaller
        # Changing the additive term retains the two ordered strips and
        # the rectangular projection, without widening the live set.
        _, shifted = lower("cutile", shifted_scan, **kwargs)
        assert " in range(" in shifted and "ct.load(" in shifted and "ct.store(" in shifted


@pytest.mark.parametrize("width,strides", [(4097, None), (8192, [1, 37]), (16387, None)])
def test_partial_and_strided_panels_keep_checked_access(width, strides):
    _, code = lower("cutile", cumsum, width=width, allow_tma=True, strides=strides)
    assert "ct.gather(" in code and "ct.scatter(" in code and " in range(" in code


@pytest.mark.parametrize("width", [8192, 16384])
def test_complete_member_tiles_on_device(width):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile")
    x = torch.arange(width, device="cuda").remainder(9).float().sub_(4).repeat(7, 1)
    x[2, width // 2] = torch.inf
    x[3, width // 2 - 1] = -torch.inf
    x[4, width // 2 + 3] = torch.nan
    for kernel in (cumsum, shifted_scan):
        y = torch.full_like(x, torch.nan)
        I.jit(kernel, backend="cutile")(x, y)
        terms = x if kernel is cumsum else x + 0.5
        torch.testing.assert_close(y, terms.cumsum(1), atol=0, rtol=0, equal_nan=True)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_scan_publications_on_device(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile" if target == "cutile" else "triton")
    # Dyadic contributions make every legal tree exact. Publishing half
    # after each prefix must never convert the state to half.
    x = torch.full((7, 16387), 0.125, dtype=torch.float16, device="cuda")
    x[1, 4096] = torch.inf
    x[2, 2047] = -torch.inf
    x[3, -4] = torch.nan
    x[4, 1:9] = -0.0
    y = torch.empty_like(x)
    I.jit(cumsum, backend=target)(x, y)
    torch.testing.assert_close(y, x.float().cumsum(1).half(), atol=0, rtol=0, equal_nan=True)
    short = x[:, :83].float().contiguous()
    z = torch.empty_like(short, dtype=torch.float16)
    I.jit(reverse_exclusive, backend=target)(short, z)
    out = torch.zeros_like(z)
    out[:, :-1] = short[:, 1:].flip(1).cumsum(1).flip(1).half()
    torch.testing.assert_close(z, out, atol=0, rtol=0)
    ids = torch.zeros((7, 67), device="cuda", dtype=torch.int32)
    ids[:, 3::5] = 3
    ids[:, 4::5] = 4
    expected = torch.zeros_like(ids)
    expected[:, 3:] = 3
    got = torch.empty_like(ids)
    I.jit(first_nonzero, backend=target)(ids, got)
    torch.testing.assert_close(got, expected, atol=0, rtol=0)
