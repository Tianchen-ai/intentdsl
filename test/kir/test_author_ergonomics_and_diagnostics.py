"""Public author diagnostics, Python expressions and execution on real strided views."""

import os
import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
from rvv_support import require_rvv
torch = pytest.importorskip("torch")
import intentdsl as I
from intentdsl.native import Compiler
from conftest import resolve_compiler_library
from intentdsl.unified.frontend import root_ir


def check_line(message, function, expression):
    path = Path(__file__)
    lines = path.read_text().splitlines()
    start = next(
        i
        for i, line in enumerate(lines)
        if line.lstrip().startswith(f"def {function}(")
    )
    row = next(i for i in range(start + 1, len(lines)) if expression in lines[i])
    col = lines[row].index(expression)
    assert f"{path}:{row + 1}:{col + 1} in {function}\n" in message
    assert f"    {lines[row]}\n    {' ' * col}^" in message


def test_nested_python_and_native_diagnostics():
    @I.fn
    def broken_operand(x):
        return x + (x, x)

    @I.kernel
    def broken_kernel(x: I.In[I.f32, ("N",)], y: I.Out[I.f32, ("N",)]):
        y[:] = broken_operand(x[:])

    with pytest.raises(ValueError, match="elementwise operands") as error:
        I.canonical_ir(broken_kernel)
    check_line(str(error.value), "broken_operand", "x + (x, x)")
    check_line(str(error.value), "broken_kernel", "broken_operand(x[:])")

    @I.fn
    def bad_root(x):
        return I.sqrt(x)

    @I.kernel
    def integer_sqrt(x: I.In[I.i32, ("N",)], y: I.Out[I.i32, ("N",)]):
        y[:] = bad_root(x[:])

    ir = I.canonical_ir(integer_sqrt)
    assert b"loc(callsite(" in ir
    with (
        Compiler(resolve_compiler_library()) as compiler,
        pytest.raises(ValueError, match="invalid element type") as verifier,
    ):
        compiler.compile(ir, exit="rvv", through="kir@canonical")
    assert str(__file__) in str(verifier.value)
    require_rvv()
    with pytest.raises(ValueError, match="invalid element type") as error:
        I.jit(integer_sqrt, backend="rvv").prepare(torch.ones(7, dtype=torch.int32))
    check_line(str(error.value), "bad_root", "I.sqrt(x)")
    check_line(str(error.value), "integer_sqrt", "bad_root(x[:])")


@I.kernel
def unsupported_sine(x: I.In[I.f64, ("N",)], y: I.Out[I.f64, ("N",)]):
    y[:] = I.sin(x[:])


@I.program
def sine_program(x):
    y = I.output(I.f64, (x.dim(0),))
    unsupported_sine(x, y)
    return y


def test_exit_and_program_locations():
    require_rvv()
    with pytest.raises(ValueError, match="rvv@legal") as error:
        I.jit(sine_program, backend="rvv").prepare(torch.ones(7, dtype=torch.float64))
    check_line(str(error.value), "unsupported_sine", "I.sin(x[:])")
    check_line(str(error.value), "sine_program", "unsupported_sine(x, y)")


def test_readonly_and_raw_source():
    @I.kernel
    def readonly(x: I.In[I.f32, ("N",)]):
        x[:] += 2.0

    with pytest.raises(ValueError, match="read-only I.In view x") as error:
        I.canonical_ir(readonly)
    check_line(str(error.value), "readonly", "x[:] += 2.0")
    source = b'\n@I.kernel\ndef f(x:I.In[I.f32, ("N",)],y:I.Out[I.f32, ("N",)]):\n    y[:] = I.exp(x[:])\n'
    ir = root_ir(source)
    assert b'loc("<string>":4:12)' in ir and b'loc("<string>":3:1)' in ir


def test_cross_file_inline_diagnostic(tmp_path):
    require_rvv()
    path = tmp_path / "math_π.py"
    path.write_text(
        "import intentdsl as I\n@I.fn\ndef checked(x):\n    return I.sqrt(x)\n"
    )
    spec = importlib.util.spec_from_file_location("math_helper", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    checked = mod.checked

    @I.kernel
    def cross_file(x: I.In[I.i32, ("N",)], y: I.Out[I.i32, ("N",)]):
        y[:] = checked(x[:])

    with pytest.raises(ValueError, match="invalid element type") as error:
        I.jit(cross_file, backend="rvv").prepare(torch.ones(7, dtype=torch.int32))
    message = str(error.value)
    assert (
        f"{path}:4:12 in checked\n        return I.sqrt(x)\n               ^" in message
    )
    check_line(message, "cross_file", "checked(x[:])")


def test_chained_comparison_evaluates_middle_once():
    src = b"""@I.kernel
def counted(x: I.InOut[I.i32, ("N",)], y: I.Out[I.bool, (1,)]):
    y[0] = 0 <= I.atomic.rmw(x, I.index(0), I.i32(1), op="add") < x[1]
"""
    ir = root_ir(src)
    assert ir.count(b'"kir.atomic.rmw"') == 1
    assert (
        ir.index(b'"kir.atomic.rmw"')
        < ir.index(b'"scf.if"')
        < ir.index(b'"kir.view_load"')
    )
    with Compiler(resolve_compiler_library()) as compiler:
        compiler.compile(ir, exit="rvv", through="kir@canonical")


@pytest.mark.parametrize(
    ("call", "hint"),
    [
        ("abs(t)", "I.abs"),
        ("min(t, t)", "I.minimum"),
        ("max(t, t)", "I.maximum"),
        ("float(t)", "I.cast"),
        ("int(t)", "I.cast"),
        ("range(0, n=5)", "I.parallel"),
    ],
)
def test_builtin_guidance(call, hint):
    stmt = (
        f"for i in {call}:\n        pass" if call.startswith("range") else f"v = {call}"
    )
    source = f"@I.kernel\ndef f(t: I.index):\n    {stmt}\n"
    with pytest.raises(ValueError) as error:
        root_ir(source.encode())
    assert hint in str(error.value) and "<string>:3:" in str(error.value)
    assert stmt.splitlines()[0] in str(error.value) and "^" in str(error.value)


@I.kernel
def author_forms(x: I.In[I.i32, ("M", "N")], out: I.InOut[I.i32, ("M", "N")]):
    m, n = x.shape
    tmp = I.buffer((n,), dtype=x.dtype, init=I.i32(0))
    for r in I.parallel(m):
        a, (b, (c, d)) = (
            x.shape[-1],
            I.record(zeta=x.ndim, alpha=(len(x.shape), I.i32(3))),
        )
        for i in range(n):
            if 0 <= i < x.dim(-1):
                v = +x[r, i]
                v += d
                v -= 1
                v *= 2
                v //= 2
                v %= 7
                v |= 1
                v &= 3
                v ^= 2
                v <<= 1
                v >>= 1
                tmp[i] += I.where(i < a, v, I.i32(0))
        out[r, :] += x[r, :]
    f = I.f32(4)
    f /= 2.0


def test_python_forms():
    with Compiler(resolve_compiler_library()) as compiler:
        ir = compiler.compile(
            I.canonical_ir(author_forms),
            exit="rvv",
            through="kir@canonical",
            text=True,
        )
    for op in (
        b"kir.forall",
        b"scf.for",
        b"scf.if",
        b"kir.buffer_store",
        b"kir.view_store",
        b'"select"',
    ):
        assert op in ir
    with pytest.raises(ValueError, match=r"\(0 <= t\) & \(t < n\)"):
        root_ir(
            b'@I.kernel\ndef bad(x: I.In[I.i32, ("N",)]):\n    mask = 0 <= x[:] < 5\n'
        )


@I.fn
def polynomial(x):
    return x * x + I.where(x > 0, 0.25 * x, -0.25 * x)


@I.kernel
def transform(x: I.In[I.f32, ("M", "N")], y: I.Out[I.f32, ("M", "N")]):
    dtype = x.dtype
    m, n = x.shape
    if n == 1:
        y[:, :] = +x
    else:
        y[:, :] = I.cast(polynomial(+x), dtype)


@I.kernel
def derivative(
    x: I.In[I.f32, ("M", "N")],
    dy: I.In[I.f32, ("M", "N")],
    dx: I.Out[I.f32, ("M", "N")],
):
    v = x[:, :]
    if x.shape[-1] == 1:
        dx[:, :] = dy[:, :]
    else:
        dx[:, :] = (2.0 * v + I.where(v > 0, I.f32(0.25), I.f32(-0.25))) * dy[:, :]


@pytest.fixture(params=["rvv", "mojo", "triton", "cutile"])
def target(request):
    backend = request.param
    if backend == "rvv":
        require_rvv()
    if backend == "mojo" and not shutil.which(os.environ.get("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    device = "cuda" if backend in ("triton", "cutile") else "cpu"
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA")
        pytest.importorskip("triton" if backend == "triton" else "cuda.tile")
    return backend, device


def test_strides_offsets_tails_and_recompile(target, monkeypatch, tmp_path):
    backend, device = target
    op = I.jit(transform, backend=backend)
    monkeypatch.setenv("INTENT_CACHE_DIR", str(tmp_path))
    for i, n in enumerate((1, 7, 13, 63, 127, 257, 1023)):
        if i % 3 == 0:
            x = torch.randn(n, 3, device=device).T
        elif i % 3 == 1:
            x = torch.randn(3, 2 * n, device=device)[:, ::2]
        else:
            x = torch.randn(6, n + 5, device=device)[3:, 5:]
            assert x.storage_offset() > 0
        backing = torch.full((3, n * 2), -123.0, device=device)
        y = backing[:, 1::2]
        op(x, outputs=y)
        expected = x if n == 1 else x.square() + 0.25 * x.abs()
        torch.testing.assert_close(y, expected)
        assert torch.all(backing[:, ::2] == -123)
    count = op.mlir_compiles
    op(x, outputs=y)
    assert op.mlir_compiles == count
    monkeypatch.setenv("INTENT_ALWAYS_COMPILE", "1")
    op(x, outputs=y)
    assert op.mlir_compiles == count + 1
    torch.testing.assert_close(y, x.square() + 0.25 * x.abs())


def test_fullgraph_dynamic_forward_backward(target):
    backend, device = target
    op = I.jit(transform, backend=backend)
    op.register_autograd(I.jit(derivative, backend=backend))
    torch.compiler.reset()
    compiled = torch.compile(lambda v: op(v).sum(), fullgraph=True, dynamic=True)
    for n in (7, 13, 63, 257):
        x = torch.randn(3, 2 * n, device=device)[:, ::2].requires_grad_()
        loss = compiled(x)
        (grad,) = torch.autograd.grad(loss, x)
        torch.testing.assert_close(loss, (x.square() + 0.25 * x.abs()).sum())
        torch.testing.assert_close(grad, 2 * x + torch.where(x > 0, 0.25, -0.25))


def test_fullgraph_uses_current_author_source(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("triton")
    source = """import torch
import intentdsl as I

@I.fn
def scale(x):
    return x * FACTOR

@I.kernel
def transform(x: I.In[I.f32, ("N",)], y: I.Out[I.f32, ("N",)]):
    y[:] = scale(x[:])

op = I.jit(transform, backend="triton")
compiled = torch.compile(lambda x: op(x).sum(), fullgraph=True, dynamic=True)
x = torch.ones(13, device="cuda")
torch.testing.assert_close(compiled(x), (x * FACTOR).sum())
"""
    script = tmp_path / "author.py"
    env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=str(tmp_path / "inductor"))
    for factor in ("2.0", "3.0"):
        script.write_text(source.replace("FACTOR", factor))
        subprocess.run([sys.executable, str(script)], env=env, check=True)


def test_shape_choice_is_lazy_and_cannot_select_launches_or_inspect_payloads():
    @I.program
    def chunks(x, width: I.Constexpr[I.index] = 8):
        count = I.ceildiv(x.dim(0), width) if width > 0 else x.dim(0)
        result = I.output(x.dtype, (count,))
        I.fill(result, 0)
        return result

    for width, expected in ((0, 13), (4, 4)):
        args = {"x": torch.empty(13), "width": width}
        calls = list(chunks.walk(args, lambda shape, dtype: torch.empty(shape)))
        assert len(calls) == 1 and args["result"].shape == (expected,)

    with pytest.raises(ValueError, match="unsupported host scalar"):
        @I.program
        def invalid(x):
            length = 2 if x.dim(0) > 0 else x[0]
            result = I.output(x.dtype, (length,))
            I.fill(result, 0)
            return result


def test_computed_program_extents_are_pure_and_resolved_per_call():
    @I.program
    def blocks(x, width: I.Constexpr[I.index] = 8):
        I.require(width > 0)
        count = I.ceildiv(x.dim(0), width)
        capacity = count * width
        result = I.output(x.dtype, (count, capacity))
        I.fill(result, 0)
        return result

    for size, width, expected in ((13, 4, (4, 16)), (0, 2, (0, 0)), (129, 8, (17, 136))):
        values = {"x": torch.empty(size), "width": width}
        list(blocks.walk(values, lambda shape, dtype: torch.empty(shape)))
        assert values["result"].shape == expected

    with pytest.raises(ValueError, match="reassign"):
        @I.program
        def invalid(x):
            count = x.dim(0)
            count = count + 1
            return x


def test_closed_math_literals_fold_once_and_reject_runtime_or_foreign_calls():
    import math
    from author_value_cases import fixed_normalization
    ir = I.canonical_ir(fixed_normalization).decode()
    assert repr(math.sqrt(3.0) ** -1) in ir
    assert repr(math.log(2.0 * math.pi)) in ir
    assert 'opcode = "pow"' not in ir and 'opcode = "sqrt"' not in ir

    @I.kernel
    def dynamic(x: I.In[I.f32, (9,)], y: I.Out[I.f32, (9,)]):
        y[:] = I.f32(math.sqrt(x[0])) * x[:]

    @I.kernel
    def invalid(x: I.In[I.f32, (9,)], y: I.Out[I.f32, (9,)]):
        y[:] = x[:] * I.f32(math.sqrt(-2))

    class Other:
        def sqrt(self, x):
            raise AssertionError("foreign call must never execute")

    foreign = Other()

    @I.kernel
    def external(x: I.In[I.f32, (9,)], y: I.Out[I.f32, (9,)]):
        y[:] = x[:] * I.f32(foreign.sqrt(1.0))

    for kernel, reason in ((dynamic, "require constants"), (invalid, "invalid math literal"),
                           (external, "unknown canonical operation")):
        with pytest.raises(ValueError, match=reason):
            I.canonical_ir(kernel)
