"""Public author API. Kernel bodies are captured, never executed as Python."""

from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
import json
import os

from .completion import Completion
from .signature import DType, valid_denormal_mode
from .source import Source, diagnose


from .native import Compiler, CompilationError
from ._version import __version__

BUILD_ID = __version__


class _Direction:
    def __class_getitem__(cls, item):
        return cls, item


class In(_Direction):
    pass


class Out(_Direction):
    pass


class InOut(_Direction):
    pass


class Constexpr(_Direction):
    pass


bf16 = "bf16"
i8 = "i8"
u8 = "u8"
f8e4m3fn = "f8e4m3fn"
i32 = "i32"
i64 = "i64"
u64 = "u64"
f16 = "f16"
f32 = "f32"

from .unified.surface import NAMES as _AUTHOR_NAMES
from .unified.frontend import Helper, captures


def __getattr__(name):
    if name in _AUTHOR_NAMES:
        return _AUTHOR_NAMES[name]
    raise AttributeError(name)


def fn(function):
    return Helper(function)


def canonical_ir(definition, *args, dimensions=None, **constexpr):
    """Return kernel IR bytes or the ordered tuple of kernel modules for a bound program.

    A kernel accepts dimension, dtype and batch bindings, for example
    dimensions={"T": "f16", "*B": (2, 3), "N": 7}. With no bindings,
    inspection uses each declared dtype default and one axis for a named batch
    group. An anonymous leading ellipsis (...) has zero axes in unbound IR.
    Kernels also accept constexpr keywords. A program
    accepts its usual call arguments and specializes its members from view metadata.
    Pass each module to Compiler.compile(through="kir@canonical").
    """
    from .unified.frontend import Lower
    from .composition import Program
    if isinstance(definition,Program):
        if dimensions is not None:
            raise TypeError("program dimensions come from the bound input views")
        from .unified.program import member_ir
        return member_ir(definition,args,constexpr)
    if args:
        raise TypeError("kernel specialization takes keyword dimensions and constexpr arguments")
    origin = getattr(definition, "origin", None) or Source.string(definition.source.decode())
    node, = origin.parse(definition.source).body
    with diagnose(origin.at(node, node.name)):
        return Lower(node, getattr(definition, "symbols", ()), constexpr,
                     dict(getattr(definition, "defaults", ())), dimensions, origin).compile()


_DEFAULT_JITS = {}


def _cached_jit(definition, *, backend=None, **kwargs):
    resolved = backend or "triton"
    if not kwargs:
        key = (definition, resolved)
        cached = _DEFAULT_JITS.get(key)
        base, _ = _compiler_installation(library_path())
        if cached is not None and cached.compiler.library is base.library:
            return cached
        created = jit(definition, backend=resolved)
        _DEFAULT_JITS[key] = created
        return created
    return jit(definition, backend=resolved, **kwargs)


@dataclass(frozen=True)
class Definition:
    name: str
    source: bytes
    symbols: tuple = ()
    defaults: tuple = ()
    origin: Source = None

    def jit(self, backend=None, **kwargs):
        return _cached_jit(self, backend=backend, **kwargs)

    def prepare(self, *args, backend=None, outputs=None, **kwargs):
        ker = self.jit(backend or _default_backend_for_args(args, kwargs))
        return ker.prepare(*args, outputs=outputs, **kwargs)

    def warmup(self, *args, backend=None, outputs=None, **kwargs):
        ker = self.jit(backend or _default_backend_for_args(args, kwargs))
        return ker.warmup(*args, outputs=outputs, **kwargs)

    def register_autograd(self, backward, *, backend=None, setup_context=None):
        return self.jit(backend or "triton").register_autograd(
            backward, setup_context=setup_context
        )

    def __call__(self, *args, outputs=None, backend=None, **kwargs):
        ker = self.jit(backend or _default_backend_for_args(args, kwargs))
        return ker(*args, outputs=outputs, **kwargs)


_FPMATH_MODES = ("strict", "relaxed", "bf16", "fast")


def kernel(fn=None, *, fast_math=False, denormal_fp_math="ieee", dtype_defaults=None):
    if type(fast_math) is not bool:
        raise ValueError("fast_math must be a boolean")
    if not valid_denormal_mode(denormal_fp_math):
        raise ValueError(f"unsupported denormal_fp_math: {denormal_fp_math}")

    def wrap(f):
        import inspect
        origin, text = Source.capture(f)
        source = text.encode()
        defaults = tuple((k,p.default) for k,p in inspect.signature(f).parameters.items()
                         if p.default is not inspect.Parameter.empty)
        return Definition(f.__name__, source, captures(f,source), defaults, origin)

    return wrap if fn is None else wrap(fn)

def program(fn):
    """Capture the author's ordered host operations without running their Python."""
    from .composition import capture_program

    return capture_program(fn)


def library_path(library=None):
    """Resolve the installed or bundled libintentdsl.so path."""
    import os
    import sys
    from pathlib import Path

    if library:
        return Path(library).resolve(strict=True)
    env = os.environ.get("INTENTDSL_LIBRARY", "").strip()
    if env:
        return Path(env).resolve(strict=True)
    pkg_dir = Path(__file__).resolve().parent
    candidates = [
        pkg_dir / "libintentdsl.so",
        pkg_dir.parents[1] / "build" / "libintentdsl.so",
        Path(sys.prefix) / "lib" / "libintentdsl.so",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve(strict=True)
    raise FileNotFoundError(
        "libintentdsl.so not found in installed package or sys.prefix; "
        "reinstall intentdsl wheel or set INTENTDSL_LIBRARY"
    )


def layout(*, library=None, configuration=None):
    """Inspect the native targets, lowering phases and available optimizations."""

    with Compiler(library_path(library), configuration) as compiler:
        return compiler.describe()


def exits(*, library=None, configuration=None):
    """Return the product's declared exits keyed by exit name, including device_kind."""
    return dict(layout(library=library, configuration=configuration)["exits"])


def doctor(*, backend=None, library=None):
    """Probe the installed compiler, external toolchains, optional libraries, and devices."""
    from .diagnostics import run_doctor

    return run_doctor(backend=backend, library=library)


def _library_identity(path):
    stat = path.stat()
    return (str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)


def _compiler_installation(path, configuration=None):
    # Product-owned target modules cache discovery of the selected native SDK.
    # A caller may switch SDKs between JITs in the same process.
    sdk_paths = tuple(os.environ.get(name) for name in (
        "PATH", "LD_LIBRARY_PATH", "INTENT_MOJO", "ONEDNN_ROOT", "DNNL_ROOT",
        "CMAKE_PREFIX_PATH", "INTENT_ONEDNN_LIB",
        "NEUWARE_HOME", "INTENT_BANGC_CNCC",
        "CUDA_HOME", "CUDACXX", "TRITON_PTXAS_PATH", "TRITON_PTXAS_BLACKWELL_PATH",
    ))
    return _load_compiler(_library_identity(path), json.dumps(configuration, sort_keys=True), sdk_paths)


@lru_cache(maxsize=8)
def _load_compiler(identity, configuration_json, sdk_paths):
    """Load the native library once per build and toolchain environment."""

    base = Compiler(identity[0], json.loads(configuration_json))
    desc = base.describe()
    base.configuration = desc["configuration"]
    return base, frozenset(desc["exits"])


def jit(
    definition,
    *,
    backend,
    library=None,
    configuration=None,
    tuning=None,
    program_fusion=True,
    fpmath_mode=None,
    float32_matmul_precision=None,
    fast_math=False,
    denormal_fp_math=None,
):
    """Bind a kernel or program to an installed compiler and backend.

    By default, at most four complete configurations are tried. For one
    kernel, tuning={"budget": 4} caps the number of structure/launch pairs.
    With several calls or a fill, it caps whole program plans (one pair per
    call, in execution order, without a separate search in each call).
    Use {"fixed": {...}} to replay a pair, {"fixed": [...]} for a plan,
    {"candidates": [...]} for an explicit list or False for model only.
    "launch" retains the launch-only policy on a chosen structure.
    Set program_fusion=False to keep all reductions in their original call.
    INTENT_AUTOTUNE=0 disables timing trials.
    INTENT_ALWAYS_COMPILE=1 bypasses persistent artifact reuse.
    """
    from .compiler import Kernel

    if fpmath_mode is not None and fpmath_mode not in _FPMATH_MODES:
        raise ValueError(f"unsupported fpmath_mode: {fpmath_mode}")
    if type(fast_math) is not bool:
        raise ValueError("fast_math must be a boolean")
    if denormal_fp_math is not None and not valid_denormal_mode(denormal_fp_math):
        raise ValueError(f"unsupported denormal_fp_math: {denormal_fp_math}")
    math_options = {}
    if fpmath_mode is not None:
        math_options["fpmath_mode"] = fpmath_mode
    if fast_math:
        math_options["fast_math"] = True
    if float32_matmul_precision is not None:
        if float32_matmul_precision not in ("highest", "high"):
            raise ValueError("float32_matmul_precision must be highest or high")
        math_options["float32_matmul_precision"] = float32_matmul_precision
    if denormal_fp_math is not None:
        math_options["denormal_fp_math"] = denormal_fp_math
    base, exits = _compiler_installation(library_path(library), configuration)
    if backend not in exits:
        raise ValueError(f"unknown exit: {backend}")
    compiler = base.derive({})
    compiler.configuration = base.configuration
    compiler.installation_identity = base.installation_identity
    from .composition import Program, ProgramKernel
    if type(program_fusion) is not bool:
        raise TypeError("program_fusion expects a boolean")
    if isinstance(definition, Program):
        return ProgramKernel(compiler, definition, backend, math_options=math_options, tuning=tuning,
                             program_fusion=program_fusion)
    return Kernel(compiler, definition, backend, math_options=math_options, tuning=tuning,
                  program_fusion=program_fusion)


def _default_backend_for_args(args, kwargs):

    for v in (*args, *kwargs.values()):
        if isinstance(v, (int, float, bool)) or v is None:
            continue
        dev = getattr(v, "device", None)
        dev_type = getattr(dev, "type", str(dev) if dev is not None else "cpu")
        if dev_type == "cuda":
            return "triton"
        if dev_type == "mlu":
            return "bangc"
        if dev_type == "cpu":
            return "mojo"
    return "mojo"


def _is_bound(target):
    # Inspect the descriptor first. Calling it requests PyTorch integration.
    return hasattr(type(target), "torch_op") or hasattr(target, "torch_op")


def prepare(target, *args, backend=None, outputs=None, **kwargs):
    """Prepare a compiled kernel or program call without mutating inputs."""
    if _is_bound(target):
        if outputs is not None:
            return target.prepare(*args, outputs=outputs, **kwargs)
        return target.prepare(*args, **kwargs)
    resolved_backend = backend or _default_backend_for_args(args, kwargs)
    compiled = _cached_jit(target, backend=resolved_backend)
    if outputs is not None:
        return compiled.prepare(*args, outputs=outputs, **kwargs)
    return compiled.prepare(*args, **kwargs)


def warmup(target, *args, backend=None, outputs=None, **kwargs):
    """Compile, autotune, and warm device caches for a kernel or program."""
    if _is_bound(target):
        if outputs is not None:
            return target.warmup(*args, outputs=outputs, **kwargs)
        return target.warmup(*args, **kwargs)
    resolved_backend = backend or _default_backend_for_args(args, kwargs)
    compiled = _cached_jit(target, backend=resolved_backend)
    if outputs is not None:
        return compiled.warmup(*args, outputs=outputs, **kwargs)
    return compiled.warmup(*args, **kwargs)


def register_autograd(target, backward, *, backend=None, setup_context=None):
    """Pair a forward IntentDSL kernel/program with an author-written backward."""
    if _is_bound(target):
        return target.register_autograd(backward, setup_context=setup_context)
    compiled = _cached_jit(target, backend=backend or "triton")
    return compiled.register_autograd(backward, setup_context=setup_context)
