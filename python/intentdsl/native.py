"""Python bindings for the IntentDSL compiler and its MLIR checkpoints."""
from __future__ import annotations

import ctypes as c
from copy import deepcopy
import hashlib
import importlib
import json
from pathlib import Path


class CompilationError(ValueError):
    """A native diagnostic, including source locations when available."""


def _merge(config, update):
    result = deepcopy(config)
    for key, value in update.items():
        result[key] = (_merge(result.get(key, {}), value)
                       if isinstance(value, dict) else deepcopy(value))
    return result


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def unpack(data):
    """Decode the compiler report and emitted launch bytes."""
    header, payload = data.split(b"\n", 1)
    return json.loads(header), payload


class _Library:
    def __init__(self, path):
        self.path = Path(path).resolve(strict=True)
        self.handle = lib = c.CDLL(str(self.path))
        from . import _library_identity
        self.cache_identity = _library_identity(self.path)
        lib.intent_compile.argtypes = [c.c_char_p, c.c_size_t, c.c_char_p]
        lib.intent_compile.restype = c.c_void_p
        lib.intent_describe.argtypes = []
        lib.intent_describe.restype = c.c_void_p
        lib.intent_report.argtypes = [c.c_void_p]
        lib.intent_report.restype = c.c_char_p
        lib.intent_output.argtypes = [c.c_void_p, c.POINTER(c.c_size_t)]
        lib.intent_output.restype = c.c_void_p
        lib.intent_destroy_result.argtypes = [c.c_void_p]
        lib.intent_destroy_result.restype = None
        _, self.layout = self.read(lib.intent_describe())

    def read(self, result):
        try:
            report = json.loads(self.handle.intent_report(result))
            if "error" in report:
                raise CompilationError(report["error"])
            length = c.c_size_t()
            ptr = self.handle.intent_output(result, c.byref(length))
            return c.string_at(ptr, length.value), report
        finally:
            self.handle.intent_destroy_result(result)

    def probe_dependencies(self, backend):
        probe = self.handle.intent_probe_dependencies
        probe.argtypes = [c.c_char_p]
        probe.restype = c.c_void_p
        _, report = self.read(probe(backend.encode()))
        return report


class Compiler:
    """A configuration for a single native compiler. Derivations share code only."""

    def __init__(self, library=None, configuration=None):
        if not library:
            from . import library_path
            library = library_path()
        self.library = library if isinstance(library, _Library) else _Library(library)
        self.installation_identity = self.library.cache_identity
        self.configuration = _merge(self.library.layout.get("configuration", {}), configuration or {})
        self._explanations = {}

    def describe(self):
        return dict(deepcopy(self.library.layout), configuration=deepcopy(self.configuration))

    def derive(self, overrides):
        return Compiler(self.library, _merge(self.configuration, overrides))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._explanations.clear()

    def runtime(self, component, module):
        if component not in {"kir", "block", "cpu", *self.library.layout["exits"]}:
            raise ValueError(f"unknown runtime component {component}")
        return importlib.import_module(f".runtime.{component}.{module}", __package__)

    def plan_program(self, members, bindings, tile_elements, *, transform=None):
        """Plan shared values within or between already specialized KIR modules."""
        plan = self.library.handle.intent_plan_program
        plan.argtypes = [c.c_char_p]
        plan.restype = c.c_void_p
        request = dict(members=members, bindings=bindings, tile_elements=tile_elements)
        if transform is not None:
            request["plan"] = transform
        _, report = self.library.read(plan(json.dumps(request).encode()))
        return report

    def _compile(self, source, *, exit=None, through=None, after=None, text=True, explain=False):
        data = source.encode() if isinstance(source, str) else bytes(source)
        request = {"configuration": self.configuration, "backend": exit or "",
                   "through": through or "", "after": after or "", "bytecode": not text,
                   "explain": explain}
        encoded = _encode(request)
        lib = self.library
        emitted, report = lib.read(lib.handle.intent_compile(data, len(data), encoded))
        del request["explain"]
        key = {"compiler": lib.cache_identity, "source": hashlib.sha256(data).hexdigest(),
               "request": request}
        report["compilation_id"] = hashlib.sha256(_encode(key)).hexdigest()
        report["exit"] = exit
        return emitted, report

    @staticmethod
    def root_ir(source):
        from .unified.frontend import root_ir
        return root_ir(source)

    def compile(self, source, *, exit=None, through=None, after=None, text=False, explain=False):
        """Emit launch bytes, or MLIR bytecode at a named boundary (text=True for assembly)."""
        result = self._compile(source, exit=exit, through=through, after=after, text=text, explain=explain)
        return result if explain else result[0]

    def compile_runtime(self, source, *, exit, after=None):
        return self._compile(source, exit=exit, after=after)

    def compile_measured(self, source, *, exit, after=None):
        """Emit replayable bytes and a report of lowering and selection decisions."""
        emitted, report = self._compile(source, exit=exit, after=after, explain=True)
        self._explanations[report["compilation_id"]] = report
        header = {k: v for k, v in report.items() if k not in ("ir", "stages", "events", "patterns")}
        return _encode(header) + b"\n" + emitted, report

    def explain(self, compilation_id):
        return self._explanations[compilation_id]

    def doctor(self, backend=None):
        """Return SDK and target availability for this compiler library."""
        from .diagnostics import run_doctor
        return run_doctor(backend=backend, library=self.library)
