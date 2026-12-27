"""Report toolchain availability and optional library probes for the loaded compiler."""
from __future__ import annotations

import importlib.util
import os
import platform
import shutil


def run_doctor(*, backend=None, library=None):
    from . import Compiler, __version__

    compiler = Compiler(library)
    targets = compiler.describe()["exits"]
    if backend is not None and backend not in targets:
        raise ValueError(f"unknown backend: {backend}")
    out = {}
    for name in ([backend] if backend else targets):
        programs, packages = {
            "triton": ([], ["torch", "triton"]),
            "cutile": ([], ["torch", "cuda.tile"]),
            "mojo": ([os.environ.get("INTENT_MOJO", "mojo"), "gcc"], []),
            "rvv": ([os.environ.get("INTENT_RVV_CC", "cc")], []),
            "bangc": ([os.environ.get("INTENT_BANGC_CNCC", "cncc")], ["torch_mlu"]),
        }[name]
        missing = [prog for prog in programs if not shutil.which(prog)]
        if name == "rvv" and platform.machine().lower() != "riscv64":
            missing.append("RISC-V vector CPU")
        for pkg in packages:
            try:
                installed = importlib.util.find_spec(pkg)
            except ImportError:
                installed = None
            if installed is None:
                missing.append(pkg)
        out[name] = {"device_kind": targets[name]["device_kind"],
                     "toolchain_found": not missing, "missing": missing,
                     "dependencies": compiler.library.probe_dependencies(name)}
    return {"ready_backends": [name for name, info in out.items() if info["toolchain_found"]],
            "version": __version__, "backends": out}
