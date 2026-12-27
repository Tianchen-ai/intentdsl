"""Shared RISC-V target facts and native-only execution requirements."""

import os
import platform
import shutil

import pytest


def rvv_machine():
    return platform.machine().lower() == "riscv64"


def require_rvv():
    if not rvv_machine():
        pytest.skip("requires native RISC-V vector hardware")
    from intentdsl.runtime.rvv.binding.target import discover
    return discover(tuple(sorted(os.sched_getaffinity(0))), os.getenv("INTENT_RVV_CC", "cc"))


def require_backend(backend):
    if backend == "rvv":
        return require_rvv()
    if backend == "mojo":
        binary = shutil.which(os.getenv("INTENT_MOJO", "mojo"))
        if not binary:
            pytest.skip("requires the Mojo compiler for native execution")
        return binary
    return pytest.importorskip({"triton": "triton", "cutile": "cuda.tile"}[backend])


def vector_options(**kwargs):
    return dict(dict(arch="riscv64", vector_bits=256, vector_registers=32,
                     max_lmul_eighths=64, workers=1, calibration="k1",
                     features=["v", "zfh", "zvfh"]), **kwargs)
