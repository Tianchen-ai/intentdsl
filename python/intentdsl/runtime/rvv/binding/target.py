"""Bind the RISC-V vector target to the calling thread's CPU affinity."""

from functools import lru_cache
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile

from intentdsl.runtime.cpu.binding.profile import cpu_records, machine_profile
from intentdsl.runtime.cpu.launch.completion import submit
from ..launch.native import Artifact


@lru_cache(maxsize=16)
def discover(scope, cc):
    if platform.machine().lower() != "riscv64":
        raise RuntimeError("RVV native execution requires a RISC-V vector CPU")
    compiler = shutil.which(cc)
    if not compiler:
        raise RuntimeError(f"RVV C compiler not found: {cc}")
    records = cpu_records(scope)
    extensions = [
        set(records.get(cpu, {}).get("isa", "").lower().split("_")[1:])
        for cpu in scope
    ]
    common = frozenset.intersection(*(frozenset(x) for x in extensions))
    march = "rv64gcv" + "".join("_" + ext for ext in
                               ("zfh", "zvfh", "zba", "zbb", "zbs") if ext in common)
    flags = (f"-march={march}", "-mabi=lp64d")
    # A subprocess also isolates a missing or OS-disabled vector extension.
    # Check every eligible CPU, including heterogeneous affinity masks.
    text = """#define _GNU_SOURCE
#include <sched.h>
#include <stdlib.h>
#include <riscv_vector.h>
#include <stdio.h>
int main(int argc, char **argv) {
    if (argc != 2) return 1;
    int cpu = atoi(argv[1]);
    if (cpu < 0 || cpu >= CPU_SETSIZE) return 1;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(cpu, &mask);
    if (sched_setaffinity(0, sizeof(mask), &mask)) return 2;
    printf("%zu", (size_t)(8 * __riscv_vsetvlmax_e8m1()));
    return 0;
}
"""
    widths = set()
    with tempfile.TemporaryDirectory(prefix="intent-rvv-") as tmp:
        exe = Path(tmp) / "probe"
        subprocess.run([compiler, *flags, "-x", "c", "-", "-o", exe],
                       input=text, text=True, check=True)
        for cpu in scope:
            proc = subprocess.run([exe, str(cpu)], capture_output=True, text=True)
            if proc.returncode or not proc.stdout.isdecimal():
                raise RuntimeError(f"RVV vector-length probe failed on CPU {cpu}")
            widths.add(int(proc.stdout))
    if len(widths) != 1 or not widths <= {128, 256, 512, 1024}:
        raise RuntimeError(f"RVV requires a homogeneous supported VLEN, got {sorted(widths)}")
    version = subprocess.check_output([compiler, "--version"], text=True).splitlines()[0]
    bits = widths.pop()
    # Give the downstream vectorizer the same lower bound as the packet
    # planner. The generic V target alone only guarantees 128 bits.
    if bits > 128:
        flags = (f"-march={march}_zvl{bits}b", "-mabi=lp64d")
    return compiler, version, flags, bits, common


class Target:
    submit = staticmethod(submit)

    def profile(self, device, buffers):
        if str(device) != "cpu":
            raise ValueError("RVV backend requires CPU views")
        scope = tuple(sorted(os.sched_getaffinity(0)))
        workers = min(len(scope), int(os.environ.get("INTENT_CPU_THREADS", len(scope))))
        if workers < 1:
            raise ValueError("worker budget must be positive")
        return scope, workers

    def options(self, key):
        scope, self.workers = key
        cc = os.environ.get("INTENT_RVV_CC", "cc")
        compiler, version, flags, bits, isa = discover(scope, cc)
        self.info = (compiler, version, flags, bits)
        profile = dict(machine_profile(scope, self.workers, bits, "riscv64", isa))
        profile.update(vector_registers=32, max_lmul_eighths=64,
                       private_stack_bytes=65536, features=sorted(isa | {"v"}),
                       zvfbfmin="zvfbfmin" in isa)
        return profile

    def toolchain_provenance(self):
        compiler, version, flags, bits = self.info
        return {"backend": "rvv", "target": "riscv64", "compiler": Path(compiler).name,
                "version": version, "flags": flags, "vlen_bits": bits}

    def materialize(self, data):
        return Artifact(data, self.info, self.workers)
