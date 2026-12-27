"""Compile a generated RVV task together with its typed host entry."""

import ctypes as ct
import os
import subprocess
import threading
from time import perf_counter

from intentdsl.runtime.cpu.binding.frame import HostVariants
from intentdsl.runtime.cpu.cache.files import build_directory


class Artifact:
    status_type = ct.c_int32

    def __init__(self, data, info, workers):
        if (data.get("backend") != "rvv" or data.get("source_language") != "c+rvv"
                or not data.get("rows") or not data.get("source") or not data.get("host")):
            raise ValueError("incomplete RVV native package")
        self.data, self.info, self.workers = data, info, workers
        self.winners = {}
        self.lock = threading.RLock()
        self.compilations = []
        self.library = None

    def accepts(self, shape):
        return True

    def validate(self, scope):
        if tuple(sorted(os.sched_getaffinity(0))) != scope:
            raise ValueError("CPU affinity changed; prepare a new RVV invocation")
        workers = min(len(scope), int(os.environ.get("INTENT_CPU_THREADS", len(scope))))
        if workers != self.workers:
            raise ValueError("CPU worker count changed; prepare a new RVV invocation")

    def bind(self, values, outputs, device, shape, key):
        scope, _ = key
        return HostVariants(self, values, outputs, scope, shape)

    def build(self, path):
        cc, _, flags, _ = self.info
        source = path / "kernel.c"
        source.write_text(self.data["source"] + "\n" + self.data["host"])
        parallel = ["-fopenmp"] if self.workers > 1 else []
        subprocess.run([cc, *flags, "-O3", "-std=gnu11", "-ffp-contract=off",
                        "-fwrapv", "-fno-strict-aliasing", "-fPIC", "-shared",
                        *parallel, str(source), "-Wl,-z,defs", "-lm",
                        "-o", str(path / "host.so")], check=True)

    def function(self):
        with self.lock:
            if self.library is None:
                start = perf_counter()
                path, hit = build_directory("rvv", [self.info, self.workers, self.data], self.build)
                self.library = ct.CDLL(str(path / "host.so"))
                self.compilations.append(dict(id="host", cache_hit=hit,
                    milliseconds=(perf_counter() - start) * 1000, rows=self.data["rows"]))
            return self.library.intent_entry
