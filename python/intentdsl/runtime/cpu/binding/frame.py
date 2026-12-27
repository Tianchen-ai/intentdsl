"""Stable typed host slots. Keep every referenced allocation alive with the frame."""

import ctypes as ct
import os
from dataclasses import dataclass
from intentdsl.runtime.kir.binding.scalars import bfloat_bits, half_bits
from intentdsl.runtime.kir.binding.views import inspect
from intentdsl.runtime.kir.binding.completion import PreparedLaunch


_SCALARS = {
    "bool": ct.c_int32, "index": ct.c_int64,
    "i8": ct.c_int8, "i16": ct.c_int16, "i32": ct.c_int32, "i64": ct.c_int64,
    "u8": ct.c_uint8, "u16": ct.c_uint16, "u32": ct.c_uint32, "u64": ct.c_uint64,
    "f16": lambda x: ct.c_uint16(half_bits(x)),
    "bf16": lambda x: ct.c_uint16(bfloat_bits(x)),
    "f32": ct.c_float, "f64": ct.c_double,
}


@dataclass
class Frame:
    owners: tuple
    slots: tuple
    shape: tuple
    dynamic: tuple

    def rebind(self, values, arguments):
        # The JIT replay key already checked the complete shape, strides,
        # storage separation and device. Rebuild only the pointer and scalar
        # slots, never mutating the saved binding or sharing a live call frame.
        # Start from the selected row (including its geometry). Each call
        # owns this list even when two invocations share a winning row.
        slots = list(arguments)
        for i, (slot, scalar) in enumerate(self.dynamic):
            value = values[i]
            if scalar is not None:
                slots[slot] = scalar(value)
            elif type(value).__module__ == "torch":
                slots[slot] = ct.c_void_p(value.data_ptr())
            else:
                slots[slot] = ct.c_void_p(inspect(value).address)
        return slots


def frame(values, abi, shape):
    slots = []
    dynamic = []
    for value, arg in zip(values, abi, strict=True):
        if arg["direction"] == "Scalar":
            encode = _SCALARS.get(arg["dtype"])
            if encode is None:
                raise ValueError(f"unsupported native CPU scalar {arg['dtype']}")
            dynamic.append((len(slots), encode))
            slots.append(encode(value))
            continue
        v = inspect(value)
        if str(v.device) != "cpu" or any(s < 0 for s in v.strides):
            raise ValueError(
                "native CPU row ABI requires host memory and representable positive strides"
            )
        dynamic.append((len(slots), None))
        slots.append(ct.c_void_p(v.address))
        if len(v.shape)>2:slots.extend(ct.c_int64(n) for n in v.shape[:-1])
        slots.extend(ct.c_int64(s) for s in v.strides)
    return Frame(tuple(values), tuple(slots), shape, tuple(dynamic))


class NativeBinding:
    def __init__(self, function, frame, extra, validate, status_type):
        self.function = function
        self.owners = frame.owners
        self.arguments = (*frame.slots, *(ct.c_int64(x) for x in extra))
        self.argument_types = tuple(type(x) for x in self.arguments)
        if getattr(self.function, "argtypes", None) != self.argument_types:
            self.function.argtypes = self.argument_types
        if getattr(self.function, "restype", object()) != status_type:
            self.function.restype = status_type
        self.return_type = status_type
        self.geometry_offset = len(frame.slots)
        self.validate = validate

    def complete(self):
        pass

    def launch(self):
        self.validate()
        arguments = self.arguments
        self.check_status(self.function(*arguments), arguments)

    def check_status(self, status, arguments=None):
        if status:
            actual = self.arguments if arguments is None else arguments
            geometry = tuple(x.value for x in actual[self.geometry_offset :])
            raise RuntimeError(
                f"{self.function.__name__} failed with native status {status}, "
                f"shape, grain, columns and workers={geometry}"
            )


class HostVariants(PreparedLaunch):
    """Bind synchronous host entries with distinct parameters to the same author ABI."""

    device = "cpu"

    def __init__(self, artifact, values, outputs, scope, shape):
        self.artifact = artifact
        self.bound = frame(values, artifact.data["abi"], shape)
        self.outputs = tuple(outputs)
        self.scope = scope
        self.timings = {}
        self.winner = None
        self.entries = []
        self.selected = None

    def compile(self):
        if self.entries:
            return
        self.artifact.validate(self.scope)
        fn = self.artifact.function()
        self.entries = self.bind_rows(fn, self.bound)

    def bind_rows(self, fn, bound):
        return [
            NativeBinding(
                fn,
                bound,
                (*bound.shape, r["grain"], r["columns"], self.artifact.workers),
                lambda: self.artifact.validate(self.scope),
                self.artifact.status_type,
            )
            for r in self.artifact.data["rows"]
        ]

    def enqueue(self):
        from time import perf_counter_ns

        self.compile()
        if self.selected is None and (len(self.entries) == 1 or os.environ.get("INTENT_AUTOTUNE") == "0"):
            self.winner,self.selected=0,self.entries[0]
            self.timings={0: []}
        if self.selected is None:
            import hashlib
            import json
            from intentdsl.runtime.kir.cache.disk import get_autotune, put_autotune

            shape = self.bound.shape
            strides_key = tuple(
                x.value for x in self.bound.slots if isinstance(x, ct.c_int64)
            )
            key = (self.scope, shape, strides_key)
            with self.artifact.lock:
                if key not in self.artifact.winners:
                    raw = getattr(self.artifact, "emitted", None)
                    if not isinstance(raw, bytes):
                        raw = (
                            raw.encode("utf-8")
                            if isinstance(raw, str)
                            else json.dumps(self.artifact.data, sort_keys=True).encode("utf-8")
                        )
                    payload = {
                        "schema": 1,
                        "exit": "cpu",
                        "artifact_sha256": hashlib.sha256(raw).hexdigest(),
                        "device_arch": {
                            "scope": list(self.scope),
                            "workers": self.artifact.workers,
                        },
                        "layout_guard": [list(shape), list(strides_key)],
                    }
                    disk_hit = get_autotune(payload)
                    if disk_hit is not None and 0 <= int(disk_hit[0]) < len(self.entries):
                        self.artifact.winners[key] = (int(disk_hit[0]), disk_hit[1])
                    else:
                        from intentdsl.runtime.kir.binding.trials import TrialBindings

                        shadow = TrialBindings(self.bound.owners, self.artifact.data["abi"])
                        trials = self.bind_rows(
                            self.entries[0].function,
                            frame(shadow.values, self.artifact.data["abi"], shape),
                        )
                        timings = []
                        for call in trials:
                            shadow.reset()
                            call.launch()
                            samples = []
                            for _ in range(3):
                                shadow.reset()
                                start = perf_counter_ns()
                                call.launch()
                                samples.append(perf_counter_ns() - start)
                            timings.append([ns / 1000 for ns in samples])
                        winner = min(
                            range(len(timings)), key=lambda i: sorted(timings[i])[1]
                        )
                        tmap = dict(enumerate(timings))
                        self.artifact.winners[key] = (winner, tmap)
                        put_autotune(payload, winner, tmap)
                self.winner, self.timings = self.artifact.winners[key]
                self.selected = self.entries[self.winner]
        self.selected.launch()

    def _replay_for_scope(self, key):
        """Bind a fast entry only to the CPU environment that prepared it.

        The public JIT samples affinity and the raw thread setting on
        every lookup. Reject a stale key if the environment changed
        during compilation. A direct prepared call has no such lookup.
        """
        scope, raw = key
        workers = min(len(scope), int(raw) if raw is not None else len(scope))
        if self.scope != scope or self.artifact.workers != workers:
            return None
        selected = self.selected
        arguments = selected.arguments
        function = selected.function
        rebind = self.bound.rebind

        def replay(values):
            args = rebind(values, arguments)
            status = function(*args)
            if status:
                selected.check_status(status, args)

        return replay

    def launch_bound(self, values):
        sel = self.selected
        sel.validate()
        args = self.bound.rebind(values, sel.arguments)
        sel.check_status(sel.function(*args), args)

    def bind_row(self, row_id):
        """Bind a declared native row to the same complete author invocation."""
        from copy import copy
        self.compile()
        if not 0 <= row_id < len(self.entries):
            raise ValueError("unknown CPU row")
        row=copy(self)
        row._forced = True
        row.selected=row.entries[row_id]
        row.winner=row_id
        return row

    def tuning_report(self):
        from intentdsl.runtime.kir.binding.selection import selection
        self.wait_previous()
        report = selection(self, self.winner, self.timings)
        from copy import deepcopy
        for field in ("member_sweeps", "product_plan"):
            if field in self.artifact.data:
                report[field] = deepcopy(self.artifact.data[field])
        return report

    def compilation_report(self):
        self.compile()
        return {
            "candidate_count": len(self.entries),
            "rows": [{"row": r, "build": "host"} for r in self.artifact.data["rows"]],
            "builds": list(self.artifact.compilations),
            "accounting": "one native module shared by all grain rows",
        }

    def native_call(self):
        self.wait_previous()
        if self.selected is None:
            raise RuntimeError("launch once before requesting the native winner")
        return self.selected

    def result(self):
        self.wait_previous()
        return self.outputs[0] if len(self.outputs) == 1 else self.outputs
