from contextlib import contextmanager
from copy import deepcopy
import hashlib
import os
import json
from threading import RLock
from time import perf_counter
import torch
try:
    import triton
except ModuleNotFoundError as exc:
    if exc.name != "triton":
        raise
    raise RuntimeError("Triton backend requires triton; install the Triton package matching your CUDA PyTorch environment.") from exc
from intentdsl.runtime.block.binding.grid import accepts, grid
from intentdsl.runtime.block.binding.scalars import bind_narrow, narrow_slots
from intentdsl.runtime.kir.binding.completion import PreparedLaunch
from intentdsl.runtime.kir.cache.disk import get_autotune, put_autotune
from intentdsl.runtime.triton.cache.source import load_with_path


def _native_image(kernel):
    """Keep a reference to the selected binary without requesting disassembly."""
    assembly = getattr(kernel, "asm", None)
    binary = assembly.get("cubin") if assembly is not None else None
    name = getattr(kernel, "name", None)
    if name and isinstance(binary, bytes) and binary.startswith(b"\x7fELF"):
        return name, binary
    return None


def _launch_resources(kernel, options):
    """Read the code object already loaded for this launch, with no new warmup."""
    metadata = getattr(kernel, "metadata", None)
    # The runtime's n_spills may be derived from the local-memory size.
    # Preserve that raw counter separately from registers or instruction counts.
    fields = {
        "registers_per_thread": getattr(kernel, "n_regs", None),
        "triton_n_spills": getattr(kernel, "n_spills", None),
        "shared_bytes": getattr(metadata, "shared", None),
        "warps": getattr(metadata, "num_warps", None),
        "stages": getattr(metadata, "num_stages", None),
        "ctas": getattr(metadata, "num_ctas", None),
    }
    return {"requested": dict(options),
            "observed": {name: value for name, value in fields.items()
                         if type(value) is int and value >= 0}}


@contextmanager
def _scoped_triton_allocator(device):
    from triton.runtime import _allocation

    token = _allocation._allocator.set(
        lambda size, align, stream: torch.empty(size, dtype=torch.int8, device=device)
    )
    try:
        yield
    finally:
        _allocation._allocator.reset(token)


class Artifact:
    def __init__(self, data):
        if data["version"] != 2:
            raise ValueError("unsupported Intent Triton ABI version")
        self.data = data
        self.kernel, self.source_path = load_with_path(data["source"], data["entry"])
        pre = data.get("pre_stage")
        entries = pre.get("entries", [pre["entry"]]) if pre else ()
        self.pre_kernels = tuple(load_with_path(data["source"], name)[0] for name in entries)
        self.compiled = {}
        self.winners = {}
        self._sha256 = None
        self._dev_arch = {}
        self.lock = RLock()

    def sha256(self):
        if self._sha256 is None:
            raw = getattr(self, "emitted", None)
            if not isinstance(raw, bytes):
                raw = (
                    raw.encode("utf-8")
                    if isinstance(raw, str)
                    else json.dumps(self.data, sort_keys=True).encode("utf-8")
                )
            self._sha256 = hashlib.sha256(raw).hexdigest()
        return self._sha256

    def device_arch(self, device):
        if device not in self._dev_arch:
            p = torch.cuda.get_device_properties(device)
            self._dev_arch[device] = {
                "name": torch.cuda.get_device_name(device),
                "sm": p.major * 10 + p.minor,
                "sm_count": p.multi_processor_count,
            }
        return self._dev_arch[device]

    def accepts(self, shape):
        return accepts(self.data["guard"], shape)

    def bind(self, values, outputs, device, shape, key):
        m, n = shape
        return Prepared(self, values, outputs, device, m, n)


_WS_DTYPES = {"f16": torch.float16, "bf16": torch.bfloat16, "f32": torch.float32,
              "f64": torch.float64, "i32": torch.int32, "i64": torch.int64}


class Prepared(PreparedLaunch):
    def __init__(self, artifact, values, outputs, device, m, n):
        self.narrow = narrow_slots(artifact.data["abi"])
        values = bind_narrow(values, self.narrow)
        self.artifact, self.values, self.outputs = artifact, values, outputs
        self.device, self.m, self.n = device, m, n
        self.pre_stage = artifact.data.get("pre_stage")
        self.workspace_spec = (self.pre_stage["workspace"] if self.pre_stage
                               else artifact.data.get("owner_scratch"))
        self.library_gemm = bool(artifact.data.get("library_gemm"))
        self.host_descriptors = artifact.data.get("host_descriptors")
        direct = artifact.data.get("direct_views") or (
            artifact.data.get("matrix_views") and not artifact.data.get("native_views")
        )
        if self.host_descriptors and (self.workspace_spec or not direct or self.library_gemm):
            raise ValueError("host descriptors require a single direct-view launch")
        self.workspace = None
        self.pre_flat = None
        if self.workspace_spec:
            ws = self.workspace_spec
            self.workspace = torch.empty(
                tuple(ws["shape"]), dtype=_WS_DTYPES[ws["dtype"]], device=device
            )
        if self.pre_stage:
            self.pre_flat = (
                *(values[i] for i in self.pre_stage["arg_slots"]),
                self.workspace,
            )
        self.flat = self.flatten(values)
        if not artifact.accepts((m, n)):
            raise ValueError("width lies outside the compiled shape class")
        self.rows = artifact.data["rows"]
        if not self.rows:
            raise ValueError("no row satisfies the bound width")
        self.launchers = {}
        self.pre_launchers = ()
        self.builds = []
        self.timings = {r["id"]: [] for r in self.rows}
        self.ready = False
        self._compiled_mode = None
        self.row = self.rows[0] if len(self.rows) == 1 else None

    def flatten(self, values, workspace=None):
        ws = self.workspace if workspace is None else workspace
        if self.host_descriptors:
            from triton.tools.tensor_descriptor import TensorDescriptor
            from intentdsl.runtime.kir.binding.torch_views import describe_dtype

            # Rebinding and tuning can substitute output buffers. Build from
            # the actual views supplied for this launch, including offsets.
            args = list(values)
            for binding in self.host_descriptors:
                slot = binding["slot"]
                view = values[slot]
                if (
                    not isinstance(view, torch.Tensor)
                    or describe_dtype(view.dtype) != self.artifact.data["abi"][slot]["dtype"]
                    or list(view.shape) != binding["shape"]
                    or list(view.stride()) != binding["strides"]
                    or view.data_ptr() % 16
                ):
                    raise ValueError(f"view in slot {slot} differs from its Triton descriptor")
                block = list(binding["block_shape"])
                if self.artifact.data.get("paired_warpgroup"):
                    from triton.experimental.gluon.language import NVMMASharedLayout
                    from triton.experimental.gluon.nvidia.hopper import TensorDescriptor as HopperDescriptor

                    if not view.is_contiguous() or view.dtype not in (torch.float16, torch.bfloat16):
                        raise ValueError("paired warp-group panels require contiguous 16-bit inputs")
                    layout = NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16)
                    args[slot] = HopperDescriptor.from_tensor(view.view(-1, view.shape[-1]), block[-2:], layout)
                else:
                    args[slot] = TensorDescriptor.from_tensor(view, block)
            return tuple(args)
        if self.artifact.data.get("matrix_views") or self.artifact.data.get("direct_views"):
            if ws is not None:
                return (*values, ws)
            return tuple(values)
        args = []
        inner_is_list = isinstance(self.artifact.data["domain"]["inner"], list)
        for value in values:
            args.append(value)
            if isinstance(value, torch.Tensor):
                if inner_is_list:
                    if value.ndim > 1:
                        args.extend(value.shape)
                elif value.ndim > 2:
                    args.extend(value.shape[:-1])
                args.extend(value.stride())
        return (*args, self.m, self.n)

    def _compile_key(self):
        return (
            self.device,
            self.m,
            self.n,
            tuple(
                (a.dtype, tuple(a.stride()), a.data_ptr() % 16 == 0)
                if isinstance(a, torch.Tensor)
                else (type(a), a if isinstance(a, int) else None)
                for a in (self.values if self.host_descriptors else self.flat)
            ),
        )

    def compile(self, *, only_row_id=None, require_row=False):
        if getattr(self, "_forced", False):
            if only_row_id is not None and only_row_id != self.row["id"]:
                raise ValueError("a bound call cannot change its selected launch")
            only_row_id = self.row["id"]
        first = only_row_id is None and os.environ.get("INTENT_AUTOTUNE") == "0"
        mode = "first" if first else only_row_id
        if self.ready and (self._compiled_mode in (None, mode) or only_row_id in self.launchers):
            return
        base_key = self._compile_key()
        full_key = (base_key, None)
        req_key = (base_key, mode)
        with self.artifact.lock:
            cached = self.artifact.compiled.get(full_key) or self.artifact.compiled.get(req_key)
        if cached is not None:
            self.rows, self.launchers, self.builds, self.pre_launchers, mode = cached
            if len(self.rows) == 1:
                self.row = self.rows[0]
            self._compiled_mode = mode
            self.ready = True
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Cannot compile an IntentDSL Triton kernel during CUDA Graph capture; "
                "call prepare() or warmup() before capture"
            )
        with torch.cuda.device(self.device), _scoped_triton_allocator(self.device), self.artifact.lock:
            cached = self.artifact.compiled.get(full_key) or self.artifact.compiled.get(req_key)
            if cached is not None:
                self.rows, self.launchers, self.builds, self.pre_launchers, mode = cached
                if len(self.rows) == 1:
                    self.row = self.rows[0]
                self._compiled_mode = mode
                self.ready = True
                return
            builds = [b for b in self.builds if str(b["id"]).startswith("pre_stage")]
            launchers = {}
            pre_launchers = self.pre_launchers
            if self.pre_stage is not None and not pre_launchers:
                pg = tuple(self.pre_stage["grid"])
                stages = []
                for index, kernel in enumerate(self.artifact.pre_kernels):
                    pre_start = perf_counter()
                    pre_native = kernel.warmup(
                        *self.pre_flat,
                        ROWS=self.pre_stage["rows"],
                        WIDTH=self.pre_stage["width"],
                        grid=pg,
                        enable_fp_fusion=self.pre_stage.get("enable_fp_fusion", False),
                        **self.pre_stage["native"],
                    )
                    stages.append(pre_native[pg])
                    builds.append(
                        {
                            "id": "pre_stage" if not index else f"pre_stage_{index}",
                            "milliseconds": (perf_counter() - pre_start) * 1000,
                            "_image": _native_image(pre_native),
                            "resources": _launch_resources(pre_native, self.pre_stage["native"]),
                        }
                    )
                pre_launchers = tuple(stages)
            all_rows = self.artifact.data["rows"]
            if self.library_gemm:
                entry = (list(all_rows), dict(launchers), list(builds), pre_launchers, None)
                self.artifact.compiled[full_key] = entry
                self.rows, self.launchers, self.builds, self.pre_launchers, self._compiled_mode = entry
                if len(self.rows) == 1:
                    self.row = self.rows[0]
                self.ready = True
                return
            target_rows = (
                [r for r in all_rows if r["id"] == only_row_id]
                if only_row_id is not None
                else all_rows
            )
            failures = {}
            valid_rows = []
            for r in target_rows:
                start = perf_counter()
                try:
                    g = grid(self.artifact.data["grid"], (self.m, self.n), r)
                    native = self.artifact.kernel.warmup(
                        *self.flat,
                        ROWS=r["rows"],
                        WIDTH=r["width"],
                        grid=g,
                        enable_fp_fusion=self.artifact.data.get("enable_fp_fusion", False),
                        **r["native"],
                    )
                    launchers[r["id"]] = native[g]
                except triton.runtime.errors.OutOfResources as exc:
                    failures[r["id"]] = str(exc)
                    builds.append({
                        "id": r["id"],
                        "milliseconds": (perf_counter() - start) * 1000,
                        "resources": {"requested": dict(r["native"]), "observed": {},
                                      "rejected": "out_of_resources"},
                    })
                    continue
                builds.append(
                    {
                        "id": r["id"],
                        "milliseconds": (perf_counter() - start) * 1000,
                        "_image": _native_image(native),
                        "resources": _launch_resources(native, r["native"]),
                    }
                )
                valid_rows.append(r)
                if first:
                    break
            if not valid_rows:
                if only_row_id is not None and not require_row:
                    # Fallback to full candidate set if persisted row exceeded resources
                    return self.compile(only_row_id=None)
                raise RuntimeError(f"Triton native compilation failed: {failures}")
            entry = (
                list(valid_rows if only_row_id is None else all_rows),
                dict(launchers),
                list(builds),
                pre_launchers,
                mode,
            )
            self.artifact.compiled[req_key] = entry
            self.rows, self.launchers, self.builds, self.pre_launchers, self._compiled_mode = entry
            if len(self.rows) == 1:
                self.row = self.rows[0]
        self.ready = True

    def native_images(self):
        """Yield only successfully prepared device images, without compiling or launching."""
        for build in self.builds:
            image = build.get("_image")
            if image:
                yield build["id"], dict(build["resources"]["requested"]), *image

    def compilation_report(self):
        self.compile(only_row_id=None)
        report = {"candidate_count": len(self.rows), "rows": []}
        for build in self.builds:
            key = "rejected" if "rejected" in build.get("resources", {}) else "rows"
            report.setdefault(key, []).append(deepcopy(
                {k: v for k, v in build.items() if k != "_image"}))
        return report

    def _invoke(self, row, args, workspace=None):
        ws = self.workspace if workspace is None else workspace
        if self.pre_stage is not None:
            pre_args = (
                *(args[i] for i in self.pre_stage["arg_slots"]),
                ws,
            )
            for launcher in self.pre_launchers:
                launcher(*pre_args, self.pre_stage["rows"], self.pre_stage["width"])
        if self.library_gemm:
            torch.matmul(
                args[self.pre_stage["lhs_slot"]],
                ws,
                out=args[self.pre_stage["out_slot"]],
            )
            return
        self.launchers[row["id"]](*args, row["rows"], row["width"])

    def launch_bound(self, values):
        values = bind_narrow(values, self.narrow)
        with torch.cuda.device(self.device), _scoped_triton_allocator(self.device):
            if not all(grid(self.artifact.data["grid"], (self.m, self.n), self.row)):
                return
            ws = None
            if self.workspace_spec is not None:
                ws_spec = self.workspace_spec
                ws = torch.empty(
                    tuple(ws_spec["shape"]),
                    dtype=_WS_DTYPES[ws_spec["dtype"]],
                    device=self.device,
                )
            flat = self.flatten(values, workspace=ws)
            self._invoke(self.row, flat, workspace=ws)
            stream = torch.cuda.current_stream(self.device)
            for value in values:
                if isinstance(value, torch.Tensor):
                    value.record_stream(stream)
            if ws is not None:
                ws.record_stream(stream)

    def _autotune_payload(self):
        return {
            "schema": 1,
            "exit": "triton",
            "artifact_sha256": self.artifact.sha256(),
            "device_arch": self.artifact.device_arch(self.device),
            "layout_guard": [
                self.m,
                self.n,
                [
                    [str(v.dtype), list(v.stride()), (v.data_ptr() & 15) == 0]
                    for v in self.values
                    if isinstance(v, torch.Tensor)
                ],
            ],
        }

    def enqueue(self):
        with torch.cuda.device(self.device), _scoped_triton_allocator(self.device):
            if self.row is None and os.environ.get("INTENT_AUTOTUNE") == "0":
                self.compile()
                # A native resource limit can filter the first emitted row.
                self.row = next(r for r in self.rows if self.library_gemm or r["id"] in self.launchers)
            if self.row is not None:
                self.compile(only_row_id=self.row["id"])
            else:
                key = (
                    self.device,
                    self.m,
                    self.n,
                    tuple(
                        (v.dtype, tuple(v.stride()), (v.data_ptr() & 15) == 0)
                        for v in self.values
                        if isinstance(v, torch.Tensor)
                    ),
                )
                with self.artifact.lock:
                    mem_hit = self.artifact.winners.get(key)
                if mem_hit is not None:
                    best, times = mem_hit
                    self.compile(only_row_id=best["id"])
                    self.row, self.timings = best, times
                else:
                    payload = self._autotune_payload()
                    disk_hit = get_autotune(payload)
                    if disk_hit is not None:
                        winner_id, times = disk_hit
                        self.compile(only_row_id=winner_id)
                        best = next(
                            (r for r in self.artifact.data["rows"] if r["id"] == winner_id),
                            None,
                        )
                        if best is not None and (
                            winner_id in self.launchers or self.library_gemm
                        ):
                            with self.artifact.lock:
                                self.artifact.winners[key] = (best, times)
                            self.row, self.timings = best, times
                    if self.row is None:
                        if torch.cuda.is_current_stream_capturing():
                            raise RuntimeError(
                                "Cannot autotune an IntentDSL Triton kernel during CUDA Graph capture; "
                                "call warmup() before capture"
                            )
                        self.compile(only_row_id=None)
                        if not all(grid(self.artifact.data["grid"], (self.m, self.n), self.rows[0])):
                            return
                        with self.artifact.lock:
                            if key not in self.artifact.winners:
                                from intentdsl.runtime.kir.binding.trials import (
                                    TrialBindings,
                                    cuda_event_trials,
                                    cuda_trials,
                                )
                                from statistics import median

                                shadow = TrialBindings(self.values, self.artifact.data["abi"])
                                trial = self.flatten(shadow.values)
                                stream = torch.cuda.current_stream(self.device)
                                times = {}
                                for r in self.rows:

                                    def invoke():
                                        self._invoke(r, trial)

                                    if shadow.restores:
                                        times[r["id"]] = cuda_trials(shadow, stream, invoke)
                                    else:
                                        times[r["id"]] = cuda_event_trials(stream, invoke)
                                best = min(self.rows, key=lambda r: median(times[r["id"]]))
                                self.artifact.winners[key] = (best, times)
                                put_autotune(payload, best["id"], times)
                            self.row, self.timings = self.artifact.winners[key]
            if not all(grid(self.artifact.data["grid"], (self.m, self.n), self.row)):
                return
            self._invoke(self.row, self.flat)
            stream = torch.cuda.current_stream(self.device)
            for value in self.values:
                if isinstance(value, torch.Tensor):
                    value.record_stream(stream)
            if self.workspace is not None:
                self.workspace.record_stream(stream)

    def sequence_launch(self):
        row = self.row
        if row is None or self.library_gemm:
            return None
        if not all(grid(self.artifact.data["grid"], (self.m, self.n), row)):
            return None
        if self.workspace is not None:
            # The producer or the ordered owner initializes its private
            # allocation on every replay.
            def launch_pair(stream):
                self.workspace.record_stream(stream)
                self._invoke(row, self.flat)

            return launch_pair
        launch = self.launchers[row["id"]]
        args = (*self.flat, row["rows"], row["width"])
        return lambda stream: launch(*args)

    def sequence_replay(self, launches, tensors):
        device = self.device

        def replay():
            with torch.cuda.device(device), _scoped_triton_allocator(device):
                stream = torch.cuda.current_stream(device)
                try:
                    for launch in launches:
                        launch(stream)
                finally:
                    for tensor in tensors:
                        tensor.record_stream(stream)

        return replay

    def bind_row(self, row_id):
        from copy import copy

        self.compile(only_row_id=row_id, require_row=True)
        if not self.library_gemm and row_id not in self.launchers:
            raise RuntimeError(f"Triton launch {row_id} is unavailable")
        row = copy(self)
        row._forced = True
        row.row = next((r for r in self.artifact.data["rows"] if r["id"] == row_id), None)
        if row.row is None:
            raise ValueError("unknown Triton row")
        return row

    def tuning_report(self):
        from intentdsl.runtime.kir.binding.selection import selection

        report = selection(
            self, self.row["id"] if self.row else None, self.timings
        )
        report["native_resources"] = [
            {"row_id": build["id"], **deepcopy(build["resources"])}
            for build in self.builds if "resources" in build
        ]
        return report

    def result(self):
        return self.outputs[0] if len(self.outputs) == 1 else tuple(self.outputs)
