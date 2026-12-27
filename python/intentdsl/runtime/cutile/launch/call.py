import hashlib
import os
from importlib.metadata import version
import json
from threading import RLock
import torch
try:
    import cuda.tile as ct
    from cuda.tile.tune import exhaustive_search
except ImportError as exc:
    if exc.name not in ("cuda", "cuda.tile", "cuda.tile.tune"):
        raise
    raise RuntimeError("cuTile backend requires cuda-tile 1.6.x; install it with python -m pip install 'cuda-tile>=1.6,<1.7'.") from exc
from intentdsl.runtime.block.binding.grid import accepts, grid
from intentdsl.runtime.block.binding.scalars import bind_narrow, narrow_slots
from intentdsl.runtime.cutile.cache.source import load
from intentdsl.runtime.cutile.launch.dispatcher import BoundKernel
from intentdsl.runtime.kir.binding.completion import PreparedLaunch
from intentdsl.runtime.kir.cache.disk import get_autotune, put_autotune


class Artifact:
    def __init__(self, data):
        if version("cuda-tile").split(".")[:2] != ["1", "6"]:
            raise RuntimeError("cuTile backend requires SDK 1.6.x; install a matching cuda-tile 1.6 release.")
        if data["version"] not in (1, 2, 3):
            raise ValueError("unsupported cuTile ABI")
        self.data = data
        self.source_hash = hashlib.sha256(data["source"].encode("utf-8")).hexdigest()
        self.function = load(data["source"], data["entry"])._pyfunc
        pre = data.get("pre_stage")
        entries = pre.get("entries", [pre["entry"]]) if pre else ()
        self.pre_functions = tuple(load(data["source"], name)._pyfunc for name in entries)
        self.lock = RLock()
        self.variants = {}
        self.pre_variants = ()
        self.compiled = {}
        self.winners = {}
        self._sha256 = None
        self._dev_arch = {}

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
        return Call(self, values, outputs, device, (m, n))


_WS_DTYPES = {"f16": torch.float16, "bf16": torch.bfloat16, "f32": torch.float32,
              "f64": torch.float64, "i32": torch.int32, "i64": torch.int64}


class Call(PreparedLaunch):
    def __init__(self, artifact, values, outputs, device, shape):
        self.narrow = narrow_slots(artifact.data["abi"])
        values = bind_narrow(values, self.narrow)
        self.artifact, self.values, self.outputs = artifact, tuple(values), outputs
        self.device, self.shape = device, shape
        self.pre_stage = artifact.data.get("pre_stage")
        self.workspace_spec = (self.pre_stage["workspace"] if self.pre_stage
                               else artifact.data.get("owner_scratch"))
        self.library_gemm = bool(artifact.data.get("library_gemm"))
        self.workspace = None
        self.pre_dispatchers = ()
        if self.workspace_spec:
            ws = self.workspace_spec
            self.workspace = torch.empty(
                tuple(ws["shape"]), dtype=_WS_DTYPES[ws["dtype"]], device=device
            )
        self.candidates = {}
        self.compilation = []
        self.compiles_before_launch = 0
        self._compiled_mode = "uncompiled"
        self.selected = None
        self.failures = {}
        self.timings = {}
        self.native_values = self._views(self.values)

    def _views(self, values):
        if not self.artifact.data.get("native_views"):
            return values
        result = list(values)
        for slot, shape in self.artifact.data["native_views"].items():
            result[int(slot)] = result[int(slot)].view(tuple(shape))
        return tuple(result)

    def pre_args(self, values, workspace=None):
        ws = self.workspace if workspace is None else workspace
        return (
            *(values[i] for i in self.pre_stage["arg_slots"]),
            ws,
            self.pre_stage["rows"],
            self.pre_stage["width"],
        )

    def args(self, row, values, workspace=None):
        ws = self.workspace if workspace is None else workspace
        if self.artifact.data.get("matrix_views") or self.artifact.data.get("direct_views"):
            values = self.native_values if values is self.values else self._views(values)
            if ws is not None:
                return (*values, ws, row["rows"], row["width"])
            return (*values, row["rows"], row["width"])
        slot = self.artifact.data.get("outer_shape_slot", -1)
        outer = values[slot].shape[:-1] if slot >= 0 else ()
        columns = ((-(-self.shape[1] // row["width"])),) if self.artifact.data.get("column_tiles_parameter") else ()
        return (*values, *outer, *columns, row["rows"], row["width"])

    def grid(self, row):
        return grid(self.artifact.data["grid"], self.shape, row)

    def _compile_key(self):
        base = self.args(self.artifact.data["rows"][0], self.values)[:-2]
        sptrs = [
            a.untyped_storage().data_ptr()
            for a in base
            if isinstance(a, torch.Tensor)
        ]
        shared = len(set(sptrs)) != len(sptrs)
        seen = {}
        items = []
        for a in base:
            if isinstance(a, torch.Tensor):
                alias = None
                if shared:
                    sp = a.untyped_storage().data_ptr()
                    alias = (seen.setdefault(sp, len(seen)), a.storage_offset())
                items.append(
                    (
                        a.dtype,
                        tuple(a.shape),
                        tuple(a.stride()),
                        a.data_ptr() % 16 == 0,
                        alias,
                    )
                )
            else:
                items.append((type(a), a if isinstance(a, (int, bool)) else None))
        return (self.device, self.shape, tuple(items))

    def compile(self, *, only_row_id=None, require_row=False):
        if getattr(self, "_forced", False):
            if only_row_id is not None and only_row_id != self.selected[0]["id"]:
                raise ValueError("a bound call cannot change its selected launch")
            only_row_id = self.selected[0]["id"]
        first = only_row_id is None and os.environ.get("INTENT_AUTOTUNE") == "0"
        mode = "first" if first else only_row_id
        if self.candidates and (self._compiled_mode in (None, mode) or only_row_id in self.candidates):
            return
        a = self.artifact
        base_key = self._compile_key()
        full_key = (base_key, None)
        req_key = (base_key, mode)
        with a.lock:
            cached = a.compiled.get(full_key) or a.compiled.get(req_key)
            if cached is not None:
                self.candidates, comp, self.failures, self.pre_dispatchers, mode = cached
                self._compiled_mode = mode
                self.compilation = [
                    dict(c, compiler_ms=0.0, dispatcher_hit=True) for c in comp
                ]
                self.compiles_before_launch = sum(
                    d.compiles for _, d in self.candidates.values() if d is not None
                ) + (sum(v.compiles for v in self.pre_dispatchers))
                return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Cannot compile an IntentDSL cuTile kernel during CUDA Graph capture; "
                "call prepare() or warmup() before capture"
            )
        with torch.cuda.device(self.device), a.lock:
            cached = a.compiled.get(full_key) or a.compiled.get(req_key)
            if cached is not None:
                self.candidates, comp, self.failures, self.pre_dispatchers, mode = cached
                self._compiled_mode = mode
                self.compilation = [
                    dict(c, compiler_ms=0.0, dispatcher_hit=True) for c in comp
                ]
                self.compiles_before_launch = sum(
                    d.compiles for _, d in self.candidates.values() if d is not None
                ) + (sum(v.compiles for v in self.pre_dispatchers))
                return
            arch = torch.cuda.get_device_capability(self.device)
            candidates = {}
            compilation = []
            failures = {}
            if not a.pre_variants and a.pre_functions:
                a.pre_variants = tuple(
                    BoundKernel(fn, hints=self.pre_stage["native"], arch=arch,
                                source_hash=a.source_hash)
                    for fn in a.pre_functions
                )
            pre_dispatchers = a.pre_variants
            for index, kernel in enumerate(pre_dispatchers):
                record = kernel.prepare_native(self.pre_args(self.values))
                tag = "pre_stage" if not index else f"pre_stage_{index}"
                compilation.append(dict(row=tag, **record))
            if self.library_gemm:
                for r in a.data["rows"]:
                    candidates[r["id"]] = (r, None)
                self.candidates = candidates
                self.compilation = compilation
                self.failures = failures
                self.pre_dispatchers = pre_dispatchers
                self._compiled_mode = None
                self.compiles_before_launch = (
                    sum(v.compiles for v in pre_dispatchers)
                )
                a.compiled[full_key] = (
                    dict(candidates),
                    list(compilation),
                    dict(failures),
                    pre_dispatchers,
                    None,
                )
                return
            target_rows = (
                [r for r in a.data["rows"] if r["id"] == only_row_id]
                if only_row_id is not None
                else a.data["rows"]
            )
            for r in target_rows:
                rid = r["id"]
                if rid not in a.variants:
                    a.variants[rid] = BoundKernel(
                        a.function,
                        hints=r["native"],
                        arch=arch,
                        source_hash=a.source_hash,
                    )
                dispatcher = a.variants[rid]
                try:
                    record = dispatcher.prepare_native(self.args(r, self.values))
                except Exception as exc:
                    failures[rid] = str(exc)
                    continue
                compilation.append(dict(row=rid, **record))
                candidates[rid] = (r, dispatcher)
                if first:
                    break
            if not candidates:
                if only_row_id is not None and not require_row:
                    return self.compile(only_row_id=None)
                raise RuntimeError(f"cuTile native compilation failed: {failures}")
            self.candidates = candidates
            self.compilation = compilation
            self.failures = failures
            self.pre_dispatchers = pre_dispatchers
            self._compiled_mode = mode
            self.compiles_before_launch = sum(
                d.compiles for _, d in self.candidates.values() if d is not None
            ) + (sum(v.compiles for v in self.pre_dispatchers))
            a.compiled[req_key] = (
                dict(candidates),
                list(compilation),
                dict(failures),
                pre_dispatchers,
                mode,
            )

    def _launch_once(self, stream, row, kernel, values, workspace=None):
        ws = self.workspace if workspace is None else workspace
        for dispatcher in self.pre_dispatchers:
            ct.launch(
                stream,
                tuple(self.pre_stage["grid"]),
                dispatcher,
                self.pre_args(values, workspace=ws),
            )
        if self.library_gemm:
            torch.matmul(
                values[self.pre_stage["lhs_slot"]],
                ws,
                out=values[self.pre_stage["out_slot"]],
            )
            return
        ct.launch(stream, self.grid(row), kernel, self.args(row, values, workspace=ws))

    def _tune_stateless(self, stream, values):
        # The SDK budgets five seconds per configuration but performs at least
        # five repeats after warmup. For a single launch longer than that
        # budget, its measured GPU time is already a complete timing sample.
        short = []
        before = torch.cuda.Event(enable_timing=True)
        after = torch.cuda.Event(enable_timing=True)
        for i, (row, kernel) in self.candidates.items():
            try:
                before.record(stream)
                self._launch_once(stream, row, kernel, values)
                after.record(stream)
                after.synchronize()
                elapsed_ms = before.elapsed_time(after)
            except Exception as exc:
                self.failures[i] = str(exc)
                continue
            if elapsed_ms >= 5000:
                self.timings[i] = [elapsed_ms * 1000]
            else:
                short.append(i)
        if short:
            try:
                result = exhaustive_search(
                    short, stream,
                    lambda i: self.grid(self.candidates[i][0]),
                    lambda i: self.candidates[i][1],
                    lambda i: self.args(self.candidates[i][0], values),
                    quiet=True,
                )
            except ValueError as exc:
                if not self.timings:
                    raise
                self.failures.update((i, str(exc)) for i in short)
            else:
                self.failures.update((i, msg) for i, _, msg in result.failures)
                self.timings.update((m.config, [m.mean_us]) for m in result.successes)
        if not self.timings:
            raise RuntimeError(f"cuTile had no executable tuning candidate: {self.failures}")
        return min(self.timings, key=lambda i: self.timings[i][0])

    def launch_bound(self, values):
        values = bind_narrow(values, self.narrow)
        with torch.cuda.device(self.device):
            r, k = self.selected
            g = self.grid(r)
            if not all(g):
                return
            stream = torch.cuda.current_stream(self.device)
            ws = None
            if self.workspace_spec is not None:
                ws_spec = self.workspace_spec
                ws = torch.empty(
                    tuple(ws_spec["shape"]),
                    dtype=_WS_DTYPES[ws_spec["dtype"]],
                    device=self.device,
                )
            self._launch_once(stream, r, k, values, workspace=ws)
            for v in values:
                if isinstance(v, torch.Tensor):
                    v.record_stream(stream)
            if ws is not None:
                ws.record_stream(stream)

    def _autotune_payload(self):
        return {
            "schema": 1,
            "exit": "cutile",
            "artifact_sha256": self.artifact.sha256(),
            "device_arch": self.artifact.device_arch(self.device),
            "layout_guard": [
                list(self.shape),
                [
                    [str(v.dtype), list(v.shape), list(v.stride()), (v.data_ptr() & 15) == 0]
                    for v in self.values
                    if isinstance(v, torch.Tensor)
                ],
            ],
        }

    def enqueue(self):
        a = self.artifact
        with torch.cuda.device(self.device):
            if not all(self.grid(a.data["rows"][0])):
                return
            stream = torch.cuda.current_stream(self.device)
            if self.selected is None:
                layout = tuple(
                    (v.dtype, tuple(v.shape), tuple(v.stride()), v.data_ptr() % 16 == 0)
                    for v in self.values
                    if isinstance(v, torch.Tensor)
                )
                row_ids = tuple(r["id"] for r in a.data["rows"])
                key = (self.device, self.shape, layout, row_ids)
                if len(row_ids) == 1 or os.environ.get("INTENT_AUTOTUNE") == "0":
                    self.compile()
                    winner = next(i for i in row_ids if i in self.candidates)
                    self.selected = self.candidates[winner]
                else:
                    with a.lock:
                        mem_hit = a.winners.get(key)
                    if mem_hit is not None:
                        winner, self.timings = mem_hit
                        self.compile(only_row_id=winner)
                        self.selected = self.candidates[winner]
                    else:
                        payload = self._autotune_payload()
                        disk_hit = get_autotune(payload)
                        if disk_hit is not None:
                            winner, self.timings = disk_hit
                            self.compile(only_row_id=winner)
                            if winner in self.candidates:
                                with a.lock:
                                    a.winners[key] = (winner, self.timings)
                                self.selected = self.candidates[winner]
                        if self.selected is None:
                            if torch.cuda.is_current_stream_capturing():
                                raise RuntimeError(
                                    "Cannot autotune an IntentDSL cuTile kernel during CUDA Graph capture; "
                                    "call warmup() before capture"
                                )
                            self.compile(only_row_id=None)
                            with a.lock:
                                winner_rec = a.winners.get(key)
                                if winner_rec is None:
                                    if len(self.candidates) == 1:
                                        winner = next(iter(self.candidates))
                                    else:
                                        from intentdsl.runtime.kir.binding.trials import (
                                            TrialBindings,
                                            cuda_trials,
                                        )
                                        from statistics import median

                                        trials = TrialBindings(self.values, a.data["abi"])
                                        if trials.restores or self.workspace is not None:
                                            for i, (row, kernel) in self.candidates.items():
                                                self.timings[i] = cuda_trials(
                                                    trials,
                                                    stream,
                                                    lambda: self._launch_once(
                                                        stream, row, kernel, trials.values
                                                    ),
                                                )
                                            winner = min(
                                                self.candidates,
                                                key=lambda i: median(self.timings[i]),
                                            )
                                        else:
                                            winner = self._tune_stateless(stream, trials.values)
                                    a.winners[key] = (winner, self.timings)
                                    put_autotune(payload, winner, self.timings)
                                winner, self.timings = a.winners[key]
                                self.selected = self.candidates[winner]
            else:
                self.compile(only_row_id=self.selected[0]["id"])
            r, k = self.selected
            self._launch_once(stream, r, k, self.values)
            for v in self.values:
                if isinstance(v, torch.Tensor):
                    v.record_stream(stream)
            if self.workspace is not None:
                self.workspace.record_stream(stream)

    def sequence_launch(self):
        if self.selected is None or self.library_gemm:
            return None
        row, kernel = self.selected
        shape = self.grid(row)
        if not all(shape):
            return None
        if self.workspace is not None:
            def launch_pair(stream):
                self.workspace.record_stream(stream)
                self._launch_once(stream, row, kernel, self.values)

            return launch_pair
        args = self.args(row, self.values)
        return lambda stream: ct.launch(stream, shape, kernel, args)

    def sequence_replay(self, launches, tensors):
        device = self.device

        def replay():
            with torch.cuda.device(device):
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
        if row_id not in self.candidates:
            raise RuntimeError(f"cuTile launch {row_id} is unavailable")
        row = copy(self)
        row._forced = True
        row.selected = self.candidates[row_id]
        return row

    def native_images(self):
        """Iterate already bound images without adding work to prepare or launch."""
        for index, kernel in enumerate(self.pre_dispatchers):
            image = kernel.prepared_image(self.pre_args(self.values))
            if image is not None:
                tag = "pre_stage" if not index else f"pre_stage_{index}"
                yield tag, dict(self.pre_stage["native"]), *image
        for rid, (row, dispatcher) in self.candidates.items():
            if dispatcher is None:
                continue
            image = dispatcher.prepared_image(self.args(row, self.values))
            if image is not None:
                yield rid, dict(row["native"]), *image

    def tuning_report(self):
        from intentdsl.runtime.kir.binding.selection import selection

        times = {
            r["id"]: self.timings.get(r["id"], []) for r in self.artifact.data["rows"]
        }
        return selection(
            self, self.selected[0]["id"] if self.selected else None, times
        )

    def result(self):
        return self.outputs[0] if len(self.outputs) == 1 else tuple(self.outputs)

    def compilation_report(self):
        self.compile(only_row_id=None)
        return dict(
            candidate_count=len(self.artifact.data["rows"]),
            rows=self.compilation,
            failures=dict(self.failures),
            compiles_before_launch=self.compiles_before_launch,
            native_compiles=sum(
                d.compiles for _, d in self.candidates.values() if d is not None
            )
            + (sum(v.compiles for v in self.pre_dispatchers)),
            dispatch_reuses=sum(k.reuses for k in self.artifact.variants.values())
            + sum(v.reuses for v in self.artifact.pre_variants),
        )
