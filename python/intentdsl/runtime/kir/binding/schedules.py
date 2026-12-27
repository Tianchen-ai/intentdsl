"""Bounded hardware trials over legal structures and native launch rows."""

from copy import deepcopy
import json
import math
import os
from statistics import fmean, median
from time import perf_counter_ns

from .completion import PreparedLaunch
from .trials import (
    TrialBindings, _trial_order, cuda_event_trials, cuda_replay_trials, cuda_trials, flush_l2,
)
from .views import inspect
from ..cache import disk


DEFAULT_BUDGET = 4


def policy(value, *, calls=None):
    if value is False:
        return {"budget": 0}
    if value == "launch":
        return {}
    if value is None:
        return {"budget": DEFAULT_BUDGET, "auto": True}
    if not isinstance(value, dict) or set(value) - {"budget", "fixed", "candidates"}:
        raise ValueError("tuning expects a budget, fixed pair, candidates, False or 'launch'")
    if "fixed" in value and len(value) != 1:
        raise ValueError("a fixed schedule cannot be combined with a search")
    requests = [value["fixed"]] if "fixed" in value else value.get("candidates")
    if requests is not None or "candidates" in value:
        if not isinstance(requests, (list, tuple)) or not requests:
            raise ValueError("expected a nonempty candidate list")
        seen = set()
        for r in requests:
            if calls is not None:
                if not isinstance(r, (list, tuple)) or len(r) != calls:
                    raise ValueError(f"expected one schedule for each of {calls} calls")
                for step in r:
                    policy({"fixed": step})
            else:
                if not isinstance(r, dict) or not r or set(r) - {"structure", "row_id", "native"}:
                    raise ValueError("specify a structure and/or a native launch or row_id")
                if "structure" in r and (not isinstance(r["structure"], str) or not r["structure"]):
                    raise ValueError("expected a nonempty structure ID")
                if "row_id" in r and ("native" in r or type(r["row_id"]) is not int or r["row_id"] < 0):
                    raise ValueError("choose a native launch or one nonnegative row_id")
                if "native" in r and (not isinstance(r["native"], dict) or not r["native"]
                                      or not all(isinstance(k, str) and type(v) in (str, int, bool)
                                                 for k, v in r["native"].items())):
                    raise ValueError("expected native launch parameters")
            key = json.dumps(r, sort_keys=True)
            if key in seen:
                raise ValueError("duplicate schedule")
            seen.add(key)
    budget = value.get("budget", len(requests) if requests else DEFAULT_BUDGET)
    if type(budget) is not int or budget < 1:
        raise ValueError("budget must be a positive number of complete configurations")
    if requests and len(requests) > budget:
        raise ValueError("explicit candidate count exceeds total budget")
    return {"budget": budget, "candidates": deepcopy(requests)}


def enabled(settings):
    return bool(settings) and (
        not settings.get("auto") or os.environ.get("INTENT_AUTOTUNE") != "0"
    )


def active(settings, artifact, *, program_member=False):
    if not enabled(settings):
        return False
    # Even a member with a single native row contributes a binding to
    # the program trial. It cannot select or time a launch independently.
    if program_member or not settings.get("auto"):
        return True
    rows = artifact.data.get("rows", ())
    if len(rows) > settings["budget"]:
        return True
    return any(len(group["ranked"]) > 1 and "ns" in group["ranked"][0]
               for group in artifact.receipt.get("alternatives", ()))


def _structural_order(ranked, *, staged=False):
    """Diversify owner grids and reduction spans under the launch budget.

    Break ties using the model order. Never parse structural names or assume
    a tile shape is executable on a different target.
    """
    if not ranked:
        return []
    head = ranked[0]
    order = [head]
    if "output_tiles" in head:
        # For underfilled and padded matrix grids, cover both deeper and
        # wider grids before spending the budget on an extra pipeline stage.
        groups = {}
        for row in ranked:
            groups.setdefault(row.get("output_tiles"), row)
        order.extend(groups.values())
    elif head.get("map_indexed_rows") and head["map_strip_steps"] == 1:
        # A wider grid exposes more independent table lookups. Compare
        # complete strips before paying for another index read per panel
        # or a serial sweep of the same rows.
        blocks = head["independent_blocks"]
        width = head["map_strip_width"]
        order.extend(r for r in ranked if r.get("map_indexed_rows") and
                     r["independent_blocks"] > blocks and r["map_strip_steps"] == 1 and
                     r["map_strip_width"] == width)
    elif "blocks" in head:
        same = next((r for r in ranked if r.get("blocks") == head["blocks"]
                     and r.get("segments") != head.get("segments")), None)
        more = next((r for r in ranked if r.get("blocks") != head["blocks"]), None)
        # A variable-length prefix within one wave can wait for the
        # longest owner. Try filling the machine before coarsening a grid
        # that already leaves processors idle.
        fill = None
        if head.get("grid_waves") == 1 and "longest_prefix" in head:
            fill = next((r for r in ranked if r.get("grid_waves") == 2 and
                         r.get("longest_prefix") and r["blocks"] > head["blocks"]), None)
            more = fill or more
        # A staged launch with just one or two waves can run out of
        # independent owners. Prefer a second grid if it can also cross
        # a register residency boundary. On deep grids vary the span first.
        expand = fill is not None or (staged and more and more["blocks"] > head["blocks"]
                  and head.get("grid_waves", math.inf) <= 2
                  and head.get("register_blocks") == 1
                  and more.get("register_blocks", 0) >= 2)
        order.extend(r for r in ((more, same) if expand else (same, more)) if r)
        if same and more:
            # Diagonal clipping changes the average number of visits by
            # part of one tile as owner height changes. Compare nearest
            # spans on the other grid instead of requiring equal means.
            other_grid = [r for r in ranked if r.get("blocks") == more["blocks"]]
            for ref in (head, same):
                order.append(min(other_grid, key=lambda r: abs(r["segments"] - ref["segments"])))
    else:
        groups = {}
        for row in ranked:
            groups.setdefault(row["topology"], row)
        order.extend(groups.values())
    order.extend(ranked)
    return list(dict.fromkeys(r["candidate"] for r in order))


def _competitive(row, best, head=None):
    if row["uncertain"]:
        return True
    # The mean number of visits can underprice a single wave by up to
    # peak/mean. Use this envelope only when screening the denser grid.
    if (best and head and head.get("grid_waves") == 1 and head.get("longest_prefix")
            and row.get("grid_waves") == 2 and row.get("longest_prefix")):
        best *= head["longest_prefix"] / head["segments"]
    # Both prices include a cold first access. The lower estimate uses
    # measured local reuse only for a working set that fits the device.
    estimate = min(row.get("ns", math.inf), row.get("resident_panel_ns", math.inf))
    return bool(best and estimate <= best * 1.5)


def _row_ids(module):
    return [(r.get("id", i), r) for i, r in enumerate(module.data.get("rows", ()))]


def _match(module, request):
    rows = _row_ids(module)
    if "native" in request:
        matches = [i for i, r in rows if all(r.get("native", {}).get(k) == v
                                            for k, v in request["native"].items())]
    elif "row_id" in request:
        matches = [i for i, _ in rows if i == request["row_id"]]
    else:
        matches = [i for i, _ in rows[:1]]
    if len(matches) != 1:
        raise ValueError(f"expected a unique legal launch for {request}, found {len(matches)}")
    return matches[0]


def _event_cost(samples):
    """Keep frequencies of adjacent timer bins without trusting either extreme."""
    if len(samples) < 5:
        return median(samples)
    ordered = sorted(samples)
    ordered[0], ordered[-1] = ordered[1], ordered[-2]
    return fmean(ordered)


def _native_replay(probe):
    # Bound programs cache the whole invocation at their first enqueue.
    if not hasattr(probe, "sequence_launch"):
        return getattr(probe, "_replay", None)
    launch = probe.sequence_launch()
    return probe.sequence_replay((launch,), ()) if launch else None


def _cpu_measurements(probes, shadow):
    # Share the two warmup rounds across every candidate. A serial sweep
    # otherwise charges OpenMP worker wakeup and cold inputs to the first
    # plan. Always restore aliases, even before unmeasured invocations.
    samples = [[] for _ in probes]
    for r, i in _trial_order(len(probes), 7):
        shadow.reset()
        probe = probes[i]
        start = perf_counter_ns()
        probe.enqueue()
        elapsed = perf_counter_ns() - start
        if r >= 2:
            samples[i].append(elapsed / 1000.)
    return samples


def _measure(call, shadow, *, warmed=False):
    device = call.device
    kind = getattr(device, "type", device)
    if kind == "cpu":
        return _cpu_measurements([call], shadow)[0]

    import torch
    api = getattr(torch, kind)
    with api.device(device):
        stream = api.current_stream(device)
        if kind == "cuda":
            # An already selected row must not revisit compilation and
            # argument validation between device events. A Python delay
            # longer than the queued eviction otherwise looks like kernel
            # time. The shadow stays alive until both event loops finish.
            submit = _native_replay(call) or call.enqueue
            if shadow.restores:
                return cuda_trials(shadow, stream, submit)
            return cuda_event_trials(stream, submit, warmup=2 if warmed else 3)
        samples = []
        for _ in range(5):
            shadow.reset()
            flush_l2(stream)
            start, end = api.Event(enable_timing=True), api.Event(enable_timing=True)
            start.record(stream)
            call.enqueue()
            end.record(stream)
            end.synchronize()
            samples.append(start.hardware_time(end))
        return samples[2:]


def _cuda_measurements(probes, shadow):
    import torch

    device = probes[0].device
    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device)
        for probe in probes:
            shadow.reset()
            probe.enqueue()
        launches = [_native_replay(probe) for probe in probes]
        if all(launches) and hasattr(torch.cuda, "CUDAGraph"):
            return cuda_replay_trials(shadow, stream, launches)
        # Use one timer for the entire pool, including external library
        # calls or choices without a nonempty replayable grid.
        return [_measure(p, shadow, warmed=True) for p in probes]


class ScheduleSearch(PreparedLaunch):
    """One budget and one cache entry for a kernel or an entire program."""

    def __init__(self, base, settings, buffers, signature):
        self.base = self.call = base
        self.settings = settings
        self.buffers, self.signature = buffers, signature
        self.budget = settings["budget"] if os.environ.get("INTENT_AUTOTUNE") != "0" else 0
        self.choices, self.entries = [], []
        self.winning = None
        self.cache_hit = False

    def __getattr__(self, key):
        return getattr(object.__getattribute__(self, "call"), key)

    @property
    def receipt(self):
        return self.call.receipt

    def compile(self):
        if self.choices or self.winning is not None:
            return
        if self.budget > 1 and not disk.always_compile():
            cached = disk.get_autotune(self.payload)
            if cached:
                record, _ = cached
                if isinstance(record, dict) and "winner" in record:
                    winner = self._restore(record["winner"])
                    bound = self._bind_choice(winner, self.buffers)
                    self.entries = record["entries"]
                    self.winning, self.call = winner, bound
                    self.cache_hit = True
                    return
        from itertools import islice
        choices, entries = [], []
        for entry in islice(self._plans(), max(1, self.budget)):
            entries.append(entry)
            try:
                bound = self._bind_choice(self._key(entry), self.buffers)
            except RuntimeError as error:
                if self.settings.get("candidates") or "native compilation failed" not in str(error):
                    raise
                entry["rejected"] = str(error)
                continue
            choices.append((entry, bound))
        if not choices:
            raise RuntimeError(f"no executable launch within budget: {entries}")
        self.choices, self.entries = choices, entries
        if len(self.choices) == 1:
            entry, self.call = self.choices[0]
            self.winning = self._key(entry)
            self.choices.clear()

    def tune(self):
        """Resolve the bound schedule using private outputs, without publishing a result."""
        self.compile()
        if self.winning is not None:
            return
        cuda = getattr(self.base.device, "type", None) == "cuda"
        if cuda:
            import torch
            with torch.cuda.device(self.base.device):
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("warm up the kernel before CUDA Graph capture")
        shadow = TrialBindings(self.buffers, self.signature)
        probes = (self._bind_choice(self._key(e), shadow.values)
                  for e, _ in self.choices)
        if cuda:
            times = _cuda_measurements(list(probes), shadow)
        elif getattr(self.base.device, "type", self.base.device) == "cpu":
            times = _cpu_measurements(list(probes), shadow)
        else:
            times = (_measure(probe, shadow) for probe in probes)
        for (entry, _), values in zip(self.choices, times, strict=True):
            entry["samples_us"] = values
        score = _event_cost if cuda and not shadow.restores else median
        winner, self.call = min(self.choices, key=lambda e: score(e[0]["samples_us"]))
        self.winning = self._key(winner)
        self.choices.clear()
        if not disk.always_compile():
            disk.put_autotune(self.payload, {"winner": self.winning, "entries": self.entries}, {})

    def enqueue(self):
        if self.winning is None:
            self.tune()
        self.call.enqueue()

    def tuning_report(self):
        result = self.call.tuning_report()
        for step in result.get("steps", (result,)):
            if step.get("runtime_identity"):
                step["runtime_identity"]["row_selection"] = (
                    "automatic" if self.budget > 1 or not self.settings.get("candidates") else "forced")
        result["schedule"] = dict(family=self.family, model=deepcopy(self.model), budget=self.budget,
                                  entries=deepcopy(self.entries), cached=self.cache_hit,
                                  winner=deepcopy(self.winning))
        return result

    def compilation_report(self):
        self.compile()
        result = self.choices[0][1] if self.choices else self.call
        return dict(result.compilation_report(), schedule_count=1 if self.cache_hit else len(self.entries))


class PreparedSchedule(ScheduleSearch):
    """Compile only budgeted rows. The first enqueue chooses on private buffers."""

    def __init__(self, base, settings, lower, bind, buffers, signature, profile):
        super().__init__(base, settings, buffers, signature)
        self.model_receipt = receipt = base.artifact.receipt
        self.lower, self.bind = lower, bind
        decisions = receipt["decisions"]
        group = next((g for g in receipt.get("alternatives", ())
                      if sum(d["family"] == g["family"] for d in decisions) == 1), {})
        self.family = group.get("family", decisions[0]["family"] if decisions else None)
        self.ranked = group.get("ranked", [])
        # Recompiling a thread grain changes the work queue but keeps the
        # whole inner calculation identical. Sample a second grain for
        # load balance. An explicit budget can still enumerate them all.
        if (settings.get("auto") and str(base.device) == "cpu" and self.ranked
                and all(r["topology"] == "independent-owners" for r in self.ranked)):
            self.budget = min(2, self.budget)
        self.model = next((d["structure"] for d in decisions if d["family"] == self.family), None)
        self.modules = {self.model: base.artifact}
        kind = getattr(base.device, "type", base.device)
        schema = {"cuda": "schedule-5-replay", "cpu": "schedule-5-interleaved"}.get(
            kind, "schedule-4"
        )
        self.payload = dict(schema=schema, compilation=receipt["compilation_id"],
                            profile=str(profile), settings=settings,
                            toolchain=receipt.get("downstream_toolchains"),
                            alignment=[inspect(v).address % 16 if a["direction"] != "Scalar" else None
                                       for v, a in zip(buffers, signature, strict=True)])

    def _module(self, name):
        if name not in self.modules:
            if name not in {r["candidate"] for r in self.ranked}:
                raise ValueError(f"structure {name!r} is not available for {self.family}")
            self.modules[name] = self.lower(self.family, name)
        return self.modules[name]

    def resolve(self, request):
        name = request.get("structure", self.model)
        return name, _match(self._module(name), request)

    def _pairs(self):
        requests = self.settings.get("candidates")
        if requests:
            seen = set()
            for r in requests:
                pair = self.resolve(r)
                if pair in seen:
                    raise ValueError("candidates resolve to the same launch")
                seen.add(pair)
                yield pair
            return
        base = self.base.artifact
        staged = any(row.get("native", {}).get("num_stages", 1) > 1
                     for _, row in _row_ids(base))
        names = _structural_order(self.ranked, staged=staged) or [self.model]
        if self.settings.get("auto"):
            head = self.ranked[0] if self.ranked else {}
            best = head.get("ns")
            names = [name for name in names if name == self.model or any(
                row["candidate"] == name and _competitive(row, best, head) for row in self.ranked)]
        # Single-launch targets can spend the entire budget on distinct
        # structures. Multi-row targets also compare issue parameters.
        rows = len(_row_ids(base))
        breadth = self.budget if rows <= 1 else max(2, math.ceil(math.sqrt(self.budget)))
        pool = names[:max(1, breadth)]
        depth = 0
        while pool:
            more = []
            for name in pool:
                available = _row_ids(self._module(name))
                if depth < len(available):
                    yield name, available[depth][0]
                if depth + 1 < len(available):
                    more.append(name)
            pool, depth = more, depth + 1
        for name in names[breadth:]:
            for row, _ in _row_ids(self._module(name)):
                yield name, row

    def _bound(self, name, row, buffers):
        return self.bind(self._module(name), buffers).bind_row(row)

    def _plans(self):
        for name, row in self._pairs():
            yield {"structure": name, "row_id": row}

    @staticmethod
    def _key(entry):
        return entry["structure"], entry["row_id"]

    _restore = staticmethod(tuple)

    def _bind_choice(self, choice, buffers):
        return self._bound(*choice, buffers)
