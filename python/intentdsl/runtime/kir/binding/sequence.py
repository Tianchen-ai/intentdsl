"""Bound author sequence. Members retain their allocations for the entire launch."""

import json
from dataclasses import dataclass
from math import isfinite, prod
from . import views
from .completion import PreparedLaunch
from .schedules import ScheduleSearch, enabled, policy


def _merge_numerical_permissions(receipts):
    perms_list = [
        r["numerical_permissions"]
        for r in receipts
        if isinstance(r, dict) and isinstance(r.get("numerical_permissions"), dict)
    ]
    if not perms_list:
        return None
    exit_name = perms_list[0].get("exit", "")
    fastmath = next((p["fastmath"] for p in perms_list if p.get("fastmath", "none") != "none"), "none")
    denormal_mode = next(
        (p["denormal_mode"] for p in perms_list if p.get("denormal_mode", "ieee,ieee") not in ("ieee", "ieee,ieee")),
        perms_list[0].get("denormal_mode", "ieee,ieee"),
    )
    merged = {
        "exit": exit_name,
        "fastmath": fastmath,
        "denormal_mode": denormal_mode,
        "bindings": [],
        "deviations": [],
        "operation_fastmath": [],
        "ir_permissions": [],
    }
    for key in ("bindings", "deviations", "operation_fastmath", "ir_permissions"):
        seen = set()
        for p in perms_list:
            for item in p.get(key) or ():
                sig = json.dumps(item, sort_keys=True)
                if sig not in seen:
                    seen.add(sig)
                    merged[key].append(item)
    return merged


@dataclass(frozen=True)
class NativeFill:
    address: int
    count: int
    value: bytes
    owner: object

    def validate(self):
        pass

    def complete(self):
        pass


class Fill:
    def __init__(self, destination, value):
        desc = views.inspect(destination)
        views.Signature.require_writable(desc)
        if desc.dtype == "i32" and (type(value) is not int or not -(1<<31) <= value < 1<<31):
            raise ValueError("i32 fill requires a representable integer")
        self.destination = destination
        self.value = value
        self.desc = desc

    def compile(self):
        pass

    def enqueue(self):
        views.adapter(self.destination).fill(self.destination, self.value)

    launch = enqueue

    def native_calls(self):
        import numpy as np

        if str(self.desc.device) != "cpu":
            raise ValueError("native host fills require a CPU allocation")
        # A dense view may permute axes; writing one scalar remains contiguous.
        span = 1
        for stride, n in sorted(zip(self.desc.strides, self.desc.shape)):
            if n > 1 and stride != span:
                raise ValueError("strided fill cannot be exported as a contiguous native fill")
            span *= n
        dtype = views.numpy_views.numpy_dtype(self.desc.dtype)
        return (NativeFill(self.desc.address, prod(self.desc.shape),
                           np.asarray(self.value, dtype=dtype).tobytes(), self.destination),)


class PreparedSequence(PreparedLaunch):
    def __init__(self, steps, labels, outputs, device, submit, completion_type):
        self.sharing = ()
        self.steps = tuple(steps)
        self._replay = None
        self.labels = tuple(labels)
        self.outputs = outputs
        self.device = device
        self.submit = submit
        self.completion_type = completion_type

    @property
    def receipt(self):
        # A member can choose a different structure at its first enqueue.
        # Describe the actual binding, including a replay from the cache.
        receipts = tuple(step.receipt for step in self.steps
                         if isinstance(getattr(step, "receipt", None), dict))
        merged_perms = _merge_numerical_permissions(receipts)
        return (
            {"steps": list(receipts), "numerical_permissions": merged_perms}
            if merged_perms is not None
            else ({"steps": list(receipts)} if receipts else None)
        )

    def compile(self):
        for step in self.steps:
            step.compile()

    def launch_rows(self):
        """Return the declared rows for each kernel in execution order."""
        return tuple(tuple(step.artifact.data["rows"]) for step in self.steps
                     if not isinstance(step, Fill))

    def bind_rows(self, row_ids):
        """Bind one row per kernel, preserving intervening fills and shared views."""
        from copy import copy

        ids = tuple(row_ids)
        choices = self.launch_rows()
        if not choices or len(ids) != len(choices):
            raise ValueError("expected one launch per kernel in the sequence")
        for row_id, rows in zip(ids, choices, strict=True):
            if sum(row.get("id", i) == row_id for i, row in enumerate(rows)) != 1:
                raise ValueError(f"unknown or ambiguous sequence row {row_id}")
        # Some providers compile during binding. Work on copies so a later
        # resource failure cannot partially rebind the original sequence.
        selected = []
        pending = iter(ids)
        for step in self.steps:
            if isinstance(step, Fill):
                selected.append(step)
                continue
            candidate = copy(step)
            row_id = next(pending)
            if hasattr(candidate, "timings"):
                candidate.timings = {}
            bound = candidate.bind_row(row_id)
            if not getattr(bound, "_forced", False) or bound.tuning_report()["winner_row_id"] != row_id:
                raise RuntimeError(f"sequence member did not bind row {row_id}")
            selected.append(bound)
        result = copy(self)
        result.steps = tuple(selected)
        result._replay = None
        return result

    def enqueue(self):
        if self._replay is not None:
            return self._replay()
        for step in self.steps:
            step.enqueue()
        # Only bound sequences may reuse arguments. The first launch
        # completes every member's ordinary resource checks and tuning.
        members = [step for step in self.steps if not isinstance(step, Fill)]
        if members and hasattr(members[0], "sequence_launch"):
            self._replay = self._bind_sequence(members[0])

    def _bind_sequence(self, first):
        launches = []
        storages = {}
        for step in self.steps:
            if isinstance(step, Fill):
                launches.append(lambda stream, fill=step: fill.enqueue())
                values = (step.destination,)
            else:
                if type(step) is not type(first) or step.device != first.device:
                    return None
                launch = step.sequence_launch()
                if launch is None:
                    return None
                launches.append(launch)
                values = step.values
            for value in values:
                if hasattr(value, "record_stream"):
                    base = getattr(value, "_base", None)
                    owner = value if base is None else base
                    storages[id(owner)] = owner
        return first.sequence_replay(tuple(launches), tuple(storages.values()))

    def result(self):
        self.wait_previous()
        return self.outputs

    def native_calls(self):
        self.wait_previous()
        return tuple(binding for step in self.steps for binding in
                     (step.native_calls() if isinstance(step, Fill) else (step.native_call(),)))

    def tuning_report(self):
        self.wait_previous()
        return {"sharing": list(self.sharing), "steps": [
            {"op": "fill", "slot": name, "value": step.value, "dtype": step.desc.dtype,
             "shape": tuple(step.desc.shape), "strides": tuple(step.desc.strides)}
            if isinstance(step, Fill) else {"op": "call", "kernel": name, **step.tuning_report()}
            for name, step in zip(self.labels, self.steps, strict=True)]}

    def compilation_report(self):
        return {"steps": [{"op":"fill"} if isinstance(step, Fill) else
                          {"op":"call", **step.compilation_report()} for step in self.steps]}


def _rank_costs(members, budget):
    """Use estimated stage shares only when all the estimates are usable."""
    uniform = (1.,) * len(members)
    if not budget or len(members) < 2:
        return uniform
    costs = []
    for member in members:
        if not member.ranked:
            return uniform
        row = member.ranked[0]
        ns = row.get("ns")
        if row.get("uncertain") or not ns or ns < 0 or not isfinite(ns):
            return uniform
        costs.append(ns)
    total = sum(costs)
    # Give each call a unit of prior weight, then distribute the budget
    # in proportion to predicted time. This only biases the traversal.
    # A trial still executes and measures every member, including fills.
    return tuple(1. / (1. + budget * (cost / total)) for cost in costs)


def _program_choices(members, budget=None):
    """Visit the low ranks of a product of lazy candidate lists.

    Start at the model plan. Visit more alternatives of expensive stages
    before refining a cheap epilogue. Pull a new structure only when a
    plan needs it, including repeated uses of the same kernel.
    """
    from heapq import heappop, heappush

    choices = [m._pairs() for m in members]
    # The heap key is reversed to break ties in source order.
    steps = _rank_costs(members, budget)[::-1]
    known = [[] for _ in members]
    queue = [(0, (0,) * len(members))]
    seen = set()
    while queue:
        cost, order = heappop(queue)
        for index, rank in enumerate(reversed(order)):
            if rank >= len(known[index]):
                item = next(choices[index], None)
                if item is None:
                    break
                known[index].append(item)
        else:
            yield tuple(items[k] for items, k in zip(known, reversed(order), strict=True))
            for i in range(len(order)):
                extended = (*order[:i], order[i] + 1, *order[i+1:])
                if extended not in seen:
                    heappush(queue, (cost + steps[i], extended))
                    seen.add(extended)


class ProgramSearch(ScheduleSearch):
    """Time the whole call graph, including fills and shared workspaces."""

    def __init__(self, base, settings):
        self.members = [step for step in base.steps if not isinstance(step, Fill)]
        buffers, signature, keys = [], [], []
        for step in base.steps:
            if isinstance(step, Fill):
                buffers.append(step.destination)
                signature.append({"direction": "Out"})
                keys.append(dict(fill=step.value, shape=step.desc.shape,
                                 strides=step.desc.strides, dtype=step.desc.dtype))
            else:
                buffers.extend(step.buffers)
                signature.extend(step.signature)
                keys.append(step.payload)
        # A workspace or caller alias can occur in several members.
        # Bind all occurrences together so a trial reads its own updates.
        super().__init__(base, settings, tuple(buffers), tuple(signature))
        if settings.get("auto"):
            # A sequence of pure CPU work-queue choices also needs at
            # most the same two trials as its most expensive member.
            self.budget = min(self.budget, max(m.budget for m in self.members))
        self.payload = dict(schema="program-2-prices", sites=keys, settings=settings)
        self.model = [m.model for m in self.members]
        self.family = "program"

    def _plans(self):
        requests = self.settings.get("candidates")
        if requests:
            choices = (tuple(m.resolve(r) for m, r in zip(self.members, plan, strict=True))
                       for plan in requests)
        else:
            choices = _program_choices(self.members, self.budget)
        seen = set()
        for choice in choices:
            if choice in seen:
                raise ValueError("candidates resolve to the same program schedule")
            seen.add(choice)
            yield {"steps": [dict(row_id=row, **({"structure": name} if name is not None else {}))
                             for name, row in choice]}

    @staticmethod
    def _key(entry):
        return entry["steps"]

    @staticmethod
    def _restore(winner):
        return winner

    def _bind_choice(self, choice, buffers):
        from copy import copy

        if len(choice) != len(self.members):
            raise ValueError("program schedule does not match the call count")
        sites = iter(choice)
        steps = []
        start = 0
        for step in self.base.steps:
            if isinstance(step, Fill):
                steps.append(Fill(buffers[start], step.value))
                start += 1
            else:
                request = next(sites)
                end = start + len(step.buffers)
                steps.append(step._bound(request.get("structure", step.model), request["row_id"],
                                         buffers[start:end]))
                start = end
        result = copy(self.base)
        result.steps = tuple(steps)
        result._replay = None
        return result

    def native_calls(self):
        self.tune()
        return self.call.native_calls()
