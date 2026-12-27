"""Plan typed KIR workspaces before creating any native launch plans."""

from dataclasses import replace

from .unified.program import member_ir


def candidate(definition, kernels, config, backend, math_options):
    """A fresh-output panel followed by reductions of its read-only inputs."""
    # Binding the reduction to a different tile may change the floating
    # point tree. A global order constraint applies before target lowering.
    options = config.get("exits", {}).get(backend, {}).get("options", {})
    mode = (math_options or {}).get("fpmath_mode", options.get("fpmath_mode"))
    flags = config.get("numerical", {}).get("fastmath")
    if mode == "strict" or (isinstance(flags, str) and flags.strip() in ("none", "")):
        return False
    calls = [s for s in definition.steps if s[0] == "call"]
    if (len(calls) != 2 or calls[0][1] == calls[1][1]
            or any(s[0] == "fill" for s in definition.steps)):
        return False
    fresh = {s[1] for s in definition.steps if s[0] == "allocate"}
    inputs = set(definition.signature.parameters)
    for i, (_, callee, actual) in enumerate(calls):
        written = False
        for slot, arg in zip(kernels[callee].args, actual, strict=True):
            if slot.get("constexpr") or slot["direction"] == "InOut":
                return False
            if slot["direction"] == "Scalar":
                continue
            if not isinstance(arg, str):
                return False
            if slot["direction"] == "Out":
                if arg not in fresh or len(slot["dims"]) != (1 if i else 3):
                    return False
                written = True
            elif arg not in inputs:
                return False
        if not written:
            return False
    return True


def share_reductions(compiler, definition, bound, tile_limit):
    """The native KIR transform proves coverage and projects the scalar DAG.

    Slot equality identifies forwarded input views. No pointer comparison can
    make independent arguments interchangeable. Scalars are never projected.
    """
    slots = [[arg if isinstance(arg, str) else "" for arg in step[2]]
             for step in definition.steps if step[0] == "call"]
    roots = member_ir(definition, bound.args, bound.kwargs)
    result = compiler.plan_program([v.decode() for v in roots], slots, tile_limit)
    if not result:
        return None
    members = iter(result.pop("members"))
    allocated = {s[1] for s in definition.steps if s[0] == "allocate"}
    names = tuple(m["name"] for m in result["temporaries"])
    if set(names) & (allocated | set(bound.arguments)):
        return None
    steps, sites, planned = [], [], {}
    for step, loc in definition.located_steps():
        if step[0] == "call":
            if not planned:
                for item in result["temporaries"]:
                    shape = tuple(item["dims"])
                    steps.append(("allocate", item["name"], item["dtype"], lambda _, s=shape: s))
                    sites.append(loc)
            planned[step[1]] = next(members)
            step = ("call", step[1], step[2] + names)
        steps.append(step)
        sites.append(loc)
    physical = replace(definition, steps=tuple(steps), locations=tuple(sites))
    return physical, planned, result


def producer_plan(kernel, root, limit):
    """Ask the native KIR planner to cut an expensive shared producer.

    A fixed row or explicit one-kernel search must remain replayable.
    The MLIR analysis decides where a cut is legal and worthwhile. The
    returned slot indices refer to the original ABI plus one fresh tensor.
    """
    config = kernel.compiler.configuration
    backend = kernel.backend
    entry = config.get("exits", {}).get(backend, {})
    options = entry.get("options", {})
    mode = kernel.math_options.get("fpmath_mode", options.get("fpmath_mode"))
    flags = config.get("numerical", {}).get("fastmath")
    if (mode == "strict" or entry.get("decisions") or config.get("decisions")
            or (isinstance(flags, str) and flags.strip() in ("none", ""))):
        return None
    names = [arg["name"] for arg in kernel.runtime_args]
    return kernel.compiler.plan_program(
        [root.decode()], [names], limit, transform="reuse-product") or None


class StagedKernel:
    """Compile normal KIR members and search a single budget of joint plans."""

    def __init__(self, owner, plan):
        from .compiler import Kernel

        self.views = owner.compiler.runtime("kir", "binding.views")
        self.sequence = owner.compiler.runtime("kir", "binding.sequence")
        self.target = owner.target
        self.settings = owner.tuning
        self.temporary = plan["temporary"]
        self.evidence = {k: v for k, v in plan.items() if k != "members"}
        self.steps = []
        tuning = None if self.settings.get("auto") else (
            {"budget": self.settings["budget"]} if self.settings["budget"] else False)
        for stage in plan["members"]:
            member = Kernel(owner.compiler, owner.definition, owner.backend,
                            math_options=owner.math_options, tuning=tuning,
                            program_member=True, planned=stage)
            self.steps.append((member, stage["slots"]))

    def bind(self, values, result, device):
        from .completion import Completion

        workspace = self.views.allocate(
            self.views.adapter(values[0]), tuple(self.temporary["dims"]),
            self.temporary["dtype"], device, getattr(self.target, "empty_output", None))
        operands = (*values, workspace)
        calls = []
        for member, slots in self.steps:
            inputs = tuple(operands[slots[i]] for i in member._non_out_indices)
            outputs = tuple(operands[slots[i]] for i in member._out_indices)
            calls.append(member.prepare(*inputs, outputs=outputs))
        sequence = self.sequence.PreparedSequence(
            calls, ("producer", "consumer"), result[0], device, self.target.submit, Completion)
        sequence.sharing = (self.evidence,)
        if self.settings["budget"] and self.sequence.enabled(self.settings):
            return self.sequence.ProgramSearch(sequence, self.settings)
        return sequence
