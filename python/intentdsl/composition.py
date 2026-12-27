"""Static host call capture. Only scalar arguments and tensor dimensions can drive sizes."""

import ast
import copy
import inspect
import operator
from dataclasses import dataclass

from enum import Enum
from . import Definition
from .torch_ops import TorchDispatch
from .signature import signature, spelling
from .unified.types import DTYPES
from .source import AuthorError, AuthorTypeError, Source, diagnose


@dataclass(frozen=True)
class Program:
    name: str
    signature: inspect.Signature
    steps: tuple
    returns: tuple
    multiple: bool
    saved: tuple = ()
    locations: tuple = ()

    def located_steps(self):
        locations = self.locations or (None,) * len(self.steps)
        return zip(self.steps, locations, strict=True)

    def walk(self, values, allocate, *, with_locations=False):
        """Resolve host declarations and yield each fill/call with its actual views."""
        for step, location in self.located_steps():
            with diagnose(location):
                if step[0] == "require":
                    if not step[1](values):
                        raise ValueError("program precondition failed")
                elif step[0] == "allocate":
                    _, name, _, _ = step
                    shape, dtype = allocation(step, values)
                    if any(type(n) is not int or n < 0 for n in shape):
                        raise ValueError(f"{name}: invalid workspace or output extent {shape}")
                    values[name] = allocate(shape, dtype)
                elif step[0] == "fill":
                    yield "fill", step[1], (values[step[1]],step[2](values))
                else:
                    actual = tuple(values[arg] if isinstance(arg,str) else arg(values) for arg in step[2])
                    call = ("call", step[1], actual)
                    yield (*call, location) if with_locations else call

    def jit(self, backend=None, **kwargs):
        from . import _cached_jit

        return _cached_jit(self, backend=backend, **kwargs)

    def prepare(self, *args, backend=None, **kwargs):
        from . import _default_backend_for_args

        return self.jit(backend or _default_backend_for_args(args, kwargs)).prepare(
            *args, **kwargs
        )

    def warmup(self, *args, backend=None, **kwargs):
        from . import _default_backend_for_args

        return self.jit(backend or _default_backend_for_args(args, kwargs)).warmup(
            *args, **kwargs
        )

    def register_autograd(self, backward, *, backend=None, setup_context=None):
        return self.jit(backend or "triton").register_autograd(
            backward, setup_context=setup_context
        )

    def __call__(self, *args, backend=None, **kwargs):
        from . import _default_backend_for_args

        return self.jit(backend or _default_backend_for_args(args, kwargs))(
            *args, **kwargs
        )


_arithmetic = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
               ast.FloorDiv: operator.floordiv, ast.BitAnd: operator.and_, ast.BitOr: operator.or_}


def _is_host_scalar(value):
    tv = type(value)
    if tv in (int, float, bool) or isinstance(value, Enum):
        return True
    return tv.__module__.startswith("torch") and tv.__name__ in ("SymInt", "SymFloat")


def allocation(step, values):
    _, _, dtype, extents = step
    shape = extents(values) if callable(extents) else tuple(get(values) for get in extents)
    return tuple(shape), dtype(values) if callable(dtype) else dtype


def _view_shape(expr, known, owner):
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        a = _view_shape(expr.left, known, owner)
        b = _view_shape(expr.right, known, owner)
        return lambda values: (*a(values), *b(values))
    if isinstance(expr, ast.Tuple):
        parts = tuple(_scalar(x, known, owner) for x in expr.elts)
        return lambda values: tuple(f(values) for f in parts)
    selection = slice(None)
    if isinstance(expr, ast.Subscript) and isinstance(expr.slice, ast.Slice):
        selection = slice(*(ast.literal_eval(n) if n is not None else None
                            for n in (expr.slice.lower, expr.slice.upper, expr.slice.step)))
        expr = expr.value
    if (isinstance(expr, ast.Attribute) and expr.attr == "shape" and
            isinstance(expr.value, ast.Name) and expr.value.id in known):
        return lambda values: values[expr.value.id].shape[selection]
    raise ValueError("use a tuple of extents, view.shape, or a slice of view.shape")


def _scalar(expr, known, owner):
    if isinstance(expr, ast.IfExp):
        # Resolve a size, never a conditional launch. Both alternatives
        # must belong to the pure host expression language, including the
        # one not evaluated for this binding.
        if not isinstance(expr.test, ast.Compare):
            raise ValueError("program size selection requires a scalar comparison")
        cond = _scalar(expr.test, known, owner)
        yes = _scalar(expr.body, known, owner)
        no = _scalar(expr.orelse, known, owner)
        return lambda values: yes(values) if cond(values) else no(values)
    if isinstance(expr, ast.Compare) and len(expr.ops) == 1:
        compare = {ast.Lt:operator.lt, ast.LtE:operator.le, ast.Gt:operator.gt,
                   ast.GtE:operator.ge, ast.Eq:operator.eq, ast.NotEq:operator.ne}[type(expr.ops[0])]
        left, right = (_scalar(n,known,owner) for n in (expr.left,expr.comparators[0]))
        return lambda values: compare(left(values),right(values))
    if isinstance(expr, ast.Constant) and type(expr.value) in (int, float, bool):
        return lambda values: expr.value
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.USub, ast.UAdd)):
        operand = _scalar(expr.operand, known, owner)
        op = operator.neg if isinstance(expr.op, ast.USub) else operator.pos
        return lambda values: op(operand(values))
    if isinstance(expr, ast.Name) and expr.id in known:
        def scalar(values):
            value = values[expr.id]
            if not _is_host_scalar(value):
                raise TypeError(f"{expr.id} is not a host scalar")
            return value
        return scalar
    if isinstance(expr, ast.Call) and not expr.keywords:
        fn = expr.func
        if (isinstance(fn, ast.Attribute) and fn.attr == "dim"
                and isinstance(fn.value, ast.Name) and fn.value.id in known
                and len(expr.args) == 1):
            axis = ast.literal_eval(expr.args[0])
            if type(axis) is not int:
                raise ValueError("dim requires an integer axis")
            return lambda values: values[fn.value.id].shape[axis]
        name = spelling(fn, owner)
        if name == "ceildiv" and len(expr.args) == 2:
            left, right = (_scalar(x, known, owner) for x in expr.args)
            return lambda values: (left(values) + right(values) - 1) // right(values)
        if name in DTYPES and not name.startswith("f8") and len(expr.args) == 1:
            from .runtime.kir.binding.scalars import program_scalar
            value = _scalar(expr.args[0], known, owner)
            return lambda values: program_scalar(DTYPES[name], value(values))
    if isinstance(expr, ast.BinOp) and type(expr.op) in _arithmetic:
        left, right = (_scalar(x, known, owner) for x in (expr.left, expr.right))
        return lambda values: _arithmetic[type(expr.op)](left(values), right(values))
    raise ValueError(f"unsupported host scalar expression: {ast.unparse(expr)}")


@dataclass(frozen=True)
class ViewSlice:
    base: str
    coordinates: tuple
    def __call__(self, values):
        return values[self.base][tuple(get(values) for get in self.coordinates)]


def _view_slice(node,known,owner):
    def coordinate(n):
        if isinstance(n,ast.Slice):
            parts = tuple(_scalar(x,known,owner) if x else lambda _:None
                          for x in (n.lower,n.upper,n.step))
            return lambda env:slice(*(f(env) for f in parts))
        return _scalar(n,known,owner)
    items = node.slice.elts if isinstance(node.slice,ast.Tuple) else (node.slice,)
    return ViewSlice(node.value.id,tuple(coordinate(n) for n in items))


def _unroll(stmts, owner, constants, origin, name):
    class Substitute(ast.NodeTransformer):
        def visit_Name(self, node):
            if isinstance(node.ctx,ast.Load) and node.id in constants:
                return ast.copy_location(ast.Constant(constants[node.id]),node)
            return node
    for stmt in stmts:
        with diagnose(origin.at(stmt, name)):
            stmt = Substitute().visit(copy.deepcopy(stmt))
            if not isinstance(stmt, ast.For):
                yield stmt
                continue
            loop = stmt.iter
            if (not isinstance(stmt.target,ast.Name) or stmt.orelse or not isinstance(loop,ast.Call)
                    or ast.unparse(loop.func) not in ("range", owner+".static_range") or loop.keywords):
                raise ValueError("expected a finite static range")
            if any(not isinstance(n, ast.Constant) for n in loop.args):
                raise ValueError("program loops require literal bounds. Use I.ordered inside a kernel for data-dependent or shape-dependent iteration")
            for i in range(*(ast.literal_eval(n) for n in loop.args)):
                yield from _unroll(stmt.body,owner,{**constants,stmt.target.id:i},origin,name)


def _parallel_cover(stmt, name, dims, owner):
    """Prove one complete write by a zero-based mixed-radix traversal."""
    if not isinstance(stmt.target, ast.Name) or stmt.orelse or not dims or any(
            type(d) is not int or d < 1 for d in dims):
        return False
    loop = stmt.iter
    if (not isinstance(loop, ast.Call) or not isinstance(loop.func, ast.Attribute)
            or not isinstance(loop.func.value, ast.Name) or loop.func.value.id != owner
            or loop.func.attr != "parallel" or loop.keywords or not 1 <= len(loop.args) <= 3
            or any(isinstance(node, (ast.Break, ast.Continue, ast.Return, ast.Raise))
                   for node in ast.walk(stmt))):
        return False

    # Distinguish a literal from an ordinal coordinate (stride, span).
    # Only reaching definitions established in the straight-line loop body
    # may stand for the original index.
    known = {}

    def read(node):
        if isinstance(node, ast.Name):
            return known.get(node.id)
        if isinstance(node, ast.Constant) and type(node.value) is int and 0 <= node.value < 2**31:
            return node.value
        if isinstance(node, ast.BinOp):
            lhs, rhs = read(node.left), read(node.right)
            if type(rhs) is int and rhs > 0:
                if type(lhs) is int and isinstance(node.op, ast.Mult) and lhs * rhs < 2**31:
                    return lhs * rhs
                if isinstance(lhs, tuple) and lhs[1] % rhs == 0:
                    if isinstance(node.op, ast.FloorDiv):
                        return (lhs[0] * rhs, lhs[1] // rhs)
                    if isinstance(node.op, ast.Mod):
                        return (lhs[0], rhs)
        return None

    bounds = [read(x) for x in loop.args]
    if (len(bounds) > 1 and bounds[0] != 0) or (len(bounds) == 3 and bounds[2] != 1):
        return False
    count = bounds[0] if len(bounds) == 1 else bounds[1]
    if not count or name == stmt.target.id:
        return False
    known[stmt.target.id] = (1, count)
    written = False
    for item in stmt.body:
        refs = [n for n in ast.walk(item) if isinstance(n, ast.Name) and n.id == name]
        if refs:
            if written or len(refs) != 1 or not isinstance(item, ast.Assign) or len(item.targets) != 1:
                return False
            dest = item.targets[0]
            if not isinstance(dest, ast.Subscript) or dest.value is not refs[0]:
                return False
            parts = dest.slice.elts if isinstance(dest.slice, ast.Tuple) else (dest.slice,)
            rank = next((i for i, part in enumerate(parts) if isinstance(part, ast.Slice)), len(parts))
            if not rank or len(parts) > len(dims) or any(
                    not isinstance(x, ast.Slice) or x.lower or x.upper or x.step for x in parts[rank:]):
                return False
            pitch = 1
            for i in reversed(range(rank)):
                digit = read(parts[i])
                if digit != (pitch, dims[i]):
                    return False
                pitch *= dims[i]
            if pitch != count:
                return False
            written = True
        elif isinstance(item, ast.Assign) and len(item.targets) == 1 and isinstance(item.targets[0], ast.Name):
            known[item.targets[0].id] = read(item.value)
        else:
            for node in ast.walk(item):
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                    known.pop(node.id, None)
    return written


def _defines_before_read(kernel, spec):
    """Conservative input effect for a fresh, unaliased InOut argument.

    Accept a whole write, a static partition or a bijective parallel traversal.
    The kernel verifier still checks values, layouts, and dimensions.
    """
    name, dims = spec["name"], spec["dims"]
    axis, covered = None, []

    def mentions(node):
        return any(isinstance(v, ast.Name) and v.id == name for v in ast.walk(node))

    for stmt in kernel.body:
        if not mentions(stmt):
            continue
        if isinstance(stmt, ast.For) and not covered and len(kernel.decorator_list) == 1:
            dec = kernel.decorator_list[0]
            if isinstance(dec, ast.Call):
                dec = dec.func
            return (isinstance(dec, ast.Attribute) and isinstance(dec.value, ast.Name)
                    and _parallel_cover(stmt, name, dims, dec.value.id))
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1 or mentions(stmt.value):
            return False
        target = stmt.targets[0]
        if not (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
                and target.value.id == name):
            return False
        parts = target.slice.elts if isinstance(target.slice, ast.Tuple) else (target.slice,)
        if not parts or not all(isinstance(p, ast.Slice) and p.step is None for p in parts):
            return False
        fixed = [i for i, p in enumerate(parts) if p.lower is not None or p.upper is not None]
        if not fixed:
            return True
        if len(fixed) != 1 or (axis is not None and fixed[0] != axis):
            return False
        axis, = fixed
        if any(type(d) is not int for d in dims) or axis >= len(dims):
            return False
        n = dims[axis]
        part = parts[axis]
        if not all(x is None or (isinstance(x, ast.Constant) and type(x.value) is int)
                   for x in (part.lower, part.upper)):
            return False
        lo = part.lower.value if part.lower else 0
        hi = part.upper.value if part.upper else n
        if not 0 <= lo < hi <= n or any(lo < b and a < hi for a, b in covered):
            return False
        covered.append((lo, hi))
        if sum(b - a for a, b in covered) == n:
            return True
    return False


def capture_program(fn):
    origin, source = Source.capture(fn)
    tree, = origin.parse(source).body
    decorator, = tree.decorator_list
    owner = decorator.value.id
    sig = inspect.signature(fn)
    captures = inspect.getclosurevars(fn)
    symbols = {**captures.globals, **captures.nonlocals}
    known = set(sig.parameters)
    directions = {
        arg.arg: spelling(arg.annotation.value, owner) for arg in tree.args.args
        if isinstance(arg.annotation, ast.Subscript)
    }
    allocated = {}
    ready = {name for name in known if directions.get(name) != "Out"}
    steps = []
    locations = []

    def view(expr):
        if not isinstance(expr, ast.Name) or expr.id not in known:
            raise ValueError("expected a declared program view")
        return expr.id

    aliases = {}
    constants = {k:v for k,v in symbols.items() if type(v) is int and k not in known}
    def resolve(expr):
        return aliases.get(expr.id,expr) if isinstance(expr,ast.Name) else expr

    # Names for pure shape expressions are lexical abbreviations. Expand
    # them into the existing evaluators, so registration, eager execution
    # and graph capture see identical scalar arguments and allocations.
    extents_by_name = {}

    class ExpandExtents(ast.NodeTransformer):
        def visit_Name(self, node):
            if isinstance(node.ctx, ast.Load) and node.id in extents_by_name:
                return ast.copy_location(copy.deepcopy(extents_by_name[node.id]), node)
            return node

    first = 1 if ast.get_docstring(tree, clean=False) is not None else 0
    for stmt in _unroll(tree.body[first:-1], owner, constants, origin, fn.__name__):
        location = origin.at(stmt, fn.__name__)
        with diagnose(location):
            stmt = ExpandExtents().visit(stmt)
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                dst = stmt.targets[0]
                call = stmt.value
                if isinstance(dst, ast.Name) and dst.id in extents_by_name:
                    raise ValueError("cannot reassign a program extent")
                extent = isinstance(call, (ast.BinOp, ast.Compare, ast.Constant, ast.IfExp)) or (
                    isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                    and call.func.attr in ("dim", "ceildiv"))
                if extent and isinstance(dst, ast.Name) and dst.id not in known:
                    _scalar(call, known, owner)
                    extents_by_name[dst.id] = call
                    continue
                if isinstance(call,ast.Subscript) and isinstance(dst,ast.Name) and dst.id not in known:
                    view(call.value)
                    aliases[dst.id] = call
                    known.add(dst.id)
                    continue
                if (not isinstance(dst, ast.Name) or dst.id in known
                        or not isinstance(call, ast.Call) or call.keywords or len(call.args) != 2):
                    raise ValueError("expected a fresh workspace or output declaration")
                kind = spelling(call.func, owner)
                dtype_node = call.args[0]
                if isinstance(dtype_node, ast.Attribute) and dtype_node.attr == "dtype":
                    from .unified.program import storage_dtype
                    slot = view(dtype_node.value)
                    dtype = lambda values, slot=slot: storage_dtype(values[slot])
                else:
                    dtype = symbols.get(dtype_node.id) if isinstance(dtype_node,ast.Name) else spelling(dtype_node, owner)
                shape = call.args[1]
                if kind not in ("workspace", "output", "saved") or not (callable(dtype) or dtype in DTYPES):
                    raise ValueError("invalid program allocation")
                extents = (tuple(_scalar(x, known, owner) for x in shape.elts)
                           if isinstance(shape, ast.Tuple) else _view_shape(shape, known, owner))
                known.add(dst.id)
                allocated[dst.id] = kind
                locations.append(location)
                steps.append(("allocate", dst.id, dtype, extents))
                continue
            if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
                raise ValueError("program control and kernel call order must be static")
            call = stmt.value
            if call.keywords:
                raise ValueError("use declaration order for program calls")
            if isinstance(call.func,ast.Attribute) and spelling(call.func,owner)=="require":
                condition, = call.args
                locations.append(location)
                steps.append(("require",_scalar(condition,known,owner)))
                continue
            if isinstance(call.func, ast.Attribute) and spelling(call.func, owner) == "fill":
                if len(call.args) != 2:
                    raise ValueError("fill requires a view and a scalar")
                dst = view(call.args[0])
                if directions.get(dst) == "In":
                    raise ValueError(f"fill cannot write read-only input {dst}")
                ready.add(dst)
                locations.append(location)
                steps.append(("fill", dst, _scalar(call.args[1], known, owner)))
                continue
            callee = symbols.get(call.func.id) if isinstance(call.func, ast.Name) else None
            if not isinstance(callee, Definition):
                raise ValueError("program call requires a statically named author kernel")
            kernel = ast.parse(callee.source).body[0]
            formals = signature(kernel, dict(callee.symbols), callee.origin)
            missing = formals[len(call.args):]
            defaults = dict(callee.defaults)
            if len(call.args) > len(formals) or any(spec["name"] not in defaults for spec in missing):
                raise ValueError(f"{callee.name}: kernel call arity mismatch")
            operands, writes = [], []
            for spec, arg in zip(formals, call.args):
                direction = spec["direction"]
                if direction == "Scalar":
                    operands.append(_scalar(arg, known, owner))
                    continue
                arg = resolve(arg)
                sliced = isinstance(arg,ast.Subscript)
                slot = view(arg.value if sliced else arg)
                storage = ast.unparse(arg) if sliced else slot
                if direction != "Out" and slot not in ready and storage not in ready:
                    # A workspace has a fresh allocation. Never extend this proof
                    # to overlapping slices or to another argument of this call.
                    refs = (n.id for actual in call.args for n in ast.walk(resolve(actual))
                            if isinstance(n, ast.Name))
                    if not (direction == "InOut" and allocated.get(slot) == "workspace"
                            and not sliced and sum(ref == slot for ref in refs) == 1
                            and _defines_before_read(kernel, spec)):
                        raise ValueError(f"{callee.name}: read before initialization of {slot}")
                if direction != "In":
                    if directions.get(slot) == "In":
                        raise ValueError(f"{callee.name}: cannot write read-only input {slot}")
                    writes.append(storage)
                operands.append(_view_slice(arg,known,owner) if sliced else slot)
            for spec in missing:
                value = defaults[spec["name"]]
                operands.append(lambda env, value=value: value)
            locations.append(location)
            steps.append(("call", callee, tuple(operands)))
            ready.update(writes)

    last = tree.body[-1]
    with diagnose(origin.at(last, fn.__name__)):
        if not isinstance(last, ast.Return):
            raise ValueError("a program must end by returning its output views")
        multiple = isinstance(last.value, ast.Tuple)
        def returned(e):
            if isinstance(e,ast.Call) and spelling(e.func,owner)=="saved" and not e.keywords:
                arg, = e.args
                name = view(arg)
                if allocated.get(name) != "workspace":
                    raise ValueError("saved expects a workspace")
                allocated[name] = "saved"
                return name
            return view(e)
        returns = tuple(returned(e) for e in (last.value.elts if multiple else (last.value,)))
        if not returns or any(r not in ready or allocated.get(r) == "workspace" for r in returns):
            raise ValueError("return requires initialized outputs or caller views")
        return Program(fn.__name__, sig, tuple(steps), returns, multiple,
                       tuple(r for r in returns if allocated.get(r)=="saved"), tuple(locations))


class ProgramKernel(TorchDispatch):
    def __init__(self, compiler, definition, backend, *, math_options=None, tuning=None,
                 program_fusion=True, planned=None):
        from .compiler import Kernel, _disjoint_storages, _fast_arg_token

        self.compiler = compiler
        self.definition = definition
        self._policy = (math_options, tuning)
        self._sharing = ()
        self._tile_limit = None
        self.views = compiler.runtime("kir", "binding.views")
        self.disk_cache = compiler.runtime("kir", "cache.disk")
        self.sequence = compiler.runtime("kir", "binding.sequence")
        target = compiler.runtime(backend, "binding.target").Target
        self.submit = target.submit
        self.empty_output = getattr(target, "empty_output", None)
        # Count actual call sites. Allocations add no device work, fills do.
        actions = [step[0] for step in definition.steps if step[0] in ("fill", "call")]
        self.program_search = None
        if actions != ["call"] and tuning not in ("launch", False):
            if "call" in actions:
                self.program_search = self.sequence.policy(tuning, calls=actions.count("call"))
                # A member exposes its legal pairs to the complete plan. Keep
                # automatic cost pruning when the caller supplied no override.
                if tuning is not None:
                    tuning = {"budget": self.program_search["budget"]}
            elif tuning is not None:
                raise ValueError("program tuning requires a kernel call")
        self.kernels = {
            s[1]: Kernel(compiler, s[1], backend, math_options=math_options, tuning=tuning,
                         program_member=self.program_search is not None,
                         program_fusion=False,
                         planned=planned[s[1]] if planned is not None else None)
            for s in definition.steps if s[0] == "call"
        }

        self.backend = backend
        if program_fusion and getattr(target, "shared_panel_limit", None):
            from .program_plan import candidate
            if candidate(definition, self.kernels, compiler.configuration, backend, math_options):
                self._tile_limit = target.shared_panel_limit
                self._programs = {}
        self._fast_table = {}
        self._param_names = tuple(definition.signature.parameters)
        # Bind trailing positional defaults once. Keyword-only, variadic
        # and mixed invocations still use the full signature binder.
        params = tuple(definition.signature.parameters.values())
        self._suffixes = {}
        if all(p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in params):
            for pos in reversed(range(len(params))):
                if params[pos].default is inspect.Parameter.empty:
                    break
                self._suffixes[pos] = tuple(p.default for p in params[pos:])
        self._cpu = backend in ("mojo", "rvv")
        self._arg_token = _fast_arg_token
        self._disjoint = _disjoint_storages
        self._alloc_returns = ()
        self._first_non_out_tensor_pos = None
        self._init_dispatch()

    def _build_torch_op(self):
        from .torch_ops import build_program_torch_op
        op, self._alloc_returns = build_program_torch_op(self)
        return op

    def _physical(self, args, kwargs):
        if self._tile_limit is None:
            return self
        bound = self.definition.signature.bind(*args, **kwargs)
        bound.apply_defaults()
        # Exported dynamic programs and unbound views still use the ordinary
        # binder, whose diagnostics and symbolic checks are authoritative.
        key = []
        for v in bound.arguments.values():
            if type(v) in (bool, int, float):
                key.append((type(v), v))
            elif hasattr(v, "shape") and hasattr(v, "dtype") and all(type(n) is int for n in v.shape):
                key.append((str(v.dtype), tuple(v.shape)))
            else:
                return self
        key = tuple(key)
        if key not in self._programs:
            from .program_plan import share_reductions
            plan = share_reductions(self.compiler, self.definition, bound, self._tile_limit)
            if plan:
                definition, planned, evidence = plan
                math_options, tuning = self._policy
                physical = ProgramKernel(self.compiler, definition, self.backend,
                                         math_options=math_options, tuning=tuning,
                                         program_fusion=False, planned=planned)
                physical._sharing = (evidence,)
                self._programs[key] = physical
            else:
                self._programs[key] = None
        return self._programs[key] or self

    def bind(self, *args, **kwargs):
        """Resolve author slots once for inspection, member replay or a full launch."""
        bound = self.definition.signature.bind(*args, **kwargs)
        bound.apply_defaults()
        values = dict(bound.arguments)
        inputs = [v for v in values.values() if not _is_host_scalar(v)]
        if not inputs:
            raise ValueError("program requires a view to identify the execution device")
        device = self.views.inspect(inputs[0]).device
        if any(self.views.inspect(v).device != device for v in inputs[1:]):
            raise ValueError("program inputs span devices")
        allocator = self.views.adapter(inputs[0])
        steps = []
        for kind, name, actual, *site in self.definition.walk(
            values, lambda shape, dtype: self.views.allocate(
                allocator, shape, dtype, device, self.empty_output), with_locations=True
        ):
            if kind=="fill":
                steps.append((name,self.sequence.Fill(*actual)))
            else:
                kernel = self.kernels[name]
                ins = tuple(actual[i] for i in kernel._non_out_indices)
                outs = tuple(actual[i] for i in kernel._out_indices)
                steps.append((name.name,BoundMember(kernel,ins,outs,site[0])))
        result = tuple(values[n] for n in self.definition.returns)
        return tuple(steps), result if self.definition.multiple else result[0]

    def prepare(self, *args, **kwargs):
        from .completion import Completion

        physical = self._physical(args, kwargs)
        if physical is not self:
            return physical.prepare(*args, **kwargs)
        steps, result = self.bind(*args, **kwargs)
        device = self.views.inspect(result[0] if isinstance(result, tuple) else result).device
        calls = [member.prepare() if isinstance(member, BoundMember) else member for _, member in steps]
        labels = [name for name, _ in steps]
        prepared = self.sequence.PreparedSequence(
            calls, labels, result, device, self.submit, Completion
        )
        prepared.sharing = self._sharing
        if self.sequence.enabled(self.program_search):
            return self.sequence.ProgramSearch(prepared, self.program_search)
        return prepared

    def run(self, *args, **kwargs):
        if not kwargs and len(args) in self._suffixes:
            args = args + self._suffixes[len(args)]
        elif kwargs or len(args) != len(self._param_names):
            bound = self.definition.signature.bind(*args, **kwargs)
            bound.apply_defaults()
            args, kwargs = bound.args, bound.kwargs
        if not kwargs:
            tokens = []
            tensors = []
            is_torch = None
            can_fast = True
            for v in args:
                tok = self._arg_token(v)
                if tok is None:
                    can_fast = False
                    break
                tokens.append(tok)
                if tok[0] not in (int, float):
                    t_flag = tok[0].__module__ == "torch"
                    if is_torch is not None and is_torch != t_flag:
                        can_fast = False
                        break
                    is_torch = t_flag
                    tensors.append(v)
            if can_fast and is_torch is not None and self._disjoint(tensors, is_torch):
                import os

                cpu_tok = (
                    (tuple(sorted(os.sched_getaffinity(0))), os.environ.get("INTENT_CPU_THREADS"))
                    if self._cpu
                    else None
                )
                fkey = (cpu_tok, os.environ.get("INTENT_AUTOTUNE"), tuple(tokens))
                fast = None if self.disk_cache.always_compile() else self._fast_table.get(fkey)
                if fast is not None:
                    return fast(args)
            else:
                fkey = None
        else:
            fkey = None

        prepared = self.prepare(*args, **kwargs)
        prepared.execute()
        res = prepared.result()

        if fkey is not None:
            runner = self._physical(args, kwargs)._build_fast_runner(args, prepared, fkey[0])
            if runner is not None:
                self._fast_table[fkey] = runner
        return res

    def _build_fast_runner(self, sample_args, prepared, cpu_key):
        # Validate leading input conditions on every replay. A later guard
        # can depend on a workspace, so keep the full bind-before-launch path.
        checks = []
        for index, (step, location) in enumerate(self.definition.located_steps()):
            if step[0] == "require":
                if index != len(checks):
                    return None
                checks.append((step[1], location))
        steps_meta, _ = self.bind(*sample_args)
        if len(steps_meta) != len(prepared.steps):
            return None
        for (_, member), call in zip(steps_meta, prepared.steps):
            if isinstance(member, BoundMember) and (
                not hasattr(call, "launch_bound")
                or "views" in call.artifact.data["domain"]
            ):
                return None

        param_names = tuple(self.definition.signature.parameters)
        first_tensor_idx = next(
            i for i, v in enumerate(sample_args) if type(v) not in (int, float)
        )
        is_torch = type(sample_args[first_tensor_idx]).__module__ == "torch"
        if is_torch:
            import torch

            capturing = (
                getattr(sample_args[first_tensor_idx].device, "type", None) == "cuda"
                and torch.cuda.is_current_stream_capturing()
            )
            if capturing:
                return None
            torch_views = self.views.torch_views
        else:
            torch_views = None

        exec_plan = []
        call_iter = iter(prepared.steps)
        sample_bound = dict(zip(param_names, sample_args))
        for step, _ in self.definition.located_steps():
            if step[0] == "require":
                continue
            if step[0] == "allocate":
                _, name, _, _ = step
                sh, dtype = allocation(step, sample_bound)
                dt = torch_views.torch_dtype(dtype) if is_torch else dtype
                placeholder = (
                    self.views.torch_views.allocate(sh, dtype, sample_args[first_tensor_idx].device)
                    if is_torch
                    else self.views.numpy_views.allocate(sh, dtype, "cpu")
                )
                sample_bound[name] = placeholder
                exec_plan.append(("alloc", name, sh, dt, placeholder))
            elif step[0] == "fill":
                _ = next(call_iter)
                exec_plan.append(("fill", step[1], step[2]))
            else:
                call_obj = next(call_iter)
                operands = self.kernels[step[1]].runtime_values(step[2])
                if (not call_obj.batch_shapes and len(operands) >= 2 and
                        all(isinstance(v, str) for v in operands)):
                    # Resolve named operands against this invocation's live
                    # environment. Keep allocations, checks and step order.
                    launch = call_obj.launch_bound
                    if cpu_key is not None and hasattr(call_obj, "_replay_for_scope"):
                        launch = call_obj._replay_for_scope(cpu_key)
                        if launch is None:
                            return None
                    exec_plan.append(("views", launch, operator.itemgetter(*operands)))
                else:
                    exec_plan.append(("call", call_obj, operands, self.kernels[step[1]]))

        returns = self.definition.returns
        multiple = self.definition.multiple
        np_views = self.views.numpy_views

        def run_fast(call_args):
            dev = call_args[first_tensor_idx].device if is_torch else "cpu"
            env = dict(zip(param_names, call_args))
            for condition, location in checks:
                with diagnose(location):
                    if not condition(env):
                        raise ValueError("program precondition failed")
            for item in exec_plan:
                kind = item[0]
                if kind == "alloc":
                    _, name, sh, dt, _ = item
                    if is_torch:
                        empty = self.empty_output or torch.empty
                        env[name] = empty(sh, dtype=dt, device=dev)
                    else:
                        env[name] = np_views.allocate(sh, dt, "cpu")
                elif kind == "fill":
                    _, dst_name, val_fn = item
                    dst = env[dst_name]
                    val = val_fn(env)
                    if is_torch:
                        self.views.torch_views.fill(dst, val)
                    else:
                        np_views.fill(dst, val)
                elif kind == "views":
                    _, launch, take = item
                    launch(take(env))
                else:
                    _, call_obj, operands, kernel = item
                    vals = tuple(
                        env[op] if isinstance(op, str) else op(env) for op in operands
                    )
                    call_obj.launch_bound(kernel._logical_views(vals, call_obj.batch_shapes))
            return tuple(env[r] for r in returns) if multiple else env[returns[0]]

        return run_fast

    def warmup(self, *args, **kwargs):
        """Compile and warm all program steps without mutating caller inputs."""
        bound = self.definition.signature.bind(*args, **kwargs)
        bound.apply_defaults()
        safe_args = []
        for v in bound.args:
            if hasattr(v, "clone"):
                safe_args.append(v.clone())
            elif hasattr(v, "copy") and not isinstance(v, (int, float)):
                safe_args.append(v.copy())
            else:
                safe_args.append(v)
        safe_kwargs = {
            k: (
                v.clone()
                if hasattr(v, "clone")
                else (v.copy() if hasattr(v, "copy") and not isinstance(v, (int, float)) else v)
            )
            for k, v in bound.kwargs.items()
        }
        self.run(*safe_args, **safe_kwargs)
        prepared = self.prepare(*safe_args, **safe_kwargs)
        prepared.execute()
        dev_type = getattr(prepared.device, "type", None)
        if dev_type in ("cuda", "mlu"):
            import torch

            getattr(torch, dev_type).current_stream(prepared.device).synchronize()
        return prepared

    def __call__(self, *args, **kwargs):
        if not kwargs and len(args) in self._suffixes:
            args = args + self._suffixes[len(args)]
        elif kwargs or len(args) != len(self._param_names):
            bound = self.definition.signature.bind(*args, **kwargs)
            bound.apply_defaults()
            args, kwargs = bound.args, bound.kwargs

        if (
            not kwargs
            and len(args) == len(self._param_names)
            and self._needs_torch_dispatcher(args)
        ):
            alloc_res = self._torch_op(*args)
            if self._alloc_returns == self.definition.returns:
                return alloc_res
            alloc_seq = (
                ()
                if not self._alloc_returns
                else (
                    (alloc_res,)
                    if len(self._alloc_returns) == 1
                    else tuple(alloc_res)
                )
            )
            alloc_iter = iter(alloc_seq)
            param_map = dict(zip(self._param_names, args))
            full = tuple(
                param_map[r] if r in param_map else next(alloc_iter)
                for r in self.definition.returns
            )
            return full if self.definition.multiple else full[0]
        return self.run(*args, **kwargs)


@dataclass(frozen=True)
class BoundMember:
    kernel: object
    inputs: tuple
    outputs: tuple
    location: object = None

    def prepare(self, *, artifact_file=None):
        try:
            return self.kernel.prepare(*self.inputs, outputs=self.outputs, artifact_file=artifact_file)
        except (ValueError, TypeError) as exc:
            if self.location is None:
                raise
            error_type = AuthorTypeError if isinstance(exc, TypeError) else AuthorError
            raise error_type(f"{exc}\n{self.location.excerpt()}") from exc
