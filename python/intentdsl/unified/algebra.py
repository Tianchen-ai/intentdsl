"""Typed builders for the structural operations. Callbacks use the same lowering as kernel bodies."""

import ast
import json
import math
from .builder import axes, integer
from .shapes import check_reshape, named_contraction, reduction_axes, window_shape
from .types import BOOL, DOMAIN, DTYPES, INDEX, SCALARS, Type, aggregate, broadcast

ALIASES = {
    "where": "select",
    "max_num": "maximum_num",
    "min_num": "minimum_num",
    "min_index": "minimum",
    "max_index": "maximum",
    "and_": "logical_and",
    "or_": "logical_or",
    "not_": "logical_not",
}


class Algebra:
    def as_value(self, operand):
        """Capture a whole-view read at its use, keeping loads explicit in KIR."""
        if operand.ty.kind not in ("view", "buffer"):
            return operand
        shape = operand.ty.shape
        return self.emit("kir." + operand.ty.kind + "_load", [operand],
                         Type(operand.ty.elem, shape),
                         {"layout": json.dumps("a" * len(shape))})

    def dtype(self, n):
        if isinstance(n, ast.Attribute) and n.attr == "dtype":
            return self.expr(n.value).ty.elem
        if isinstance(n, ast.Name) and n.id in self.constexpr:
            return self.constexpr[n.id]
        if isinstance(n, ast.Name) and n.id in self.symbols:
            dtype = self.static(n)
            if dtype in DTYPES.values():
                return dtype
            if dtype in DTYPES:
                return DTYPES[dtype]
            raise ValueError(f"{n.id} is not a bound dtype")
        return DTYPES[self.path(n)]

    def bounds(self, args):
        if len(args) == 1:
            return self.literal(0), args[0], self.literal(1)
        if len(args) == 2:
            return (*args, self.literal(1))
        if len(args) == 3:
            return args
        raise ValueError("expected stop, start/stop or start/stop/step")

    def domain(self, args):
        bounds = self.bounds(args)
        # A specialized extent still describes its original view axis when used
        # as a domain bound. Preserve that relationship for ownership lowering.
        coordinates = []
        for bound in bounds:
            if bound in self.view_axes:
                view, axis = self.view_axes[bound]
                bound = self.emit("kir.dim", [view], INDEX, {"axis": integer(axis)})
            coordinates.append(bound)
        result = self.emit("kir.domain", coordinates, DOMAIN)
        if all(v in self.known_indices for v in bounds):
            values = range(*(self.known_indices[v] for v in bounds))
            self.known_indices[result] = len(values)
            if values.start == 0 and values.step == 1:
                self.unit_domains.add(result)
        return result

    def extent_list(self, n):
        if self.shape_slice(n):
            return self.shape_extents(n)
        if isinstance(n, (ast.Tuple, ast.List)):
            return [self.expr(x, "index") for x in n.elts]
        val = self.expr(n)
        if val.ty.kind != "tuple":
            raise ValueError("shape must be a tuple")
        return [self.field(val, i) for i in range(len(val.ty.fields))]

    def call(self, name, args, kw, expected):
        name = ALIASES.get(name, name)
        if name in ("max", "min") and len(args) == 2 and not kw:
            # Axes are keyword-only. A bare positional integer is often
            # an axis written by accident. Require an explicit value here.
            rhs = args[1].operand if isinstance(args[1], ast.UnaryOp) else args[1]
            if isinstance(rhs, ast.Constant) and type(rhs.value) is int:
                raise ValueError(f"I.{name} requires axis= for reduction or a typed integer operand")
            name = "maximum" if name == "max" else "minimum"
        if name in DTYPES:
            if len(args) != 1 or kw:
                raise ValueError("typed literal or conversion takes one argument")
            return self.map("cast", [self.expr(args[0], DTYPES[name])], DTYPES[name])
        if name in ("cast", "bitcast"):
            return self.convert(name, *args, **kw)
        if name in SCALARS:
            attrs = {}
            for key, node in kw.items():
                if key not in ("approximate", "flush_to_zero") or SCALARS[name][
                    1
                ] not in (
                    "Float",
                    "Number",
                ):
                    raise ValueError(f"{name} does not accept {key}")
                if not isinstance(node, ast.Constant) or type(node.value) is not bool:
                    raise ValueError(f"{key} requires a boolean literal")
                if key == "approximate":
                    flag = "arcp" if name == "fdiv" else "afn"
                    attrs["fastmath"] = (
                        f"#arith.fastmath<{flag if node.value else 'none'}>"
                    )
                else:
                    attrs['"denormal-fp-math"'] = json.dumps(
                        "preserve-sign" if node.value else "ieee"
                    )
            return self.elementwise(name, args, expected, **attrs)
        if name in ("neg_inf", "pos_inf") and not kw:
            return self.literal(
                -math.inf if name == "neg_inf" else math.inf, self.dtype(*args)
            )
        if name == "record" and not args:
            return self.pack(((k, self.expr(v)) for k, v in kw.items()), True)
        if name == "domain" and not kw:
            return self.domain([self.expr(n, "index") for n in args])
        if name == "subregion" and not kw:
            return self.emit(
                "kir.subregion",
                [
                    self.expr(args[0]),
                    *self.bounds([self.expr(n, "index") for n in args[1:]]),
                ],
                DOMAIN,
            )
        if name == "indices" and set(kw) == {"axis"}:
            (source,) = [self.expr(n) for n in args]
            axis = self.static(kw["axis"])
            rank = len(source.ty.shape)
            if not -rank <= axis < rank:
                raise ValueError("axis out of range for indices")
            return self.emit("kir.axis_indices", [source], Type("index", source.ty.shape),
                             {"axis": integer(axis % rank)})
        if name == "indices" and not kw:
            (domain,) = [self.expr(n) for n in args]
            result = self.emit(
                "kir.indices",
                [domain],
                Type("index", (self.known_indices.get(domain, "?"),)),
            )
            if domain in self.unit_domains:
                self.identity_coordinates[result] = 0
            return result
        if name in ("require", "assume_in_bounds") and not kw:
            return self.emit("kir." + name, [self.expr(n) for n in args])
        if name == "buffer":
            return self.buffer(*args, **kw)
        if name in ("full", "zeros", "broadcast", "reshape"):
            return self.shape_op(name, *args, **kw)
        if name == "unfold":
            return self.unfold(*args, **kw)
        if name == "transpose":
            return self.transpose(*args, **kw)
        if name == "join":
            return self.join(*args, **kw)
        if name in ("quantize", "dequantize"):
            return self.record_conversion(name, *args, **kw)
        if name == "quantized_dot":
            return self.record_dot(*args, **kw)
        if name == "scaled_contract":
            return self.scaled(*args, **kw)
        if name == "sparse_contract":
            return self.sparse(*args, **kw)
        if name in ("contract", "matmul"):
            return self.contract(name, *args, **kw)
        if name == "einsum":
            return self.einsum(*args, **kw)
        if name in ("region_fold", "region_scan"):
            return self.segmented(name, *args, **kw)
        if name in ("histogram", "reduce_by_key", "scatter_reduce"):
            return self.keyed(name, *args, **kw)
        if name == "arg_reduce":
            mode = self.static(kw.pop("op"))
            if mode not in ("max", "min"):
                raise ValueError("arg_reduce requires max or min")
            name = "arg_reduce." + mode
        if name in ("argmin", "argmax"):
            pair = self.reduction("arg_reduce." + name[3:], *args, **kw)
            return self.field(pair, 1)
        if name in (
            "reduce",
            "sum",
            "mean",
            "max",
            "min",
            "any",
            "all",
            "scan",
            "cumsum",
            "cummax",
        ) or name.startswith(("reduce.", "arg_reduce.")):
            return self.reduction(name, *args, **kw)
        if name in ("gather", "scatter_unique"):
            return self.indirect(name, *args, **kw)
        if name.startswith("atomic."):
            return self.atomic(name, *args, **kw)
        if name in ("random_bits", "uniform", "random.bits", "random.uniform"):
            return self.random(
                "uniform" if name.endswith("uniform") else "random_bits", *args, **kw
            )
        if name in ("buffer_load", "view_load", "buffer_store", "view_store"):
            base, coordinate, *value = args
            if kw or len(value) != int(name.endswith("store")):
                raise ValueError("invalid view access")
            return self.access(
                ast.Subscript(value=base, slice=coordinate),
                self.expr(value[0]) if value else None,
            )
        raise ValueError(f"unknown canonical operation {name}")

    def convert(self, name, value, dtype, *, saturate=None):
        attrs = (
            {"saturate": str(self.static(saturate)).lower()}
            if saturate is not None
            else {}
        )
        return self.map(
            name, [self.expr(value, self.dtype(dtype))], self.dtype(dtype), **attrs
        )

    def buffer(self, shape, dtype, init=None):
        if isinstance(shape, ast.Attribute) and self.path(shape) in DTYPES:
            shape, dtype = dtype, shape
        dims = self.extent_list(shape)
        elem = self.dtype(dtype)
        ty = Type(elem, tuple(self.known_indices.get(v, "?") for v in dims), "buffer")
        buf = self.emit("kir.buffer", dims, ty)
        if init is not None:
            val = self.expr(init, elem)
            full = self.emit("kir.full", [val, *dims], Type(elem, ty.shape))
            self.emit(
                "kir.buffer_store",
                [buf, full],
                attrs={"layout": json.dumps("a" * len(dims))},
            )
        return buf

    def shape_op(
        self, name, first=None, second=None, *, shape=None, dtype=None, fill=None
    ):
        if name in ("reshape", "broadcast"):
            val = self.as_value(self.expr(first))
            dims = self.extent_list(shape or second)
            elem = val.ty.elem
            if name == "reshape":
                target = tuple(self.known_indices.get(v, "?") for v in dims)
                check_reshape(val.ty.shape, target)
        else:
            dims = self.extent_list(shape or first)
            elem = self.dtype(dtype)
            val = (
                self.literal(0, elem)
                if name == "zeros"
                else self.expr(fill or second, elem)
            )
            name = "full"
        return self.emit(
            "kir." + name,
            [val, *dims],
            Type(
                elem,
                tuple(self.known_indices.get(v, "?") for v in dims),
                "value" if dims else "tensor",
            ),
        )

    def read_origin(self, source):
        """Recover a view only while the full read still names its current value."""
        source = self.readonly_views.get(source, source)
        # The builder invalidates all mutable origins on any view write,
        # including writes through potential aliases. Never cross a block.
        if source in self.local_reads:
            origin, block = self.local_reads[source]
            if block is self.lines:
                return origin
        return source

    def read_base(self, view, operation, *, allow_tensor=False):
        """Recover the addressable base of a full read without moving it past a write."""
        # A full slice made at this use has the same addresses and lifetime
        # as the view. Keep the addressable base for the guarded read.
        if isinstance(view, ast.Subscript):
            key = view.slice
            parts = key.elts if isinstance(key, ast.Tuple) else [key]
            if parts and all(isinstance(x, ast.Slice) and
                             x.lower is x.upper is x.step is None for x in parts):
                source = self.expr(view.value)
                if len(parts) > len(source.ty.shape):
                    raise ValueError(f"too many axes in {operation} view slice")
            elif allow_tensor:
                # An indexed or cropped operand is already a tensor in
                # its own coordinate system. Preserve the read here so
                # taps, including padding, stay within the selected slice.
                source = self.expr(view)
            else:
                raise ValueError(f"{operation} requires an input view or a full slice")
        else:
            source = self.read_origin(self.expr(view))
        if allow_tensor and source.ty.kind == "value" and source.ty.shape:
            return source
        if source.ty.kind != "view":
            raise ValueError(f"{operation} requires an input view")
        return source

    def unfold(self, view, sizes, *, axes=None, stride=None, padding=None, dilation=None):
        """Gather windows from a view or an already computed tensor."""
        source = self.read_base(view, "unfold", allow_tensor=True)
        sizes = self.static(sizes)
        rank = len(source.ty.shape)
        options = (axes, stride, padding, dilation)
        shape, axes, steps, pads, gaps = window_shape(
            source.ty.shape, sizes, *(self.static(v) if v is not None else None for v in options)
        )

        def coordinate(d):
            n = shape[d]
            if type(n) is int:
                extent = self.literal(n)
            else:
                extent = self.dim(source, d)
                if d in axes:
                    i = axes.index(d)
                    delta = 2*pads[i] - gaps[i]*(sizes[i]-1) - 1
                    extent = self.map("add", [extent, self.literal(delta)])
                    extent = self.map("floordiv", [extent, self.literal(steps[i])])
                    extent = self.map("add", [extent, self.literal(1)])
                    self.emit("kir.require", [self.map("gt", [extent, self.literal(0)])])
            domain = self.domain([extent])
            vector = self.emit("kir.indices", [domain], Type("index", (n,)))
            dims = [1] * len(shape)
            dims[d] = n
            logical = [extent if j == d else self.literal(1) for j in range(len(shape))]
            return self.emit("kir.reshape", [vector, *logical], Type("index", tuple(dims)))

        coords = [coordinate(d) for d in range(rank)]
        valid = self.literal(True)
        for i, d in enumerate(axes):
            pos = coords[d]
            tap = coordinate(rank + i)
            if steps[i] != 1:
                pos = self.map("mul", [pos, self.literal(steps[i])])
            if gaps[i] != 1:
                tap = self.map("mul", [tap, self.literal(gaps[i])])
            pos = self.map("add", [pos, tap])
            if pads[i]:
                pos = self.map("sub", [pos, self.literal(pads[i])])
                lo = self.map("ge", [pos, self.literal(0)])
                hi = self.map("lt", [pos, self.dim(source, d)])
                valid = self.map("logical_and", [valid, self.map("logical_and", [lo, hi])])
            coords[d] = pos
        key = self.pack(enumerate(coords)) if rank > 1 else coords[0]
        op = "kir.gather" if source.ty.kind == "view" else "kir.tensor_gather"
        return self.emit(op, [source, key, valid, self.literal(0, source.ty.elem)],
                         Type(source.ty.elem, self.index_shape(source, key)))

    def transpose(self, value, axes=None):
        val = self.as_value(self.expr(value))
        order = (
            tuple(self.static(axes))
            if axes
            else tuple(reversed(range(len(val.ty.shape))))
        )
        return self.permute(val, order)

    def permute(self, val, order):
        order = tuple(axis + len(val.ty.shape) if axis < 0 else axis for axis in order)
        if sorted(order) != list(range(len(val.ty.shape))):
            raise ValueError("invalid transpose permutation")
        ty = Type(val.ty.elem, tuple(val.ty.shape[i] for i in order))
        return self.emit("kir.transpose", [val], ty, {"axes": axes(order)})

    def join(self, *values, axis):
        if len(values) == 1 and isinstance(values[0], ast.Tuple):
            values = values[0].elts
        vals = [self.as_value(self.expr(n)) for n in values]
        if not vals:
            raise ValueError("join requires at least one tensor")
        d = self.static(axis)
        dims = list(vals[0].ty.shape)
        if d < 0:
            d += len(dims)
        if not 0 <= d < len(dims):
            raise ValueError("join axis out of range")
        sizes = [v.ty.shape[d] for v in vals]
        dims[d] = "?" if "?" in sizes else sum(sizes)
        return self.emit(
            "kir.join", vals, Type(vals[0].ty.elem, tuple(dims)), {"axis": integer(d)}
        )

    def record_conversion(self, name, src, *, format, tie_break=None):
        value, fmt = self.expr(src), self.path(format)
        specifications = {
            ("quantize", "q8_k"): ("f32", 256, "ui8", 292),
            ("dequantize", "q4_k"): ("ui8", 144, "f32", 256),
        }
        if (name, fmt) not in specifications:
            raise ValueError(f"{name} has no definition for {fmt}")
        elem, width, result, count = specifications[name, fmt]
        shape = value.ty.shape
        if value.ty.elem != elem or len(shape) not in (2, 3) or shape[-1] != width:
            raise ValueError(f"{fmt} needs complete records with {width} {elem} elements")
        ties = self.static(tie_break) if tie_break is not None else "first"
        if ties not in ("first", "negative") or (name != "quantize" and tie_break is not None):
            raise ValueError("only Q8_K encoding accepts tie_break='first' or 'negative'")
        return self.emit("kir.record_transform", [value], Type(result, (*shape[:-1], count)),
                         {"format": "!kir." + fmt, "prefer_negative": str(ties == "negative").lower()})

    def record_dot(self, weights, activations, *, lhs_format, rhs_format, acc):
        lhs, rhs = self.expr(weights), self.expr(activations)
        if (self.path(lhs_format), self.path(rhs_format), self.dtype(acc)) != ("q4_k", "q8_k", "f32"):
            raise ValueError("expected Q4_K weights, Q8_K activations and an f32 accumulator")
        left, right = lhs.ty.shape, rhs.ty.shape
        if (lhs.ty.elem != "ui8" or rhs.ty.elem != "ui8" or len(left) != 3 or
                len(right) != 3 or left[-1] != 144 or right[-1] != 292 or
                (left[1] != right[1] and "?" not in (left[1], right[1]))):
            raise ValueError("record projection expects [N,G,144] and [M,G,292] byte operands")
        return self.emit("kir.record_dot", [lhs, rhs], Type("f32", (right[0], left[0])),
                         {"lhs_format": "!kir.q4_k", "rhs_format": "!kir.q8_k"})

    def scaled(
        self,
        lhs,
        lhs_scale,
        rhs,
        rhs_scale,
        *,
        lhs_format,
        rhs_format,
        lhs_group_size,
        rhs_group_size,
        reduce=None,
        batch=None,
        acc_dtype=None,
    ):
        if (
            reduce
            and self.static(reduce) != ((1, 0), (2, 1))
            or batch
            and self.static(batch) != ()
        ):
            raise ValueError("scaled contraction pairs group and inner axes")
        left, ls, right, rs = [self.expr(n) for n in (lhs, lhs_scale, rhs, rhs_scale)]
        group = self.static(lhs_group_size)
        if group != self.static(rhs_group_size):
            raise ValueError("scale groups differ")
        acc = self.dtype(acc_dtype) if acc_dtype else "f32"
        attrs = {
            "lhs_format": "!kir." + self.path(lhs_format),
            "rhs_format": "!kir." + self.path(rhs_format),
            "scale_format": "!kir.e8m0",
            "group_size": integer(group),
            "acc": acc,
        }
        return self.emit(
            "kir.tensor_scaled_contract",
            [left, ls, right, rs],
            Type(acc, (left.ty.shape[0], right.ty.shape[-1])),
            attrs,
        )

    def sparse(
        self,
        compressed,
        metadata,
        rhs,
        *,
        format,
        reduce=None,
        batch=None,
        acc_dtype=None,
    ):
        if (
            reduce
            and self.static(reduce) != ((1, 0),)
            or batch
            and self.static(batch) != ()
        ):
            raise ValueError("2:4 contraction compresses the left reduction axis")
        left, meta, right = [self.expr(n) for n in (compressed, metadata, rhs)]
        acc = self.dtype(acc_dtype) if acc_dtype else "f32"
        fmt = (
            self.path(format)
            if isinstance(format, ast.Attribute)
            else self.static(format)
        )
        return self.emit(
            "kir.sparse_contract",
            [left, meta, right],
            Type(acc, (left.ty.shape[0], right.ty.shape[1])),
            {"format": "!kir." + {"2:4": "sparse_2_4"}.get(fmt, fmt), "acc": acc},
        )

    def einsum(self, equation, left, right, *, acc=None):
        """Two operands with explicit output labels. Lower to one existing contraction."""
        spec = self.static(equation)
        l, r = self.as_value(self.expr(left)), self.as_value(self.expr(right))
        plan = named_contraction(spec, l.ty.shape, r.ty.shape)
        dtype = self.dtype(acc) if acc else ("f64" if "f64" in (l.ty.elem, r.ty.elem) else "f32")
        result = self.emit_contract(l, r, plan.left, plan.right, plan.left_batch, plan.right_batch, dtype)
        if plan.permutation == tuple(range(len(plan.shape))):
            return result
        return self.permute(result, plan.permutation)

    def contract(
        self,
        name,
        left,
        right,
        *,
        axes=None,
        batch=None,
        acc=None,
        acc_dtype=None,
        init=None,
        transpose_lhs=None,
        transpose_rhs=None,
        allow_subnormal_ftz=None,
    ):
        l, r = self.as_value(self.expr(left)), self.as_value(self.expr(right))

        def transpose_last(v):
            n = len(v.ty.shape)
            return self.permute(v, [*range(n - 2), n - 1, n - 2])

        if transpose_lhs and self.static(transpose_lhs):
            l = transpose_last(l)
        if transpose_rhs and self.static(transpose_rhs):
            r = transpose_last(r)
        default_acc = "f64" if "f64" in (l.ty.elem, r.ty.elem) else "f32"
        acc = self.dtype(acc or acc_dtype) if acc or acc_dtype else default_acc
        if axes:
            a, b = self.static(axes)
        else:
            if min(len(l.ty.shape), len(r.ty.shape)) < 2:
                raise ValueError("matmul requires matrices")
            a, b = (len(l.ty.shape) - 1,), (len(r.ty.shape) - 2,)
        if batch:
            x, y = self.static(batch)
        elif name == "matmul":
            x, y = tuple(range(len(l.ty.shape) - 2)), tuple(range(len(r.ty.shape) - 2))
        else:
            x, y = (), ()

        return self.emit_contract(l, r, a, b, x, y, acc, init, allow_subnormal_ftz)

    def emit_contract(self, l, r, a, b, x, y, acc, init=None, allow_subnormal_ftz=None):
        from .builder import axes as axis_attr

        def normalized(value, dims):
            n = len(value.ty.shape)
            if not isinstance(dims, (list, tuple)) or not all(
                type(d) is int and -n <= d < n for d in dims
            ):
                raise ValueError("contraction axes must be integer positions within the operand rank")
            return tuple(d % n for d in dims)

        a, b = normalized(l, a), normalized(r, b)
        x, y = normalized(l, x), normalized(r, y)
        if len(a) != len(b) or len(x) != len(y):
            raise ValueError("contraction and batch axes require an equal number of left and right positions")
        if len(set(a + x)) != len(a + x) or len(set(b + y)) != len(b + y):
            raise ValueError("contraction and batch axes must be distinct within each operand")
        dims = tuple(l.ty.shape[i] for i in x)
        dims += tuple(d for i, d in enumerate(l.ty.shape) if i not in (*a, *x))
        dims += tuple(d for i, d in enumerate(r.ty.shape) if i not in (*b, *y))
        attrs = {
            k: axis_attr(v)
            for k, v in zip(
                ("axes_lhs", "axes_rhs", "batch_lhs", "batch_rhs"), (a, b, x, y)
            )
        }
        attrs["acc"] = acc
        if allow_subnormal_ftz is not None:
            value = self.static(allow_subnormal_ftz)
            if type(value) is not bool:
                raise ValueError("allow_subnormal_ftz requires bool")
            attrs['"denormal-fp-math"'] = json.dumps(
                "preserve-sign" if value else "ieee"
            )
        operands = [l, r]
        if init is not None:
            operands.append(self.expr(init, acc))
        return self.emit("kir.tensor_contract", operands, Type(acc, dims), attrs)

    def callback(self, fn, args):
        helper = self.symbols.get(fn)
        if helper is not None:
            return self.inline(helper, args, {})
        return self.map(ALIASES.get(fn, fn), args)

    def segmented(
        self,
        name,
        source,
        *,
        axis,
        summarize,
        combine,
        identity,
        operands=None,
        initial=None,
        initial_state=None,
        apply=None,
        emit=None,
        normalized=None,
    ):
        if initial and initial_state:
            raise ValueError("multiple initial states")
        initial = initial or initial_state
        d = self.static(axis)
        src = [
            self.expr(x)
            for x in (source.elts if isinstance(source, ast.Tuple) else [source])
        ]
        caps = [self.expr(x) for x in operands.elts] if operands else []
        if d < 0:
            d += len(src[0].ty.shape)
        if any(not 0 <= d < len(v.ty.shape) for v in src):
            raise ValueError("region axis out of range")
        ident = self.expr(identity)
        sliced = []
        for v in src:
            dims = list(v.ty.shape)
            dims[d] = "?"
            sliced.append(Type(v.ty.elem, tuple(dims)))

        def region(func, types):
            if isinstance(func, ast.IfExp):
                # Select the author callback at specialization. Dynamic
                # conditions belong inside a region, never in its identity.
                condition = self.static(func.test)
                if type(condition) is not bool:
                    raise ValueError("region callback condition must be a static boolean")
                func = func.body if condition else func.orelse
            callback = self.path(func)
            return self.region(types, lambda *vs: [self.callback(callback, list(vs))])

        summary, (summarized,) = region(summarize, [*sliced, *[v.ty for v in caps]])
        if (ident.ty.kind == "tensor" and not ident.ty.shape and
                summarized == Type(ident.ty.elem)):
            # Reducing the only axis yields a scalar. An empty batch shape
            # passed to full/zeros supplies the corresponding rank-zero tensor.
            ident = self.emit("kir.slice", [ident], summarized, {"layout": json.dumps("")})
        regions = [
            summary,
            region(combine, [ident.ty, ident.ty])[0],
        ]
        args = [*src, *caps, ident]
        out = ident.ty
        if name == "region_scan":
            state = self.expr(initial)
            args.append(state)
            regions.append(region(apply, [ident.ty, state.ty])[0])
            block, (t,) = region(emit, [*sliced, state.ty, *[v.ty for v in caps]])
            regions.append(block)
            dims = list(t.shape)
            dims[d] = src[0].ty.shape[d]
            out = Type(
                "", kind="tuple", fields=((0, Type(t.elem, tuple(dims))), (1, state.ty))
            )
        elif initial or apply or emit:
            raise ValueError("scan callbacks supplied to fold")
        attrs = {"axis": integer(d), "sources": integer(len(src))}
        if normalized is not None:
            permission = self.static(normalized)
            if name != "region_fold" or type(permission) is not bool:
                raise ValueError("normalized must be a static boolean on a region_fold")
            attrs["normalized"] = str(permission).lower()
        return self.emit("kir." + name, args, out, attrs, regions)

    def reduction(
        self,
        name,
        value,
        *,
        axis=None,
        acc=None,
        acc_dtype=None,
        combine=None,
        init=None,
        identity=None,
        inclusive=None,
        reverse=None,
        keepdims=None,
    ):
        source = self.as_value(self.expr(value))
        rank = len(source.ty.shape)
        if axis is Ellipsis and rank:
            # An internal rank-zero result constraint resolves the entire
            # domain. Emit the same reductions as an explicit axis tuple.
            d = tuple(range(rank)) if rank > 1 else 0
        elif axis is None or axis is Ellipsis:
            # A value reduction over a vector has a unique axis. Prefixes,
            # custom merges and indexed results keep their explicit domains.
            if rank != 1 or name not in ("sum", "mean", "max", "min", "all", "any"):
                raise ValueError(f"I.{name} requires an explicit axis")
            d = 0
        else:
            d = self.static(axis)
        multi = isinstance(d, tuple)
        if multi or keepdims is not None:
            if name.split(".")[0] == "arg_reduce" or name.split(".")[-1] not in (
                "sum", "mean", "max", "min", "all", "any"
            ):
                raise ValueError("tuple axes and keepdims require a named value reduction")
        keep = self.static(keepdims) if keepdims is not None else False
        if type(keep) is not bool:
            raise ValueError("keepdims requires a constant bool")
        if multi:
            dims = reduction_axes(rank, d)
        elif type(d) is int:
            dims = (d + rank if d < 0 else d,)
        else:
            raise ValueError("expected an integer axis or nonempty tuple of axes")
        average = name in ("mean", "reduce.mean")
        if average:
            # Keep the sample count in index arithmetic. Multiple axes are
            # summed in the same order as I.sum and rounded only once on
            # division, including when the shape is specialized at a call.
            count = self.dim(source, dims[0])
            for dim in dims[1:]:
                count = self.map("mul", [count, self.dim(source, dim)])
            name = "sum"
        # Define a tuple reduction as nested named folds, highest axis first.
        # No merging, reassociation or reordering permission is introduced.
        for axis_number in sorted(dims, reverse=True):
            source = self._reduce_axis(name, source, axis_number, acc, acc_dtype,
                                       combine, init, identity, inclusive, reverse)
        if average:
            if source.ty.elem not in ("f16", "bf16", "f32", "f64"):
                raise ValueError("mean requires a floating input or floating accumulator")
            divisor = self.map("cast", [count], source.ty.elem)
            source = self.map("fdiv", [source, divisor])
        if not keep:
            return source
        layout = "".join("n" if i in dims else "a" for i in range(rank))
        axes_left = iter(source.ty.shape)
        shape = tuple(1 if ch == "n" else next(axes_left) for ch in layout)
        output = Type(source.ty.elem, shape)
        if not source.ty.shape:
            return self.emit("kir.full", [source, *[self.literal(1) for _ in dims]], output)
        return self.emit("kir.slice", [source], output, {"layout": json.dumps(layout)})

    def _reduce_axis(self, name, source, d, acc, acc_dtype, combine, init, identity,
                     inclusive, reverse):
        prefix = name in ("scan", "cumsum", "cummax")
        opname = name.split(".")[-1]
        custom = name in ("reduce", "scan")
        if not custom and (combine or init or identity):
            raise ValueError(
                "a named reduction already defines its combine and identity"
            )
        if not prefix and (inclusive or reverse):
            raise ValueError("inclusive and reverse apply to scans")
        if acc or acc_dtype:
            source = self.map("cast", [source], self.dtype(acc or acc_dtype))
        elif opname in ("sum", "cumsum"):
            widen = {
                "i8": "i32",
                "i16": "i32",
                "ui8": "ui32",
                "ui16": "ui32",
                "f16": "f32",
                "bf16": "f32",
                "f8E4M3FN": "f32",
                "f8E5M2": "f32",
            }
            if source.ty.elem in widen:
                source = self.map("cast", [source], widen[source.ty.elem])
        elem = source.ty.elem
        if custom:
            if combine is None or not (init or identity) or init and identity:
                raise ValueError("custom reduction requires one identity and a combine")
            ident = self.expr(init or identity, elem)
            fn = self.path(combine)
        else:
            op = {
                "sum": "add",
                "cumsum": "add",
                "max": "maximum",
                "cummax": "maximum",
                "min": "minimum",
                "all": "logical_and",
                "any": "logical_or",
            }[opname]
            if elem == "f8E4M3FN":
                low, high = -448, 448
            elif elem.startswith(("f", "bf")):
                low, high = -math.inf, math.inf
            else:
                signed = not (elem.startswith("ui") or elem == "i1")
                bits = 64 if elem == "index" else int(elem.lstrip("ui"))
                low, high = -(1 << (bits - 1)) if signed else 0, (
                    1 << (bits - int(signed))
                ) - 1
            zero = {
                "add": 0,
                "maximum": low,
                "minimum": high,
                "logical_and": True,
                "logical_or": False,
            }[op]
            ident = self.literal(zero, elem)
            fn = op
        if name.startswith("arg_reduce."):
            return self.arg_reduce(source, d, ident, fn)
        args = [source, ident]
        attrs = {"axis": integer(d)}
        if prefix:
            attrs.update(
                inclusive=str(self.static(inclusive) if inclusive else True).lower(),
                reverse=str(self.static(reverse) if reverse else False).lower(),
            )
        def combine_values(a, b):
            result = self.callback(fn, [a, b])
            if name in ("max", "min") and elem.startswith(("f", "bf")):
                # A hardware maximum may synthesize a canonical NaN. Forward
                # the first NaN operand when reducing in logical order.
                result = self.map("select", [self.map("isnan", [b]), b, result])
                result = self.map("select", [self.map("isnan", [a]), a, result])
            return [result]

        block, _ = self.region([ident.ty, ident.ty], combine_values)
        out = self.reduced_type(source.ty, d, prefix)
        return self.emit(
            "kir.scan" if prefix else "kir.reduce", args, out, attrs, [block]
        )

    def reduced_type(self, ty, d, prefix=False):
        if ty.kind in ("record", "tuple"):
            return Type(
                "",
                kind=ty.kind,
                fields=tuple(
                    (k, self.reduced_type(t, d, prefix)) for k, t in ty.fields
                ),
            )
        if not 0 <= d < len(ty.shape):
            raise ValueError("reduction axis out of range")
        return ty if prefix else Type(ty.elem, ty.shape[:d] + ty.shape[d + 1 :])

    def arg_reduce(self, src, d, identity, fn):
        # Explicit value/index state. Ties choose the lowest logical position.
        indices = self.emit(
            "kir.axis_indices", [src], Type("index", src.ty.shape), {"axis": integer(d)}
        )
        pair = self.pack(enumerate((src, indices)))
        init = self.pack(enumerate((identity, self.literal((1 << 63) - 1))))

        def choose(a, b):
            av, ai = self.field(a, 0), self.field(a, 1)
            bv, bi = self.field(b, 0), self.field(b, 1)
            better = self.map("gt" if fn == "maximum" else "lt", [av, bv])
            tie = self.map(
                "bit_and", [self.map("eq", [av, bv]), self.map("le", [ai, bi])]
            )
            use_a = self.map("bit_or", [better, tie])
            if av.ty.elem.startswith(("f", "bf")):
                an, bn = self.map("isnan", [av]), self.map("isnan", [bv])
                first_nan = self.map(
                    "select", [bn, self.map("le", [ai, bi]), self.literal(True)]
                )
                use_a = self.map("select", [an, first_nan, use_a])
            return [
                self.pack(
                    enumerate(
                        self.map("select", [use_a, l, r])
                        for l, r in ((av, bv), (ai, bi))
                    )
                )
            ]

        block, _ = self.region([init.ty, init.ty], choose)
        return self.emit(
            "kir.reduce",
            [pair, init],
            self.reduced_type(pair.ty, d),
            {"axis": integer(d)},
            [block],
        )

    def keyed(
        self,
        name,
        first,
        second=None,
        third=None,
        *,
        size=None,
        bins=None,
        valid=None,
        combine=None,
        init=None,
        identity=None,
    ):
        scatter = name == "scatter_reduce"
        base = self.expr(first)
        keys = self.expr(second) if scatter else base
        vals = (
            self.expr(third if scatter else second)
            if (scatter or second is not None)
            else self.literal(1, "i32")
        )
        mask = self.expr(valid) if valid else self.literal(True)
        init = (
            self.expr(init or identity, vals.ty.elem)
            if init or identity
            else self.literal(0, vals.ty.elem)
        )
        fn = self.path(combine) if combine else "add"
        block, _ = self.region([init.ty] * 2, lambda a, b: [self.callback(fn, [a, b])])
        args = (
            [base, keys, mask, vals, init]
            if scatter
            else [keys, vals, self.expr(size or bins, "index"), mask, init]
        )
        return self.emit(
            "kir.scatter_reduce" if scatter else "kir.reduce_by_key",
            args,
            None if scatter else Type(init.ty.elem, ("?",)),
            {"axis": integer(0)},
            [block],
        )

    def indirect(self, name, view, indices, *rest, valid=None, fill=None, value=None):
        if name == "gather" and rest:
            if len(rest) != 2 or valid or fill:
                raise ValueError("gather requires indices, valid and fill")
            valid, fill = rest
        elif name == "scatter_unique" and rest:
            if value or len(rest) != 1:
                raise ValueError("scatter_unique requires indices, value and valid")
            (value,) = rest
        base = self.read_base(view, name, allow_tensor=True) if name == "gather" else self.expr(view)
        key, mask = self.expr(indices), self.expr(valid)
        dims = self.index_shape(base, key)
        if name == "gather" and base.ty.kind != "view":
            projection = self.indexed_views.get(base)
            if not projection or (projection[0] not in self.readonly and projection[3] is not self.lines):
                raise ValueError("gather requires an input view or a live indexed view")
            base, layout, fixed, _ = projection
            coordinates = ([self.field(key, i) for i in range(len(key.ty.fields))]
                           if key.ty.kind == "tuple" else [key])
            fixed, free = iter(fixed), iter(coordinates)
            key = self.pack(enumerate(next(fixed) if axis == "i" else next(free)
                                      for axis in layout))
        val = self.expr(fill if name == "gather" else value, base.ty.elem)
        return self.emit(
            "kir." + name,
            [base, key, mask, val],
            Type(base.ty.elem, dims) if name == "gather" else None,
        )

    def index_shape(self, base, key):
        coordinates = (
            [t for _, t in key.ty.fields] if key.ty.kind == "tuple" else [key.ty]
        )
        if len(coordinates) != len(base.ty.shape):
            raise ValueError("each source axis requires an index")
        return broadcast(coordinates, "index").shape

    def atomic(self, name, view, indices, *values, ordering=None, order=None, op=None):
        if ordering and order:
            raise ValueError("multiple atomic orderings")
        ordering = ordering or order
        base, key = self.expr(view), self.expr(indices)
        attrs = {
            "ordering": json.dumps(self.static(ordering) if ordering else "relaxed")
        }
        if op:
            attrs["mode"] = json.dumps(self.static(op))
        dims = self.index_shape(base, key)
        ty = Type(base.ty.elem, dims)
        if name not in (
            "atomic.load",
            "atomic.store",
            "atomic.compare_exchange",
            "atomic.rmw",
        ):
            raise ValueError(f"unknown atomic operation {name}")
        if name.endswith("compare_exchange"):
            ty = Type(
                "",
                kind="record",
                fields=(("old_value", ty), ("success", Type("i1", dims))),
            )
        return self.emit(
            "kir." + name,
            [base, key, *[self.expr(n, base.ty.elem) for n in values]],
            None if name.endswith("store") else ty,
            attrs,
        )

    def random(self, name, seed, counter, dtype=None):
        if dtype and (name != "uniform" or self.dtype(dtype) != "f32"):
            raise ValueError("uniform produces f32 samples")
        s, c = self.expr(seed, "ui64"), self.expr(counter, "ui64")
        return self.emit(
            "kir." + ("philox_uniform" if name == "uniform" else name),
            [s, c],
            Type("f32" if name == "uniform" else "ui32", c.ty.shape),
        )
