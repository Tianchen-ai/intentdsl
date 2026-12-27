# Writing IntentDSL programs

Import `intentdsl as I`. A kernel declares what each result means. Choose a
backend when binding it with `I.jit`. The compiler decides which work can share
a tile, how to address the operands, and where intermediate values can live.

## views

`I.kernel` `I.fn` `I.In` `I.Out` `I.InOut` `I.Constexpr` `I.require`

Use a top-level function with explicit directions and dimensions.

```python
@I.kernel
def center(x: I.In[I.f32, ("M", "N")], y: I.Out[I.f32, ("M", "N")]):
    values = x[:, :]
    center = I.mean(values, axis=1, acc=I.f32)
    y[:, :] = values - center[:, None]
```

A shared name denotes an equal extent. Use `x.dim(0)` in the body. A vector has
shape `("N",)` and a scalar tensor has shape `()`. Use `a[()]` for a scalar
tensor. An output view is write-only. A kernel writes its results and has no
return expression. A helper marked with `@I.fn` may return a value. For a
read-modify-write operation pass an `I.InOut` argument. Reads observe the
value at the point of the read, including across subsequent stores.

## types

`I.cast` `I.index` `I.inf` `I.bitcast` `I.DType`

Use `T = I.DType("T", floating=True)` to share a floating element type.
A view `I.In[T, ("*B", "N")]` matches a leading tuple of batch extents
followed by one axis of length N. The tuple can be empty. A second view
using the same T, *B or N must agree on the corresponding binding. Only
one leading pack is allowed. The bound kernel has a concrete rank and
dtype. Keeping the rank fixed and varying N is a different use case.

Use `I.f32(0.5)` or `I.i64(3)` for typed literals and `I.cast(x, I.f32)` for
a conversion. Coordinates use `I.index`. Widen low-precision terms before
arithmetic when the algorithm requires it. Cast to the declared dtype before
publication. Intermediate conversions specify real rounding steps. Dtype
availability and numerical permissions depend on the chosen target.

## layout

`I.reshape` `I.transpose` `I.broadcast` `I.join` `I.full` `I.zeros`

Broadcasting aligns trailing axes. For a vector v, `v[:, None]` is a column
and `v[None, :]` is a row. A reshape preserves linear element order, whereas
`I.transpose(x, (1, 0))` exchanges axes. Equal extents do not establish
orientation. `I.join(a, b, axis=0)` concatenates along an existing axis.
`I.zeros(shape, dtype=I.f32)` and `I.full(shape, scalar, dtype=I.f32)`
create immutable values.

## windows

`I.unfold`

`I.unfold(x, (5,), padding=2)` turns a signal of shape (B, C, T) into a
logical (B, C, T, 5) window. The position axes stay in place. Tap axes are
appended in the order of the specified axes, which default to the trailing
axes. For each window width W, the position count is
`floor((D + 2*padding - dilation*(W-1) - 1)/stride) + 1`.
Padding is zero and relative to the selected region, including a slice or a
computed value. Size, stride, padding and dilation are static. No explicit
patch buffer is required.

## product

`I.matmul` `I.contract` `I.einsum`

`I.matmul(x, y, transpose_rhs=True, acc=I.f32)` contracts (M, K) with
(N, K). For a bank of filters shaped (F, C, 5), express the signal example as
`I.einsum("bctk,fck->bft", windows, filters, acc=I.f32)`. The positional
`I.contract(windows, filters, axes=((1, 3), (1, 2)), acc=I.f32)` produces
(B, T, F) before permutation. A shared label omitted from the output is a
reduction axis. Retained shared labels are batch axes. Each label occurs
once per term, with matching shared extents. Supply two operands and an
explicit result. Diagonals, ellipses and one-sided reductions are unsupported.

## reduction

`I.sum` `I.mean` `I.max` `I.min` `I.all` `I.any` `I.arg_reduce` `I.argmax` `I.argmin`

The six value reductions accept an integer axis or distinct axes in a tuple.
Use `keepdims=True` to retain singleton dimensions. A vector reduction
infers its sole axis. Assignment directly into a rank-zero destination can
infer all axes. Other matrix expressions need explicit axes. Use a floating
accumulator for an integer mean. `I.arg_reduce.max(x, axis=1)` returns
(value, position). The first NaN wins, then the first tie. `I.argmax` returns
only the position. Indices are relative to the reduced operand. Add the
start of a slice once for absolute positions.

When combining a statistic with its input, preserve the axis positions.
For x with shape (3, 4, 5), `s = I.sum(x, axis=(1, 2), keepdims=True)`
has shape (3, 1, 1). Then `x * s` scales each plane independently.

## collectives

`I.reduce` `I.record` `I.scan` `I.cumsum` `I.cummax` `I.region_fold` `I.region_scan`

A permutable reduction requires an associative and commutative merge under
the numerical contract. A scan preserves every requested prefix, including
its direction and inclusivity. Use `I.record` for named summary fields.
A region fold combines adjacent segment summaries in order unless a separate
proof permits permutation. A region scan applies the transformation to the
incoming state and emits each segment in sequence. The author supplies
the summary, combine rule, identity and any required apply and emit functions.

For a fold, check the identity on both sides and compare a whole-region
summary against every split of a short input. For a scan, also check each
emitted prefix with a nonzero incoming state. An associative merge can still
depend on its operand order. Type checking alone cannot prove these laws.

## loops

`I.parallel` `I.ordered` `I.buffer` `I.static_range`

`for i in I.parallel(n)` declares independent work. Use
`for k in I.ordered(n)` when a step needs the previous state.
`I.buffer((n, n), I.f32, init=0.0)` creates mutable private state.
The compiler can parallelize independent regions within an ordered step
after checking their accesses. Storage must fit the selected target.
Keep ordered scalar subtractions when intermediate rounding matters.
Use an explicit reduction when the merge law and numerical contract allow it.
Loop-carried values keep their initial shape and dtype. For an update
with a length-80 vector, initialize the state with
`total = I.zeros((80,), dtype=I.f32)` before entering the loop.

## indexing

`I.domain` `I.indices` `I.gather` `I.scatter_unique` `I.scatter_reduce`

`I.indices(I.domain(0, n))` supplies one-dimensional coordinates.
With signed integers, `%` and `I.rem` take the truncating remainder.
For example, `-1 % 7` inside a kernel gives `-1`. Use
`I.floor_mod(i - shift, n)` for a cyclic coordinate in `[0, n)` when
`n > 0`. A negative subscript wraps at the physical axis length, which
can differ from the length of the cycle.
For indirect access use `I.index` elements. Use
`I.gather(x, (row, col), valid, fill)` to guard invalid addresses. A select
evaluates both operands. Each active destination of `I.scatter_unique` must
be in bounds and distinct. Use `I.scatter_reduce` with an appropriate merge
when multiple writes can meet at one destination.

## arithmetic

`I.select` `I.maximum` `I.minimum` `I.max_num` `I.min_num`

Use `I.select(condition, yes, no)` for compatible values. Use binary
`I.maximum(a, b)` and `I.minimum(a, b)` for broadcast extrema and
`I.max(x, axis=0)` for a reduction. `I.maximum_num` and `I.minimum_num`
ignore a single NaN. A named operation may require a target-specific
dtype or numerical mode.

## program

`I.program` `I.output` `I.workspace` `I.fill` `I.jit` `I.prepare` `I.canonical_ir`

Use `@I.program` for explicit algorithm stages with intermediate state.
Declare output and workspace tensors and call typed kernels in order.
A fresh workspace needs an initial definition. Use a producer with
`I.Out`, an explicit `I.fill`, or a first unconditional whole write to
an unaliased workspace within an `I.InOut` kernel.
A single kernel may itself lower to several physical stages.
Bind the definition with `I.jit(definition, backend="mojo")`. Choose
`tuning=False` for model-only selection or `tuning={"budget": 4}` for
up to four complete candidates. Explicit candidate lists and fixed plans
belong in the tuning configuration. Inspect the algorithm IR with
`I.canonical_ir(definition)`.

## geometry

The lookup tool accepts `view 35 -> 1,5,7,1`, `broadcast 3,1,9 + 4,9`,
`reduce 3,4,5 -> 1,2` and `axes ij -> ji : i*`. The reduction check shows
output shapes with and without retained axes. The last example requests the source coordinates
of a row in the permuted view. A star leaves an axis free. These checks
concern shapes and coordinates. Bounds, aliasing, initialization and
execution legality still depend on the complete program.
