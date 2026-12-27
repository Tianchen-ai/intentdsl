# Tensor authoring

A kernel declares its inputs, effects and result shapes. The compiler owns the
launch geometry and physical storage. A Python caller chooses the backend.

## Views and values

An `I.In` view can be read. An `I.Out` view receives writes. Use a local
expression for a value that is needed both as an output and as input to a later
calculation. Use `I.InOut` for storage that must be read and updated, and pass
the actual tensor as an argument. The caller receives all output and in-place
tensors in declaration order.

Omit `outputs` to allocate all `I.Out` views. To reuse only some buffers,
pass one slot per `I.Out` in declaration order. For example,
`left, right = kernel(x, outputs=(None, target))` allocates a fresh left
result and writes the right result into `target`. The shape and device of
each missing view must be inferable. A full positional call also accepts
`None` in an `I.Out` slot. An `I.InOut` slot always requires a tensor.

Use `x[()]` for a scalar tensor, `x[:]` for a vector and `x[:, :]` for a
matrix. Typed views and tensor values are distinct. An entire input view in
an elementwise operation or contraction denotes the value read at that point.
The compiler preserves snapshots across writes. A large snapshot with no
supported storage plan can be rejected during lowering.

A closed expression such as `I.f32(math.sqrt(2.0) ** -1)` uses binary64
literal arithmetic and converts the result once. Import Python's `math`
module to use its constants `pi`, `e`, `tau` and supported unary functions
on numeric literals. Use `I.sqrt`, `I.exp` and other DSL operations for
runtime scalars and tensors.

## Contractions

The following example applies a bank of filters to a batch of signals.
Each output position reduces over channels and five neighboring samples.

```python
import intentdsl as I

@I.kernel
def filters(x: I.In[I.f32, (2, 4, 128)],
            weights: I.In[I.f32, (32, 4, 5)],
            y: I.Out[I.f32, (2, 32, 128)]):
    neighborhoods = I.unfold(x, (5,), padding=2)
    y[:, :, :] = I.einsum("bctk,fck->bft", neighborhoods, weights, acc=I.f32)
```

`I.unfold` retains the position axes and appends the tap axes. The position
extent is `floor((length + 2*padding - dilation*(size-1) - 1)/stride) + 1`.
The default axes are the last `len(sizes)` axes. Reads outside the original
extent supply zero. Logical windows need no author-allocated patch matrix.
The operand can also be a slice or a computed tensor. Padding is relative
to the selected region, including a subrange of the input. For example,
`I.unfold(I.cos(x[:]), (3,), padding=1)` supplies zero for an invalid tap.
The cosine applies only to values inside the source tensor.

For a window at position p, tap j reads
`p * stride + j * dilation - padding`. With step 2 and padding 3 the
first tap visits -3, -1, 1, 3 and so on. Its first valid sample is 1.
Clamping to 0 would change the signal. The [window analysis](../levels/structured/shared/analysis/WindowProduct.cpp)
extracts both coefficients from the index operations and checks the
first and last addresses on each axis before scheduling a dense panel.
The [sampling tests](../test/kir/test_projection_transfer.py) cover a
decimated signal and an image with different row and column spacing.

`I.einsum` accepts a two-operand contraction with an explicit output. Each
term uses one distinct ASCII letter per axis. Shared letters have equal
extents. A shared letter in the output denotes a batch axis. The remaining
shared letters are contracted, with at least one contraction required.
Every unshared letter must appear in the output. Diagonals, implicit
broadcasting and ellipses are outside this interface.

In the example, `c` and `k` are the contraction axes. The equivalent positional
form is `I.contract(neighborhoods, weights, axes=((1, 3), (1, 2)), acc=I.f32)`
followed by `I.transpose(value, (0, 2, 1))`. Both spellings build the same
typed contraction and use the same numerical permissions.

## Reductions and indexing

A scalar subscript of type `I.i32` or `I.i64` has the same meaning as
an explicit `I.cast(i, I.index)`. Negative scalar positions count from
the end. Coordinate arrays for indirect access still require index
elements. An array read grants no uniqueness guarantee for a write.

`I.sum`, `I.mean`, `I.min`, `I.max`, `I.all` and `I.any` take an integer axis
or a tuple of distinct axes. For these six operations a vector has only
one axis, so `I.sum(v)` is equivalent to `I.sum(v, axis=0)` when `v`
has rank one. In a direct assignment to a rank-zero destination,
`out[()] = I.sum(x)` reduces all input axes. This inference also applies
to the other five named reductions. Use explicit axes for intermediate
matrix expressions, scans and reductions with `keepdims`.
Tuple axes are reduced from highest to lowest.
`keepdims=True` preserves singleton dimensions. A mean uses the sum divided
by the product of the reduced extents. An integer input needs a floating
accumulator for a mean, for example `acc=I.f32`.

Use `axis=` for a reduction. With two value operands and no keywords,
`I.max(x, y)` and `I.min(x, y)` are the broadcast operations
`I.maximum(x, y)` and `I.minimum(x, y)`. Spell a positional integer value
with its type, for example `I.max(count, I.i32(0))`, to distinguish it
from a misplaced axis.

`I.arg_reduce.max(v, axis=0)` returns a value and its position along the
operand axis. `I.argmax(v, axis=0)` returns only that position. The minimum
forms are symmetric. The first NaN wins, then the first occurrence under the
requested comparison. Cast the position to the declared integer output type.
For a subrange, add its start if an absolute coordinate is needed. A mask on
a full axis leaves the coordinate system unchanged.

For `I.scatter_unique(out, positions, values, valid=keep)`, each active
source element must have a distinct, in-range destination. Inactive positions
are ignored. Use `I.scatter_reduce` when updates to one cell can coincide.

For indirect loads, pass the input view, one broadcast-compatible coordinate
per axis, a validity mask and a scalar fill to `I.gather`. A select evaluates
both operands, so it cannot guard an invalid load. Use disjoint writes for
`I.parallel`. A recurrence over descending indices can use
`for i in I.ordered(15, -1, -1):`. Private `I.buffer` state must fit the
selected target. The executable cases in `test/author_value_cases.py` cover
both GPU backends and demonstrate in-place and immutable state.
