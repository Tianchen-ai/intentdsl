# IntentDSL language and execution

[API reference](../python/intentdsl/authoring.md) · [Algorithms](../examples/README.md) · [Compiler architecture](architecture.md)

## Core forms

The following grammar describes the subset used in the examples. Names stand for the Python spelling in the corresponding definition. A view is a typed reference to storage. An expression computes a value. A domain gives the logical coordinates on which that value depends.

```text
definition ::= kernel signature block | fn parameters block | program parameters calls
argument   ::= direction [ element, shape ] | scalar | constexpr
direction  ::= In | Out | InOut
element    ::= concrete_dtype | dtype_parameter
shape      ::= ( [leading_pack,] extent* )
extent     ::= integer | extent_name
statement  ::= name = value | view[indices] = value | effect
             | for name in traversal block | if predicate block [else block]
traversal  ::= parallel(domain) | ordered(extent) | static_range(extent)
value      ::= scalar | view[indices] | operation(values) | record(fields)
             | reduction | prefix | region_fold | region_scan
calls      ::= allocations and ordered kernel calls with explicit results
```

The compiler specializes the restricted Python body. A helper marked `@I.fn` may return a value. A kernel marked `@I.kernel` publishes its results through output arguments. A program marked `@I.program` specifies allocations and multiple calls. Device operations may expand into several launches within a call.

### What changes between bindings?

In `I.In[T, ("*B", "N")]`, N is one extent. A leading pack *B binds zero or more batch extents. With `T = I.DType("T", floating=True)`, a vector of seven FP16 values binds *B to the empty tuple. A tensor of shape (2, 3, 7) in FP32 binds *B to (2, 3) and T to FP32. The element type and batch tuple must match every other occurrence in that binding.

An annotation such as `I.In[I.f16, ("M", "N")]` always has two axes. Named sizes can change. The leading pack provides a restricted form of rank polymorphism. The binder expands it into a concrete rank. Target types, capacities and supported operations constrain which specializations can execute. A constexpr argument selects a specialization. Offsets and indices carried in tensors can change within the execution of a bound program.

[Signature binding](../python/intentdsl/signature.py) · [Positive and conflicting bindings](../test/kir/test_generic_signature.py)

### Effects and collisions

| Form | Programmer supplies | Enforced condition or consequence |
| --- | --- | --- |
| `I.In`, `I.Out`, `I.InOut` | Read, write, or update direction | The frontend checks access direction. The runtime checks writable storage, shape, type and prohibited overlap. |
| `I.parallel` | Independence across iterations | The compiler may schedule iterations in any order. An indirect index is not a proof of distinct destinations. |
| `I.gather` | Coordinates and an active mask | Inactive accesses use the fill value. Mask the access itself. A later `I.select` evaluates its operands. |
| `I.scatter_unique` | In-bounds distinct active destinations | A repeated active destination violates the precondition. Dynamic index values are not exhaustively inspected. |
| `I.scatter_reduce` | A permitted collision rule and initial value | Contributions meeting at an address combine according to that rule. |
| `I.buffer`, `I.workspace` | Initial value or defining write before a read | A workspace may be shared across explicit calls subject to effect and initialization checks. |

For destinations [2, 2, 5] and values [3, 4, 6], a zero-initialized additive scatter contributes 7 at index 2 and 6 at index 5. A unique scatter cannot represent this update. See [histogram and indexed addition](../examples/indexing/ops.py), [runtime view checks](../python/intentdsl/runtime/kir/binding/views.py) and [workspace tests](../test/kir/test_workspace_reads.py).

## Regions and composition

Let R be an ordered region of the aligned source tuple, and X the explicit operands shared by its regions. For [causal attention](../examples/attention/online.py), the source consists of key rows, value rows and absolute key coordinates. X consists of the query rows, absolute query coordinates and scale. Changing R changes which source members are visited. X remains fixed.

Let S be the summary type, H the incoming state type and Y(R) an output covering the region. The shorthand below writes each tuple as one argument. The concrete callback receives its components in order.

```text
summarize : (R, X) -> S
combine   : (S, S) -> S                     identity e : S
apply     : (S, H) -> H                     initial  h : H
emit      : (R, H, X) -> Y(R)
fold      : (source, X) -> S
scan      : (source, X, h) -> (Y(source), H)
```

For adjacent regions A and B the author supplies the following laws. Here ++ concatenates regions in order, F is summarize, and * denotes combine.

```text
F(A ++ B, X) = F(A, X) * F(B, X)
e * a = a * e = a
apply(e, h) = h
apply(a * b, h) = apply(b, apply(a, h))
emit(A ++ B, h, X) = emit(A, h, X) ++ emit(B, apply(F(A, X), h), X)
```

A region fold returns the summary. A region scan also publishes the segment outputs and final state. The scan identity is a neutral transition, which can differ from the initial state. The [linear scan](../examples/recurrences/segments.py) uses a zero matrix as the transition identity and accepts a separate initial matrix.

The [frontend](../python/intentdsl/unified/algebra.py) forms the typed regions. The [canonical verifier](../levels/algorithm/kir/ir/Canonical.cpp) checks aligned source axes, arguments, yields, summary and state types and the emitted axis. These checks cannot prove the equations for arbitrary helper bodies. Compare a whole region with split evaluations on a short input. Include both empty sides, different maxima and a nonzero incoming state.

| Primitive | Permitted change under the numerical contract |
| --- | --- |
| `I.reduce` | A commutative, associative merge may be regrouped and permuted. Apply the seed once. |
| `I.scan` | Preserve each required prefix, its direction and its inclusion rule. |
| `I.region_fold` | Regroup adjacent summaries. Permutation requires separate authorization. |
| `I.region_scan` | Compose transitions in order and preserve each emission. |
| `I.ordered` | Preserve the carried dependence at every step. Independent columns can still run together. |

For example, doubling then incrementing yields 2x + 1. Incrementing then doubling yields 2x + 2. Composition is associative, but accumulating alternate lanes first can change the answer. Run [check_summary.py](../examples/check_summary.py) to see both cases.

## The fifth output of online attention

The [author program](../examples/attention/interval_mass.py) returns a value vector, entropy, two power sums and the mass assigned to a selected interval. Each valid score z is in base-two units. Relative to a local maximum m, its weight is 2^(z−m). At a new peak M the entire local weight vector scales by r = 2^(m−M).

| Field in the local state | Contribution in the new frame |
| --- | --- |
| Denominator, value numerator, selected mass | Multiply by r |
| Sum of squared or cubed weights | Multiply by r² or r³ |
| Centered first moment C with denominator Z | r × (C + (m−M) × Z) |

After the two partial states are expressed in the same frame, add their corresponding contributions. Membership in the interval filters the selected numerator only. With 257 equal scores and [47, 138), the answer is 91/257. Empty blocks have an explicit validity bit. The finite-score identity does not by itself define NaN or infinity handling. The [statistic programs](../examples/attention/statistics.py) expose membership-based and peak-based validity explicitly.

The [shared analysis](../levels/structured/shared/analysis/NormalizedMoment.cpp) follows the expression dependencies of the summary. It needs a recognized change of frame and the corresponding numerical permissions. A general type-correct callback does not automatically qualify for a joint matrix update.

## From an author definition to a target program

From a source checkout after installing the compiler, run `python examples/trace_fold.py --emit build/attention`. The script binds (batch, heads, length, width) = (1, 2, 257, 64) and inspects three definitions on five example target profiles. Open `build/attention/triton/interval_mass/` to inspect the five-output case.

1. In `kir@canonical.mlir`, find the region fold, its two tensor contractions, the selected weight reduction and the merge. The source locations refer to the author program.
2. On the GPU, `block@segments.mlir` records owners, tile products, transfers and a segment pipeline. The same causal condition can eliminate completely inactive panels. A diagonal or tail panel still needs a mask.
3. In `triton@fragments.mlir` or `cutile@fragments.mlir`, locate the local product operations. In the kernel, distinguish score formation from the weighted-value product. Multiple static instructions can implement a loop and its boundary.
4. On the CPU paths, inspect `cpu@panels.mlir` and `cpu@vectorized.mlir` for a segment panel and its contractions. BANG C represents explicit local transfers and panel operations in `dsa@supplied.mlir`.
5. Read `plan.json` for the selected structure and its resource inputs. A generated program still needs a downstream compiler and a compatible device.

For execution, [trace_attention.py](trace_attention.py) binds a real device, compiles and compares all outputs with a dense calculation. The [SM90 example](inspect_gpu_product.py) holds the outer program fixed while changing the local implementation. Its [legality pass](../exits/triton/transforms/PairedMma.cpp), [typed binding](../exits/triton/ir/Implementations.cpp) and [Gluon implementation](../python/intentdsl/runtime/triton/kernels/paired_mma.py) show where an expert can specify a warp layout, shared memory and waits. No device-specific control appears in the author fold.
