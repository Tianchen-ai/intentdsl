# Compiler architecture

IntentDSL separates algorithmic meaning from target execution.

## Canonical intent

The Python surface builds a typed KIR module. KIR retains tensor shapes, owner coordinates, numerical flags, record fields, and explicit region bodies. The compiler validates alias groups, domains, reduction identities, and output ownership before choosing an execution strategy.

### Traversal and numerical permissions

| Primitive | Allowed change under the numerical contract | Required order |
| --- | --- | --- |
| `I.reduce` | Regroup and permute members of a commutative, associative merge | Apply the initial value exactly once |
| `I.scan` | Form contiguous summaries with a valid associative merge | Preserve every requested prefix, its direction and inclusivity |
| `I.region_fold` | Summarize contiguous segments and combine adjacent summaries | Keep segment order unless a separate proof permits permutation |
| `I.region_scan` | Form contiguous transition summaries | Apply to the incoming state in sequence and emit each segment in order |
| `I.ordered` | Tile independent dimensions and retain state locally | Preserve the loop-carried dependence at each step |

The author promises the laws of the chosen primitive. A type check alone
cannot prove an arbitrary callback commutative. A lane-striped reduction
combines members 0 and 2 before 1 and 3, so associativity alone is
insufficient. The CPU record lowering derives its permutation permission
from a reduction and checks the numerical mode and local arithmetic flags.
The shared projection tracks loop-level regrouping (`kir.reassociate`) and
permutation (`kir.permutable_reduction`) separately. A fused loop inherits
permutation only if both inputs grant it. An ordered scalar carry keeps
`kir.sequential_state` through projection, even for integer addition.
The verifier rejects conflicting permissions on a resumed owner. A matrix
panel may still use SIMD across independent columns.

An additive BRGEMM may form a new FP32 dot and add the prior panel at
the end. A register kernel can accumulate directly into the incoming
value. Even when both use FMA, those groupings can produce different
binary16 publications. The prepared plan therefore needs a separate
`cpu.reassoc_dot` grant on every accumulating product. The grant covers
only the contraction's own reduction dimension. It cannot reorder
successive observations or combine separate updates of an ordered state.
The Mojo exit rechecks the grant when resuming a CPU checkpoint.
Strict or source-order evaluation retains the original traversal. A partial
tree starts with actual members, folds the initial value once and evaluates
the residual tail in order. Empty inputs return the initial value.

## Shared structural analysis

The shared layer recognizes legal region folds without matching program names. A segmented reduction records member and row domains, input roles, output layouts, reduction operators, field identities, and matrix products. The analysis rejects unsupported maps, overlapping outputs, ambiguous aliases, and incompatible shapes.

The block pipeline forms persistent owners and considers resident segment partitions through a target-provided capability and cost model. The segment emitter replays the author regions through typed MLIR values. It preserves masks, neutral identities, numerical flags, and multiple published fields. A proven identity suffix can tighten a causal traversal to the useful prefix while leaving the author program unchanged.

A causal row can take many more steps than the average row. On a grid
with more than one wave and at most two, the scheduler can start the
longest rows across independent views first. The plan requires dense
member views that fit in cache together with a wave of query and output
tiles. The transfer path and the segment order within each row remain
unchanged. Pinning a transfer or pipeline for an ablation disables this
automatic reorder. For a single wave, the search also considers a finer
grid when the longest prefix exceeds the mean. The same trial budget
covers both structures and launch parameters.

## Target execution

The CPU pipeline forms owner tasks, vector loops, matrix tasks, local buffers, and host schedules. Its stream materializer tracks logical length separately from physical alignment. Reused rows and exponentials are selected only when aliasing, fast-math flags, shifts, and consumers agree. Causal prefix bounds are proven from coordinate predicates and applied to nested key loops.

The storage pipeline makes DMA, local memory, active lengths, padding, and reuse explicit. BANG C uses those facts to share one resident row across several summaries and to keep reductions within the logical domain.

Triton and cuTile receive the same structured owner program and select their own tile and launch parameters. Mojo emits the CPU package. RVV consumes the vectorized CPU task. Its `rvv_host` operations describe the task computation, argument views, host loops and synchronization.

### PyTorch output storage on CPU

On Linux the Mojo host binding can reuse CPU allocations for returned
PyTorch tensors of 8 to 128 MiB. Each result has fresh, resizable storage.
Only the last release of its data pointer returns memory to the cache.
The cache retains at most 256 MiB per process and matches the exact byte
count and CPU affinity. Explicit output arguments bypass allocation.

The first eligible allocation builds a small storage adapter against
PyTorch with the host C++ compiler. This one-time cost belongs to cold
execution. The adapter performs no tensor computation. Missing build
dependencies, deterministic mode, custom CPU allocators and inherited
caches after fork use ordinary PyTorch allocation. Set
`INTENT_CPU_OUTPUT_CACHE=0` before first use to disable reuse. Compare
preallocated calls when measuring just the generated kernel. For end-to-end
timing, record the allocation policy and include the return path.

## Contracts

### Private rows in ordered programs

The [owner access interface](../include/intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.td)
identifies the buffer, direction, value and flat coordinate of each access.
These properties survive conversion to target dialects. A multidimensional
CPU access has no flat coordinate until its layout is established.

The [private sweep analysis](../levels/structured/shared/analysis/PrivateSweep.cpp)
proves independence from the loop bounds and addresses. For pivot p,
each row r > p first writes its scalar at (r, p). The remaining columns
c > p can then read (r, c) and (p, c) and write only (r, c). The pivot
row is immutable during this step. A read of (r, c - 1) instead carries
a dependence and disables the packet update. The next pivot always waits.

The block scheduler bounds simultaneous rows by the issue and register
budgets. CPU targets with private vector transfers use complete native
packets and a scalar suffix. The RVV C exit leaves this loop in a form
that native LLVM can vectorize. On a device with counted local maps, each
step uses exactly the live suffix length and bounded per-worker scratch.
Only a complete dense copy with matching view strides can become one
external transfer. The [tests](../test/kir/test_private_sweeps.py) vary
the arithmetic, shape, dependence and output pitch independently.

### Panel products

The CPU `panel_matmul` contract uses private contiguous FP32 views and a
distinct destination. The task planner prices statically known products on
the busiest worker. A target may offer a reusable plan for a complete
overwrite when all products share one geometry and FMA is permitted.
Mojo binds such a plan to oneDNN on AVX-512 with the runtime installed.
Setting `panel_brgemm=false` leaves the surrounding schedule and packing
in place and uses the register kernel. A live accumulator defaults to the
inline kernel. Explicit `panel_brgemm=true` also enables the additive plan
when every product has the same geometry and accumulation mode. Resuming a
CPU checkpoint rechecks the plan, numerical permission and private buffers.

For projected contractions the CPU pass recovers independent operand
slices from SSA. It packs scalar or vector decoders before the local call
and replays the output arithmetic afterwards. A nested ordered update
retains its initial value and every explicit narrowing. Integer products
can use FP32 only if the sum of absolute products cannot exceed 2^24.
On AVX-512 the planner may share a right panel between two row groups
when both accumulators fit, the grain admits whole groups and every worker
can still receive work. `reuse_projection_rhs=false` disables sharing for
a matched comparison without changing the local product shape.

On explicitly managed storage, a constant initial value can become
feature-dependent after the first iteration. The ordered-loop lowering
propagates lane dependence through SSA uses and backedges. A uniform
coefficient stays scalar. Independent FP32 states share a contiguous
feature strip while time advances in order. FP16 and BF16 update streams
occupy narrow slots until the explicit FP32 cast. All next states are computed
before any update, including old states passed directly to another carry.
A uniform predicate selects an entire strip. A varying predicate uses a
word mask and a bit-preserving select. The live tail alone is transferred.

Inspect `dsa@supplied` for `dsa.transfer` and `dsa.local_map`. Scalar
metadata loads can coexist with both. The strip path needs a bounded loop,
a contiguous feature axis and disjoint publications. Overlapping outputs,
irregular per-feature indexing and unsupported local operations can prevent
this placement even when the source program itself is valid.

Each terminal publishes a package containing the typed ABI, numerical contract, target identity and source. Device capability, legality, cost, and source emission remain separate decisions. No target silently falls back to another target's package.
