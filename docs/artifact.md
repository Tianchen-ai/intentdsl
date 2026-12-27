# IntentDSL standalone artifact

This checkout contains the IntentDSL compiler and author examples. It uses
LLVM and MLIR as compiler foundations and contains only the public compiler,
runtime and exit interfaces.

## Build

Native Linux installs use the external LLVM and MLIR library directories
from the CMake link configuration. Keep that toolchain available at run
time. Cross builds use the target loader configuration. A packager can
disable the native search path with
`-DCMAKE_INSTALL_RPATH_USE_LINK_PATH=OFF`.

For the x86 prepared-panel comparison, install oneDNN 3.13 or a later
3.x release with `ONEDNN_EXPERIMENTAL_UKERNEL=ON`. Set `ONEDNN_ROOT` to
its installation prefix **before** configuring CMake or building a wheel.
Keep the variable set during execution. The compiler needs the microkernel
headers at build time and loads the matching shared library at run time.
Other exits and the inline CPU implementation can be built without oneDNN.

```bash
cmake -S . -B build -G Ninja \
  -DMLIR_DIR=/usr/lib/llvm-20/lib/cmake/mlir \
  -DLLVM_DIR=/usr/lib/llvm-20/lib/cmake/llvm \
  -DCMAKE_BUILD_TYPE=Release
ninja -C build
```

Use Python 3.10 or newer. From the checkout root, point the Python API at
the library built above. The examples live alongside the Python package.

```bash
export INTENTDSL_LIBRARY="$PWD/build/libintentdsl.so"
export PYTHONPATH="$PWD/python:$PWD"
python -m pip install 'numpy>=1.24' 'pytest>=7'
python -c 'import intentdsl as I; print(I.exits())'
```

For a separate installation, set `MLIR_DIR` and `LLVM_DIR` to the two CMake
directories above and run `python -m pip install .` in a clean environment.
Run the installed package outside the checkout with `PYTHONPATH` and
`INTENTDSL_LIBRARY` unset. The wheel includes the examples.

## Public exits

The compiler manifest exposes Triton, cuTile, Mojo, RVV, and BANG C. An exit is
considered available only when its native lowering and runtime requirements are
present. IntentBench records a missing SDK or target machine as an explicit
unavailable result.

## Checking examples

The compiler tests discover author definitions under `examples/` and check
their signatures, lowering and numerical results on available targets.
IntentBench registers the inputs, comparison implementations and independent
references for each study. Its reports distinguish compilation, execution,
numerical checks and timing.

## Choose and replay a schedule

NumPy calls to Mojo and RVV can prepare and run without importing
PyTorch. The same JIT object can accept PyTorch tensors later. Accessing
`.torch_op` explicitly requests registration. A cached first call in a
new interpreter still pays for loading the compiler and discovering the
target. It does not have the same cost as reusing an already prepared call.

On Triton, ordinary eager tensors and prepared calls can execute without
registering a PyTorch graph operator. Tracing, tensor subclasses, dispatch
modes and explicit requests for the operator trigger registration on
demand. Calling `register_autograd` also requests the operator. Users who
want this setup outside a latency-sensitive path can read `kernel.torch_op`
once before tracing.

For a single kernel, the compiler checks legal structures and ranks them
using its device model. The runtime can compare different structures and
their native launch parameters on the same input. Each combination uses
one slot, including an attempted native compilation rejected for resource
use. A kernel with only one option runs without a search.

```python
import numpy as np
import intentdsl as I
from examples import softmax

x = np.random.default_rng(7).normal(size=(64, 256)).astype("float32")
call = I.jit(softmax, backend="mojo", tuning={"budget": 4}).prepare(x)
call.compile()
call.tune()  # optional, the first execution otherwise makes the choice
call.execute()
report = call.tuning_report()["schedule"]
structure, row_id = report["winner"]
pair = {"structure": structure, "row_id": row_id}
fixed = I.jit(softmax, backend="mojo", tuning={"fixed": pair})
np.testing.assert_array_equal(fixed(x), call.result())
```

Use `tuning={"candidates": [pair, another_pair]}` to restrict the search.
Each item may specify a structural ID, a row ID or a unique set of
`native` parameters such as `{"num_warps": 4, "num_stages": 2}`. Omitting
the structure uses the model choice. Omitting the launch uses the first
row of that structure. An unavailable or ambiguous request is an error.
Choices belong to the current compiler, target and specialization.

CUDA search warms each choice on private buffers. When all choices have
bound native launches, the runtime captures each complete invocation once
and times nine cold-cache replays with CUDA events. It alternates the order
and rotates the starting choice between pairs of rounds. This keeps host
argument packing outside the event interval. A prepared producer and
consumer are captured together, including their workspace traffic. If a
choice needs an external library or has no replayable launch, the whole
comparison uses direct launches. The selected call runs normally on the
caller's stream.

For stateless CUDA trials the selector averages the samples after replacing
the minimum and maximum with their nearest neighbors. This retains the
frequency of adjacent timer values on short kernels. Stateful trials
restore the private allocations before each invocation and use a median.
The report keeps the samples. Bench times the selected schedule independently.

`tuning=False` uses the model and the first launch without trial timing.
`tuning="launch"` only compares launch rows on the model choice.
A host program that allocates outputs and calls one kernel once uses
the same policy as the kernel. Read the selected pair under
`call.tuning_report()["steps"][0]["schedule"]`.

For a program with several calls or an intervening fill, the default
compares complete executions under one budget, also capped at four.
A program whose only choices are CPU work-queue grains needs at most two
trials. There is no inner timing search per call site. Use
`tuning="launch"` for independent launch selection on model-chosen
structures, or `tuning=False` to skip trials. An explicit budget can
include more whole-program plans. The following program computes page summaries
and merges them. One trial includes both launches and the same intermediate
storage as a normal invocation.

```python
from examples import splitk_paged_online_decode

def select_decode(backend, args):
    program = splitk_paged_online_decode
    call = I.jit(program, backend=backend, tuning={"budget": 6}).prepare(*args)
    call.execute()
    plan = call.tuning_report()["schedule"]["winner"]
    return I.jit(program, backend=backend, tuning={"fixed": plan})
```

A plan lists one pair per call in execution order. Repeated calls to the
same kernel have separate entries. Fills always run in place and take no
entry. Use `{"candidates": [plan1, plan2]}` to compare specific plans.
Search starts from the model choices. For each call, let `p` be its
fraction of the predicted time and `B` the total budget. Advancing a
candidate rank costs `1 / (1 + B * p)` in the search order. A large
producer can therefore try more choices before a short merge is refined.
If any estimate is missing or uncertain, the search uses equal rank costs.
It visits plans in increasing total rank cost without first enumerating
the Cartesian product. Each attempted plan consumes one unit of the budget.

Trials use private copies of writable allocation groups. Views shared by
two calls still share storage during a trial. Subsequent invocations
reuse the selected plan for compatible shapes, strides and device facts.

## Share an existing partial reduction across two calls

The [normalization example](../examples/reductions/ops.py) computes the
input gradient in the first call. The second computes two channel gradients
by reducing positions within each sample and then reducing samples.
On Triton and cuTile, the compiler can produce the position reductions
while the first call still has the samples in registers.

```python
import intentdsl as I
from examples import group_norm_backward

def compare(backend, args):
    direct = I.jit(group_norm_backward, backend=backend, program_fusion=False)
    fused = I.jit(group_norm_backward, backend=backend)
    call = fused.prepare(*args)
    call.execute()
    return call.result(), direct(*args), call.tuning_report()["sharing"]
```

For 32 samples, 256 channels, 32 groups and 1,024 positions, each owner
covers eight complete channels. Both calls remain. The second reads two
32 × 256 FP32 buffers (64 KiB together), replacing another sweep of two
32 × 256 × 1,024 FP16 inputs (32 MiB). These are logical input sizes.
The partial buffers are also written once. Caching and register pressure
determine the realized speedup.

The [KIR transformation](../levels/algorithm/kir/lowering/SharedPartials.cpp)
requires distinct fresh outputs, a complete partition, identical source
views and corresponding coordinates. It copies the existing inner combiner,
including its initial value, and preserves the outer reduction. A shifted
group, incomplete strip, effectful access, conflicting numerical policy or
excessive tile leaves the original calls intact. The [tests](../test/kir/test_shared_partials.py)
also exercise a maximum over scaled magnitudes. Use the same fusion setting
when replaying an explicitly tuned plan.

## Trace a causal fold

Run [trace_attention.py](trace_attention.py) from the checkout root with
the compiler and one target runtime installed. Use `triton` or `cutile`
on CUDA, `mojo` on x86, `rvv` on RISC-V, or `bangc` on MLU. The example
uses finite inputs with 257 positions and feature dimension 64. A rising
score in later segments changes the normalization origin. The final
position tests an incomplete tile.

```bash
python docs/trace_attention.py --target triton --emit out/triton
python docs/trace_attention.py --target cutile --emit out/cutile
```

The three runs inside each command produce the attention output alone,
the same output plus entropy and two power sums, and finally a fifth
output for the probability assigned to keys in `[47, 138)`. Each run
compares every element with a dense NumPy calculation in FP64. It
inspects the model choice with trial timing disabled and verifies that
the executed structural decisions agree with the inspected decisions.
The output directory contains local debugging files, which can include
source locations.

1. Start with [online_attention](../examples/attention/online.py).
   For a query row, the author folds keys, values and positions in the
   same order. In `kir@canonical.mlir`, find `kir.region_fold` and its two
   `kir.tensor_contract` operations. The first forms scores. The second
   applies weights to values. The author specifies the causal predicate,
   empty state and combination rule.
2. Compare [attention_statistics](../examples/attention/statistics.py)
   with [interval_mass](../examples/attention/interval_mass.py).
   For a local peak `p` and a merged peak `m`, put `u = 2**(p-m)`.
   The mass, selected mass and numerator acquire one factor of `u`.
   The power sums acquire `u**2` and `u**3`. The centered moment
   becomes `u * (moment + (p-m) * mass)`. The selection predicate changes
   just the selected mass. With equal scores in the final row the fifth
   answer is `91/257`. Masking the entire fold to the interval would
   give one and also change the output vector. The statistical examples
   choose validity by membership on these finite inputs. See
   [the special-value tests](../test/kir/test_segment_nonfinite.py)
   for how this differs from a finite-peak test.
3. On a GPU, inspect `block@segments.mlir` next. Look for the selected
   owner height, member span and an ordered summary carried through the
   loop. When present, `block.prefix_split` separates a complete prefix
   from the diagonal. The fully visible prefix can omit the diagonal
   comparison. A condition on one extra statistic cannot prune this
   prefix. The static number of dot sites can increase when the compiler
   emits a separate boundary path.
4. In the target fragments, find `tile_dot` and its implementation
   binding. The [Triton contract](../exits/triton/ir/Implementations.cpp)
   and [cuTile contract](../exits/cutile/ir/Implementations.cpp) check
   operand geometry, formats and accumulation types. In `kernel.py`,
   inspect the calls to `tl.dot` or `ct.mma` and the loads supplying their
   operands. When the joint update is legal, the rescaled incoming
   numerator is the accumulator operand of the value product. The
   compiler decides which work to issue together. The downstream tool
   determines the final instruction sequence and register allocation.
   `launch.json` records the structural choices and launch options.
5. On CPUs, follow `kir.segment_fold` into `cpu.segment_panel`. The
   score cache, register panels and prepared products are alternatives
   chosen from the available resources. On MLU, follow the owner space
   into `dsa@supplied.mlir` and compare the panel contractions and
   reductions. The extra statistic should add a reduction while retaining
   the score and value contractions.

For a different publication contract, compare the two split products in
[quantization/ops.py](../examples/quantization/ops.py). The ordered form
rounds the state after every split in source order. The parallel form
publishes a rounded contribution using a relaxed atomic add. Only when
the old value is unused and the destination is isolated may a private
owner serialize those updates. A capable target can instead issue
independent contractions and use a tiled atomic store. The
[publication tests](../test/kir/test_atomic_panels.py) enumerate the
permitted serial results for nonzero initial storage.

## Program a local GPU product

Run [inspect_gpu_product.py](inspect_gpu_product.py) from the checkout root
on SM90 with Triton and its Gluon interface installed.

```bash
python docs/inspect_gpu_product.py --size 64 --emit out/mma64
python docs/inspect_gpu_product.py --size 128 --emit out/mma128
```

Each command runs causal attention in FP16 and grouped causal attention
in BF16. The example fixes the tile, enables lookahead and binds both
implementations to the same launch. It checks all outputs against a dense
FP64 calculation and checks that the Block IR, grid, ABI and host tensor
descriptors agree. Compare `ordinary/` and `paired/` under each program.
`resources.json` contains the launch request and the compiled kernel's
register, shared memory and spill measurements where available.

The author supplies the fold. The compiler schedules the next score
product alongside the current value update. An expert can choose the
local implementation with `paired_warpgroup` in the Triton exit options.
The [legality checks](../exits/triton/transforms/PairedMma.cpp) require
independent products, complete panels and sufficient storage. The
[implementation contract](../exits/triton/ir/Implementations.cpp) binds
`triton_src.paired_mma` to `hg_pair` and checks the six operands and two
results. See `callable.mlir` for the binding and `kernel.py` for its use.

Open [paired_mma.py](../python/intentdsl/runtime/triton/kernels/paired_mma.py).
For a 128-wide tile, the MMA layout places eight warps along the row
dimension. The layout describes how threads share the work. Gluon lowers
it to lane assignments and instructions. `hg_transfer` issues a TMA copy
and sets its barrier byte count. `hg_alternate` selects one of two shared
buffers. `hg_pair` keeps the value product's left operand in registers
and allows one product to remain pending. The next iteration waits before
rescaling the carry. `hg_finish` drains the last product.

To try a conservative synchronization policy, change the wait count in
`ready, pending, _, _ = warpgroup_mma_wait(1, ...)` to zero in a separate
checkout. Keep the dependency tuple and final drain. Reconfigure and
rebuild with CMake to embed the edited body, point `INTENTDSL_LIBRARY`
at that build and rerun the two commands with a fresh `INTENT_CACHE_DIR`.
Inspect the changed wait in the paired source. Both products now finish
before that wait returns. The [replay tests](../test/gpu/test_paired_mma.py)
exercise invalid carries, layouts and storage budgets. For timing, the
`prefix-issue` study in IntentBench crosses traversal order with the
complete local implementation, including its layout and synchronization.

## Follow a statistic from the program to a CPU loop

The [executable example](inspect_statistics.py) needs the Mojo compiler on
`PATH` or its path in `INTENT_MOJO`. Run it from the checkout root.

```bash
python docs/inspect_statistics.py
python -m pytest -q test/kir/test_prefix_origins.py
```

Both programs in [statistics.py](../examples/attention/statistics.py)
traverse the same keys, apply the inclusive causal mask, and produce the
same value vector and entropy. The second also computes the probability
that two or three independent draws select the same key. The example
raises the scores of later segments to exercise changes of origin. It
checks every output against a dense FP64 calculation.

To add the pair statistic to a copy of `attention_entropy`, give the
copied summary and merge functions their own names and change four sites.

1. In the summary, add `second=I.sum(w * w, axis=1)`.
2. After `_alignment(a, b)`, merge with
   `second=(u * u) * a.second + (v * v) * b.second`. Every weight in the
   first interval acquires a factor `u`, so its square acquires two.
3. Initialize `second=zero` in the empty record and pass both new
   callbacks to `I.region_fold`. Keep the original validity field.
4. Add a `pair` output with the entropy output's type and shape, then
   publish `pair[b, h, :] = state.second / (z * z)`. Add the new program
   with output count 3 to the loop in the executable example.

The script uses `compilation_target` to bind the actual shapes and strides.
The decision list describes owner assignment. The pass list identifies
changes to the IR. On a supported CPU, look for `cpu.score_panel` and
`cpu.register_panel` at `cpu@vectorized`. Geometry depends on the hardware
and its cache budget. The final error lines come from native execution.

[Interval mass](../examples/attention/interval_mass.py) adds a different
kind of observable. Only the selected numerator is restricted to a
half-open range of keys. The denominator and the value contraction still
use all visible keys. A change of origin rescales this numerator by the
same factor as the total mass. The selected term keeps its zero-filled
conditional even for a nonfinite value outside the requested range.
Run `python -m pytest -q test/kir/test_restricted_moments.py` to check
the two segment widths, empty intervals and changes of origin.

## Change a local product

Use an AVX-512 machine and the Mojo exit. The following example keeps the
member width at 64, disables prepared products on both sides and runs the
exact schedules inspected in the IR. It works with the standard build.

```bash
python docs/inspect_statistics.py --compare-panels
```

The script evaluates entropy and four-output attention for 128 and 135
queries. Each run checks the result against dense FP64 arithmetic. The
comparison checks identical `cpu@buffers` IR, schedule decisions, output
types, shapes and bytes. Only the local register organization changes.

In the default score product the triple `8, 2, 16` means eight rows, two
packets per row and sixteen FP32 lanes per packet. The wide policy can
use `8, 3, 16` followed by `8, 1, 16` for the remaining columns. The
value product carries an incoming scale and keeps its original shape.
Forcing one global `panel_register_shape` would require every product
to support that exact shape, including the row-scaled one.

### Extend the register policy

In a separate checkout, inspect `fixedWidth` and its caller in
[PanelMicrokernel.cpp](../levels/execution/cpu/lowering/PanelMicrokernel.cpp).
Each row and packet pair carries one FP32 vector through the reduction.
The incoming destination seeds an additive update. The CPU pass checks
the register budget, depth, row coverage and arithmetic permissions.

For an eligible inline product, try a new two-row choice in the Mojo
target's [capabilities](../exits/mojo/emit/Exit.cpp). Inside the
`wide_register_panels` branch, after the line
`tiles->choices = {{8, 3}, {6, 4}};`, add an opt-in preference. Keep
the existing list for callers that request the ordinary wide policy.

```cpp
      if (options.get("two_row_panel") && !options.getBoolean("two_row_panel"))
        return llvm::createStringError("two_row_panel requires a boolean");
      if (options.getBoolean("two_row_panel").value_or(false))
        tiles->choices.insert(tiles->choices.begin(), {2, 1});
```

Rebuild the library in that checkout and use its Python package and
examples. Check that `INTENTDSL_LIBRARY` points to the rebuilt library.

```bash
cmake --build build --target libintentdsl.so
python docs/inspect_statistics.py --compare-panels extension
```

The extension command enables both `wide_register_panels` and
`two_row_panel`. The policy now prefers `2, 1, 16` on both programs. Two vectors
carry the accumulators, one holds the right operand and four registers
are reserved for temporaries. This changes the geometry supplied to
`private-panel-fma` while preserving its typed interface and the outer
traversal. This example demonstrates programmability. A smaller block
may increase the number of loads.

### Compare with a prepared product

Use the standard checkout for this separate test. Confirm that the selected
compiler can use oneDNN. If the probe reports missing headers, configure
and rebuild with the installation prefix as described above.

```bash
python - <<'PY'
import intentdsl as I
with I.Compiler() as compiler:
    probe = compiler.doctor("mojo")["backends"]["mojo"]["dependencies"]["onednn"]
    print(probe)
    assert probe["available"]
PY
python -m pytest -q test/kir/test_shared_projections.py test/kir/test_prepared_panels.py
```

Compare `cpu.register_panel` in both runs. It reports rows, packets and
lanes in that order. `panel_brgemm=false` in the Mojo exit options keeps
eligible products on this inline path. A prepared call instead carries
`cpu.prepared_panel`. The tests compare both implementations with the same
packing and include a product whose first partial sum cancels in a later
slab. Run the separate IntentBench comparison for performance claims.
