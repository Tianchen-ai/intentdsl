# IntentDSL handbook

**English** · [简体中文](README.zh-CN.md)　·　[Project](../README.md)　·　[Examples](../examples/README.md)　·　[Read online](https://tianchen-ai.github.io/intentdsl/)

This guide follows one algorithm from its Python definition to emitted source. The examples use the installed package. Scripts under `docs/` and `examples/` run from the repository root.

[Installation and first run](start.md) · [Language and laws](language.md) · [Compilation and target constraints](compiler.md) · [Reading the results](results.md) · [MCP](../agent/README.md) · [Development](../CONTRIBUTING.md)

## 01  Install and inspect

```sh
python -m pip install intentdsl
intentdsl layout
intentdsl doctor --backend triton
python -m intentdsl.examples.inspect_algorithm --output gram.mlir
```

The manifest lists supported compiler paths. The doctor checks tools available on this machine. You can still inspect `gram.mlir` if CUDA is absent. Look for the two reads of the same operand, the transposition and the scalar reduction. They explain why the product may be shared.

| Target | Runtime | Execution |
| --- | --- | --- |
| `triton` | CUDA, PyTorch, Triton | Block owners, materialized tiles and dot operations |
| `cutile` | CUDA, PyTorch, cuda-tile | Tile loads, reductions and matrix instructions |
| `mojo` | Mojo toolchain, Linux CPU | Worker tasks, vector loops and matrix panels |
| `rvv` | RISC-V vector CPU and C toolchain | Vector-length-aware C loops |
| `bangc` | CNCC, CNRT, torch_mlu | Local storage, DMA and explicit synchronization |

The Linux x86-64 wheel requires glibc 2.35+ and Python 3.10+. Build for other hosts using [LLVM/MLIR 20 and CMake](artifact.md). An optional oneDNN 3.13+ 3.x installation with the experimental microkernel API enables prepared panels when configured at build and run time. Inline products remain available independently.

## 02  Declare the output contract

Put a decorated definition at module scope in a Python file. The two occurrences of `M` bind to the same extent at call time. Shapes can vary between bindings. Rank, element type and argument direction are explicit here.

```python
import intentdsl as I

@I.kernel
def center(x: I.In[I.f32, ("M", "N")], y: I.Out[I.f32, ("M", "N")]):
    values = x[:, :]
    mean = I.mean(values, axis=1, acc=I.f32)
    y[:, :] = values - mean[:, None]
```

`I.Out` is write-only. Use `I.InOut` when earlier values matter. A kernel publishes results by writing its output views. Extract expressions with `@I.fn` and compose calls with `@I.program`. Use `I.require` for input constraints. A shape check cannot establish the associativity of a user function.

A leading shape pack and an element parameter support more general bindings. For example, `I.In[T, ("*B", "N")]` allows any leading batch tuple, including an empty tuple. Each binding has a concrete rank. See [types, effects and the worked fold](language.md).

## 03  Choose the traversal

| Form | Author commitment and consequence |
| --- | --- |
| `I.reduce` | An associative, commutative merge allows regrouping and permutation under the numerical contract. Apply the initial value once. |
| `I.scan` | Preserve every requested prefix, its direction and inclusion rule. |
| `I.region_fold` | Summarize contiguous regions and merge adjacent summaries in order. Permutation requires additional justification. |
| `I.region_scan` | Compose transitions in order and publish the requested segment values. |
| `I.ordered` | Carry the exact state from each step. Independent columns can still run in parallel. |

For a noncommutative merge, grouping (a,b) and (c,d) preserves order. Grouping (a,c) and (b,d) changes it. A strictly ordered floating-point update may forbid even the first change. Read the [numerical rules](architecture.md) before enabling fast math.

## 04  Change one observable

Compare [statistics](../examples/attention/statistics.py) and [interval mass](../examples/attention/interval_mass.py). For scores with maximum m, every active member contributes exp(score − m) to the denominator. Only members in [lo, hi) contribute to the new numerator. If 257 members have equal scores, [47, 138) should return 91/257. A result of one points to an incorrectly restricted denominator.

```sh
python examples/check_summary.py
python examples/trace_fold.py --emit run/source
python docs/trace_attention.py --target triton --emit run/attention
```

Only the last command requires the target runtime. The script compares one, four and five outputs with an independent calculation. Inspect the saved IR and target source for the query tile, K/V traversal, causal bound and publication of each output.

![Three execution models](assets/execution.png)

## 05  Bound the search and replay a decision

The compiler filters legal configurations and ranks them with device costs. The default can try at most four complete plans. One structure with two launch settings uses two slots. A multi-call program spends its budget on complete plans. A rejected native compilation also consumes an attempt.

```python
import numpy as np
import intentdsl as I
from intentdsl.examples import softmax

x = np.random.default_rng(7).normal(size=(64, 256)).astype("float32")
call = I.jit(softmax, backend="mojo", tuning={"budget": 4}).prepare(x)
call.compile()
call.tune()
call.execute()
structure, row = call.tuning_report()["schedule"]["winner"]
pair = {"structure": structure, "row_id": row}
fixed = I.jit(softmax, backend="mojo", tuning={"fixed": pair})
np.testing.assert_array_equal(fixed(x), call.result())
```

Use `tuning=False` for the model alone or `tuning={"candidates": [pair]}` for a permitted list. Check the [replay guide](artifact.md) for programs and persistent caches. Separate cold compilation, a cache hit in a new process and reuse of a prepared call when reporting cost.

## 06  Debug the right layer

First inspect the shape and type, then a minimal reference result, then emitted code. In a weighted Gram loss, sharing the symmetric score is legal. Doubling a single triangular loss changes the result if either weight or target is asymmetric. [Run both schedules](../examples/weighted_loss.py) before inspecting their cost.

```sh
INTENT_CPU_THREADS=8 OMP_NUM_THREADS=8 python examples/weighted_loss.py --target mojo --weighted --emit run/weighted
```

The worker budget affects the row panel height. Compare `full.mlir` and `paired.mlir` in `run/weighted/`. On the eight-worker Xeon, the second file alone contains `cpu.symmetric_product`. A panel too short to fill a vector can give the same code for both settings. Each setting still has to agree with the full FP64 expression.

### Consult the manual from an editor

```sh
python -m pip install 'intentdsl[manual]'
```

Set the MCP stdio command to `intentdsl-manual`. Try `unfold` on [2, 7, 13, 19] with a 3 × 3 window and padding one. Pass the result to `contraction` with `bchwij,fcij->bfhw` and [17, 7, 3, 3]. The expected shape is [2, 17, 13, 19]. These read-only tools require no device.

## 07  Extend the compiler

Start at [typed KIR](../levels/algorithm/kir/) for a new semantic construct. For a new schedule use [shared analysis](../levels/structured/shared/) and the appropriate [execution](../levels/execution/) or [storage](../levels/storage/) layer. A local implementation belongs in a [target exit](../exits/) with shape, layout, precision and capacity constraints. Keep program names out of legality checks. Add a neighboring positive example and a near miss that must decline the transformation.

[Language reference](../python/intentdsl/authoring.md) · [Build map](build-map.md) · [Target trace](trace_attention.py) · [IntentBench](https://github.com/Tianchen-ai/intentbench)
