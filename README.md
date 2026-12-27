# IntentDSL

**English** · [简体中文](README.zh-CN.md)　·　[Wiki](https://tianchen-ai.github.io/intentdsl/wiki/)　·　[Examples](examples/README.md)　·　[PyPI](https://pypi.org/project/intentdsl/)　·　[IntentBench](https://github.com/Tianchen-ai/intentbench)

Write a tensor algorithm once. Inspect the MLIR and the source that runs on your device. **IntentDSL** compiles typed Python programs to Triton, cuTile, Mojo, RVV C and BANG C.

![IntentDSL](docs/assets/overview.png)

[Overview PDF](docs/assets/overview.pdf) · [Installation and first run](docs/start.md) · [Inside the compiler](docs/compiler.md) · [Performance](docs/results.md) · [Coding assistants and MCP](agent/README.md)

## Quick start

```sh
python -m pip install intentdsl
intentdsl layout
python -m intentdsl.examples.inspect_algorithm --output gram.mlir
```

The last command checks the shape of a convolution window and saves the typed algorithm for a Gram residual. It works without a device. The prebuilt wheel includes LLVM and MLIR for Linux x86-64, glibc 2.35 or newer, Python 3.10 or newer. Other installations require a [source build](docs/artifact.md).

## A filter bank in two operations

Open a logical window over a signal, then contract its input channels and five taps with each filter. The letters `b`, `f` and `t` index batches, filters and time. The compiler can read each window where it is used.

```python
import intentdsl as I

@I.kernel
def filter_bank(
    signal: I.In[I.f32, ("B", "C", "T")],
    filters: I.In[I.f32, ("F", "C", 5)],
    result: I.Out[I.f32, ("B", "F", "T")],
):
    windows = I.unfold(signal, (5,), padding=2)
    result[:, :, :] = I.einsum("bctk,fck->bft", windows, filters, acc=I.f32)
```

Use the [included function](examples/linalg/projections.py) in a Python file. With PyTorch, CUDA and Triton installed, this checks the result against a reference.

```python
import torch
import intentdsl as I
from intentdsl.examples.linalg.projections import filter_bank

torch.backends.cudnn.allow_tf32 = False
x = torch.randn(2, 16, 1024, device="cuda")
w = torch.randn(32, 16, 5, device="cuda")
run = I.jit(filter_bank, backend="triton", tuning={"budget": 4})
y = run(x, w)
torch.testing.assert_close(y, torch.nn.functional.conv1d(x, w, padding=2),
                           rtol=2e-4, atol=2e-4)
```

## Follow a program through the compiler

| Step | Explore |
| --- | --- |
| Define shapes, effects and reductions | [Handbook](docs/README.md) · [API](python/intentdsl/authoring.md) |
| Add a fifth output to attention | [Statistics](examples/attention/statistics.py) · [Interval mass](examples/attention/interval_mass.py) |
| Inspect ownership and placement | [Architecture](docs/architecture.md) · [Trace](docs/trace_attention.py) |
| Run with a target toolchain | [Build and replay](docs/artifact.md) · `intentdsl doctor` |
| Connect a read-only language manual | `python -m pip install 'intentdsl[manual]'` · `intentdsl-manual` |

## From one algorithm to five target programs

From a checkout, inspect an online fold without a GPU or target SDK. Add a probability statistic, compare the IR for one, four and five outputs, and inspect the emitted programs.

```sh
python examples/check_summary.py
python examples/trace_fold.py --emit build/attention
```

[Language and state](docs/language.md) · [Trace the compiler](examples/trace_fold.py) · [Check on hardware](docs/trace_attention.py)

### Run one example end to end

Run these from a checkout. The first command needs only the compiler. The second uses a local Mojo toolchain and compares every element with an FP64 calculation.

```sh
python examples/demo/rmsnorm_demo.py --emit build/rmsnorm
python examples/demo/rmsnorm_demo.py --run mojo
```

[Read RMSNorm](examples/demo/rmsnorm_demo.py) · [A minimal CUDA kernel](examples/first_kernel.py) · [A weighted loss with tail tiles](examples/weighted_loss.py)

## How the compiler organizes work

A causal attention row carries state across key panels. A GPU program owns a group of query rows. On a CPU these groups become tasks. A local-memory accelerator also needs a schedule for bringing each panel on chip.

![One attention algorithm organized for GPU, CPU and explicit local memory](docs/assets/execution.png)

[Execution models PDF](docs/assets/execution.pdf) · [Follow the compiler](docs/compiler.md) · [Source map](docs/build-map.md)

```mermaid
flowchart TD
    P["Python · @I.kernel / @I.program"] --> K["Typed KIR · shapes, state, effects"]
    K --> S["Shared analysis · domains, reductions, products"]
    S --> B["Block IR · owners and traversal"]
    S --> C["CPU IR · tasks and panels"]
    B --> T["Triton"]
    B --> U["cuTile"]
    B --> D["DSA IR · explicit memory and transfers"]
    D --> M["BANG C"]
    C --> J["Mojo"]
    C --> V["RVV C"]
    classDef core fill:#E9EFF4,stroke:#55728A,color:#142635
    classDef impl fill:#E0F0EE,stroke:#4A827F,color:#13332E
    class P,K,S,B,C,D core
    class T,U,J,V,M impl
```

## Complete operators on five targets

The first figure shows eight representative GPU workloads and the geometric mean over all 44 handwritten Triton references. Gray marks the reference at 1. Blue and red show the generated Triton and cuTile programs. Speedup is reference latency divided by generated latency.

![GPU results across two cards with handwritten Triton references](docs/assets/gpu.png)

[Figure PDF](docs/assets/eval-gpu-triton-reference.pdf) · [32 handwritten cuTile references](docs/assets/eval-gpu-cutile-reference.pdf) · [304 individual comparisons](docs/assets/gpu-cases.csv)

The Xeon panels separate native Mojo and Modular/MAX references from PyTorch. The bottom row compares with GGML on K1 and library implementations on MLU370. Each reference group has its own denominator.

![Native and eager CPU results, GGML on K1 and MLU370 libraries](docs/assets/processors.png)

[Results and measurement details](docs/results.md) · [Separate operator suite for five targets](https://github.com/Tianchen-ai/intentbench/tree/main/results/operators)

## What transfers across hardware?

Each panel pairs the same five operators with PyTorch on two input sizes. Solid bars use regular shapes, hatched bars include tails. GM is the geometric mean of all ten reference/generated time ratios on the indicated device and target.

![Window and product transfer](docs/assets/transfer.png)

Filter and Image use one- and two-dimensional windows. Gram, Cross and Energy compute a Gram residual, a cross-product residual and the squared length of each projected row. The regular and tail cases use the same algorithm definitions.

[Figure PDF](docs/assets/window-products.pdf) · [Input shapes and measurements](docs/assets/windows.csv) · [Group data](docs/assets/transfer.csv) · [Triton-source kernels](docs/assets/gpu.png) · [Source map](docs/build-map.md) · [Apache 2.0](LICENSE) · [Acknowledgements](NOTICE)

## Coding assistants and development

Install the language reference with `python -m pip install 'intentdsl[manual]'`. Run `python agent/check_manual.py` for a local client that connects to all six read-only tools. It checks a window and contraction before running any kernel.

[MCP setup](agent/README.md) · [Contributing and tests](CONTRIBUTING.md) · [Release notes](CHANGELOG.md)
