# IntentDSL

**English** · [简体中文](README.zh-CN.md)　·　[Handbook](https://tianchen-ai.github.io/intentdsl/)　·　[Examples](examples/README.md)　·　[PyPI](https://pypi.org/project/intentdsl/)　·　[IntentBench](https://github.com/Tianchen-ai/intentbench)

Write a tensor algorithm once. Inspect the MLIR and the source that runs on your device. **IntentDSL** compiles typed Python programs to Triton, cuTile, Mojo, RVV C and BANG C.

![IntentDSL](docs/assets/overview.png)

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

## What transfers across hardware?

Each panel pairs the same five operators with PyTorch on two input sizes. Solid bars use regular shapes, hatched bars include tails. GM is the geometric mean of all ten reference/generated time ratios on the indicated device and target.

![Window and product transfer](docs/assets/transfer.png)

Filter and Image use one- and two-dimensional windows. Gram, Cross and Energy compute a Gram residual, a cross-product residual and the squared length of each projected row. The regular and tail cases use the same algorithm definitions.

[Input shapes and measurements](docs/assets/windows.csv) · [Group data](docs/assets/transfer.csv) · [Triton-source kernels](docs/assets/gpu.png) · [Source map](docs/build-map.md) · [Apache 2.0](LICENSE) · [Acknowledgements](NOTICE)
