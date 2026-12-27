# Install IntentDSL and run a first operator

**English** · [简体中文](start.zh-CN.md) · [Handbook](README.md) · [Examples](../examples/README.md)

## Choose a setup

The prebuilt Linux x86-64 wheel needs Python 3.10 or later and glibc 2.35 or later. It contains the native compiler and its LLVM/MLIR dependencies. Use a separate Python environment if an application already pins the driver or tensor packages.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --only-binary=intentdsl intentdsl
intentdsl layout
python -m intentdsl.examples.inspect_algorithm --output gram.mlir
```

The last command prints the projected shape `(2, 17, 13, 19)` and writes the typed algorithm for a Gram residual. Open the MLIR file and look for two reads of the same input. This first step needs no accelerator, PyTorch or vendor compiler. [Release files](https://github.com/Tianchen-ai/intentdsl/releases/latest) include the binary wheel and the source distribution. To install a downloaded wheel, pass the file name to `python -m pip install`.

### Building locally

On a host without a compatible wheel, configure a C++20 toolchain, Ninja, CMake 3.22+ and matching LLVM and MLIR 20 development packages. Run from the repository root. Change the paths to match the local installation.

```sh
export CMAKE_ARGS="-DMLIR_DIR=/usr/lib/llvm-20/lib/cmake/mlir -DLLVM_DIR=/usr/lib/llvm-20/lib/cmake/llvm"
export CMAKE_BUILD_PARALLEL_LEVEL=8
python -m pip install -e .
```

For a native build with `cmake` and an explicit library path, read [Build and replay](artifact.md). The prepared x86 panel option needs oneDNN 3.13 or a later 3.x release built with the experimental micro-kernel interface. Enable it before compiling IntentDSL and keep the matching shared library available at runtime. The ordinary inline path works independently.

## Inspect RMS normalization

Clone the repository for the following examples. From its root use

```sh
python examples/demo/rmsnorm_demo.py --emit build/rmsnorm
```

For every row x and gain vector g the output is `x * g / sqrt(mean(x*x) + eps)`. A default input has five rows and 257 columns. The final column crosses a common vector or tile boundary. The [author definition](../examples/reductions/ops.py) chooses the accumulation and final conversion. [The driver](../examples/demo/rmsnorm_demo.py) builds the reference in FP64.

Inspect `build/rmsnorm/algorithm.mlir` and one target directory. Each contains a generated source file and `plan.json`. The script uses example profiles for source inspection. These files carry no timing information.

## Execute on your hardware

| Target | Required on the execution host | Driver argument |
| --- | --- | --- |
| GPU, Triton | PyTorch, CUDA driver and matching Triton toolchain | `--run triton` |
| GPU, cuTile | PyTorch, compatible CUDA installation and cuda-tile | `--run cutile` |
| CPU, Mojo | A working `mojo` command in PATH and NumPy | `--run mojo` |
| CPU, RVV C | RISC-V host with vector support and a compatible C compiler | `--run rvv` |
| MLU, BANG C | Neuware, CNCC, PyTorch and matching torch-mlu | `--run bangc` |

For example, on a Mojo host use

```sh
intentdsl doctor --backend mojo
python examples/demo/rmsnorm_demo.py --run mojo
python examples/demo/rmsnorm_demo.py --run mojo --rows 3 --width 1024
```

The driver checks shape, FP32 storage and every returned value against its independent reference. The GPU and MLU paths put arrays on the corresponding device before binding the call. `doctor` checks the environment. A successful numerical check requires running the example itself.

## Troubleshooting

| Observation | Next step |
| --- | --- |
| pip cannot select a wheel | Check `python --version`, `uname -m` and `ldd --version`. Use a source build on other platforms. |
| The wrong compiler loads | Run `python -c "import intentdsl as I; print(I.__file__, I.library_path())"`. Remove an obsolete `PYTHONPATH` or `INTENTDSL_LIBRARY` override when using a wheel. |
| Source generation succeeds, execution fails | Run `intentdsl doctor --backend TARGET` for the desired target. Check tensor device, toolchain and driver independently. |
| Only a tail shape disagrees | Compare valid coordinates and the final masked loads. Repeat with a single active value in the last block. |
| A measured result changes after tuning | Save the returned structure and launch row. Replay both choices on the same inputs using [the tuning example](README.md). |

Next, follow [a region through the compiler](compiler.md) or [connect the language manual](../agent/README.md).
