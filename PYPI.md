# IntentDSL

Write the operator algorithm in Python and inspect the program that runs on the target device. IntentDSL lowers typed tensors, region summaries, scans and ordered updates through MLIR. The five targets are Triton, cuTile, Mojo, RVV C and BANG C.

[Handbook](https://github.com/Tianchen-ai/intentdsl/tree/main/docs) · [Examples](https://github.com/Tianchen-ai/intentdsl/tree/main/examples) · [中文](https://github.com/Tianchen-ai/intentdsl/blob/main/README.zh-CN.md)

```sh
python -m pip install intentdsl
intentdsl layout
```

You can inspect an actual program before setting up a device.

```python
import intentdsl as I
from intentdsl.examples.linalg.projections import gram_residual

print(I.canonical_ir(gram_residual).decode())
```

The Linux x86-64 wheel includes the compiler and the LLVM/MLIR libraries it uses. It targets glibc 2.35 or newer and Python 3.10 or newer. Running generated code requires the corresponding device and target toolchain. Install `intentdsl[manual]` for a read-only language reference over MCP. Source builds require LLVM and MLIR 20.

Use [IntentBench](https://github.com/Tianchen-ai/intentbench) for independent numerical checks and timing.
