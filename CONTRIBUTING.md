# Contributing to IntentDSL

**English** · [简体中文](CONTRIBUTING.zh-CN.md) · [Source setup](docs/start.md) · [Compiler walkthrough](docs/compiler.md)

## Describe one reproducible change

Include a small algorithm, its input shape and strides, effects, precision and expected result. For an optimization state the condition that makes it legal. Add a neighboring program and a near miss where the transformation must decline. Report any change of algorithm separately from a compiler improvement to the same source.

## Choose a test

| Change | Start with |
| --- | --- |
| Types, shapes, effects or callbacks | [Frontend and KIR](test/kir/) |
| CPU tasks, SIMD, Mojo or RVV | [CPU](test/cpu/) |
| GPU accesses, products or resident state | [GPU](test/gpu/) |
| Explicit local storage or transfers | [Accelerator](test/dsa/) |
| Packaging, MCP or device-free examples | [Manual](test/kir/test_authoring_manual.py) and [fold trace](test/kir/test_fold_tutorial.py) |

Run from the checkout root after configuring the selected LLVM and MLIR installation. When changing native code, check that your local library is loaded.

```sh
python -m pip install -e '.[test,manual]'
python -m pytest -q test/kir/test_generic_signature.py test/kir/test_fold_tutorial.py
python agent/check_manual.py
```

To examine the target code on a host without a GPU or RISC-V board, run the following from the checkout root.

```sh
python -m pytest -q -rs test/kir/test_exit_fastpaths.py
```

The compiler checks include RVV vectorization and aliasing, Mojo instructions and BANG C rounding. The RVV numerical checks also need a native board and PyTorch. Use `intentdsl doctor --backend mojo` or the corresponding backend name before running device-dependent tests. The test report lists missing backends separately.

## Place each check with its owner

Keep IR legality, pass preconditions, generated programs, JIT binding and numerical regressions alongside the compiler. [IntentBench](https://github.com/Tianchen-ai/intentbench) owns independent references, comparisons across frameworks, device timing and aggregation.

A local implementation should expose a typed boundary. Put common legality checks in shared analyses and device-specific layout and resource constraints in the target. An example name is never a reason to enable a rewrite.
