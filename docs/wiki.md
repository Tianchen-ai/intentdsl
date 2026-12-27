---
layout: default
lang: en
title: IntentDSL documentation
permalink: /wiki/
---
# IntentDSL Wiki

[English](https://tianchen-ai.github.io/intentdsl/wiki/) · [简体中文](https://tianchen-ai.github.io/intentdsl/zh/wiki/) · [GitHub](https://github.com/Tianchen-ai/intentdsl) · [PyPI](https://pypi.org/project/intentdsl/)

Start with the operator you want to write. A first pass needs only NumPy and the compiler. Inspect the generated program on any machine, then choose a matching runtime to check the values.

![Algorithm, compiler and target programs](https://tianchen-ai.github.io/intentdsl/assets/overview.png)

| Chapter | What you will do |
| --- | --- |
| [1. First run](https://tianchen-ai.github.io/intentdsl/wiki/start/) | Install the wheel, generate five RMSNorm programs and check one on a device. |
| [2. Handbook](https://tianchen-ai.github.io/intentdsl/) | Write a typed kernel and follow the lifetime of a row statistic. |
| [3. Language](https://tianchen-ai.github.io/intentdsl/wiki/language/) | Bind shapes and types. Check effects and the laws for reductions, scans and ordered state. |
| [4. Compiler](https://tianchen-ai.github.io/intentdsl/wiki/compiler/) | Trace an interval probability from a region summary to fragments, panels and local storage. |
| [5. MCP](https://tianchen-ai.github.io/intentdsl/wiki/mcp/) | Connect the read-only language service and test window and contraction queries. |
| [6. Experiments](https://tianchen-ai.github.io/intentdsl/wiki/results/) | Understand timing, group means, stage boundaries and the measured effects of reuse. |

## First commands

```sh
python -m pip install intentdsl
intentdsl layout
python -m intentdsl.examples.inspect_algorithm --output gram.mlir
```

[Example directory](https://github.com/Tianchen-ai/intentdsl/blob/main/examples/README.md) · [Contributing](https://github.com/Tianchen-ai/intentdsl/blob/main/CONTRIBUTING.md) · [Releases](https://github.com/Tianchen-ai/intentdsl/blob/main/CHANGELOG.md)

## Further reading

[Tensor API](https://github.com/Tianchen-ai/intentdsl/blob/main/docs/tensors.md) · [MLIR](https://github.com/Tianchen-ai/intentdsl/blob/main/docs/architecture.md) · [Runtime](https://github.com/Tianchen-ai/intentdsl/blob/main/docs/artifact.md) · [IntentBench](https://tianchen-ai.github.io/intentbench/wiki/)
