---
layout: default
lang: zh
title: IntentDSL 中文使用手册
permalink: /zh/wiki/
---
# IntentDSL 使用手册

[English](https://tianchen-ai.github.io/intentdsl/wiki/) · [简体中文](https://tianchen-ai.github.io/intentdsl/zh/wiki/) · [GitHub](https://github.com/Tianchen-ai/intentdsl) · [PyPI](https://pypi.org/project/intentdsl/)

第一次使用时先看一次完整的矩阵计算，检查真实的 MLIR，再选择目标设备。如果你正在实现算法，可以从输出形状、分段状态和读写效果开始。

![算法、编译器与执行目标](https://tianchen-ai.github.io/intentdsl/assets/overview.png)

| 章节 | 读完后可以做什么 |
| --- | --- |
| [1. 首次运行](https://tianchen-ai.github.io/intentdsl/zh/wiki/start/) | 安装、生成五份 RMSNorm 程序、选择设备验数。 |
| [2. 编程指南](https://tianchen-ai.github.io/intentdsl/zh/) | 编写类型化内核，追踪行状态，选择和重放调优配置。 |
| [3. 语言参考](https://tianchen-ai.github.io/intentdsl/zh/wiki/language/) | 形状、类型、读写限制和五类遍历语义。 |
| [4. 编译过程](https://tianchen-ai.github.io/intentdsl/zh/wiki/compiler/) | 从区间概率的分段摘要追踪到硬件的执行组织。 |
| [5. MCP 接入](https://tianchen-ai.github.io/intentdsl/zh/wiki/mcp/) | 连接只读语言手册并验证窗口和收缩查询。 |
| [6. 实测结果](https://tianchen-ai.github.io/intentdsl/zh/wiki/results/) | 解读时延、组均值、开关与跨平台迁移结果。 |

## 第一次运行

```sh
python -m pip install intentdsl
intentdsl layout
python -m intentdsl.examples.inspect_algorithm --output gram.mlir
```

[全部示例](https://github.com/Tianchen-ai/intentdsl/blob/main/examples/README.zh-CN.md) · [贡献指南](https://github.com/Tianchen-ai/intentdsl/blob/main/CONTRIBUTING.zh-CN.md) · [版本说明](https://github.com/Tianchen-ai/intentdsl/blob/main/CHANGELOG.md)

## 进一步阅读

[Tensor API](https://github.com/Tianchen-ai/intentdsl/blob/main/docs/tensors.md) · [MLIR](https://github.com/Tianchen-ai/intentdsl/blob/main/docs/architecture.md) · [Runtime](https://github.com/Tianchen-ai/intentdsl/blob/main/docs/artifact.md) · [IntentBench](https://tianchen-ai.github.io/intentbench/zh/wiki/)
