# IntentDSL 使用手册

[English](README.md) · **简体中文**　·　[主页](../README.zh-CN.md)　·　[示例](../examples/README.zh-CN.md)　·　[在线阅读](https://tianchen-ai.github.io/intentdsl/zh/)

本手册从 Python 定义出发，跟踪一个算法如何生成目标程序。示例使用已安装的包，`docs/` 和 `examples/` 下的脚本在仓库根目录执行。

[安装与第一次运行](start.zh-CN.md) · [语言和组合律](language.zh-CN.md) · [编译流程与目标条件](compiler.zh-CN.md) · [实验结果导读](results.zh-CN.md) · [MCP](../agent/README.zh-CN.md) · [开发指南](../CONTRIBUTING.zh-CN.md)

## 01  安装与检查

```sh
python -m pip install intentdsl
intentdsl layout
intentdsl doctor --backend triton
python -m intentdsl.examples.inspect_algorithm --output gram.mlir
```

支持列表描述编译器提供的路径。doctor 检查本机工具是否齐备。没有 CUDA 也能查看 `gram.mlir`，找到同一输入的两次读取、转置和标量归约，理解为什么乘积可以共享。

| 目标 | 运行条件 | 执行方式 |
| --- | --- | --- |
| `triton` | CUDA、PyTorch、Triton | 块级任务、局部分块与点积指令 |
| `cutile` | CUDA, PyTorch, cuda-tile | 分块读取、归约和矩阵指令 |
| `mojo` | Mojo 工具链、Linux CPU | 线程任务、向量循环和矩阵面板 |
| `rvv` | 具备向量扩展的 RISC-V CPU 和 C 工具链 | 按实际向量长度迭代的 C 循环 |
| `bangc` | CNCC, CNRT, torch_mlu | 片上存储、DMA 与显式同步 |

Linux x86‑64 预编译包需要 glibc 2.35 及以上、Python 3.10 及以上。其他主机可用 [LLVM/MLIR 20 和 CMake](artifact.md) 构建。若要使用预制矩阵面板，请在构建和运行时配置启用了实验微核接口的 oneDNN 3.13 或更新的 3.x 版本。内联矩阵乘可独立使用。

## 02  写出输出与约束

把带装饰器的函数保存在 Python 文件的模块顶层。调用时两个 `M` 绑定相同长度，不同调用的尺寸可以不同。这里的秩、元素类型与读写方向显式给出。

```python
import intentdsl as I

@I.kernel
def center(x: I.In[I.f32, ("M", "N")], y: I.Out[I.f32, ("M", "N")]):
    values = x[:, :]
    mean = I.mean(values, axis=1, acc=I.f32)
    y[:, :] = values - mean[:, None]
```

`I.Out` 只写。更新时若要读旧值，使用 `I.InOut`。内核通过写输出视图发布结果。可用 `@I.fn` 提取表达式，用 `@I.program` 组合调用，用 `I.require` 声明输入约束。形状检查无法证明任意函数的结合律。

还可以为输入和输出共用一个受约束的类型参数 T。`I.In[T, ("*B", "N")]` 的前导维度可为空，也可以是一个批次元组。绑定后得到具体的秩。见[语言规则和可运行推导](language.zh-CN.md)。

## 03  选择遍历语义

| 形式 | 作者承诺与编译器权限 |
| --- | --- |
| `I.reduce` | 在数值合同允许时，满足结合律和交换律的合并允许重分组和置换。初值只应用一次。 |
| `I.scan` | 保留每个前缀的方向与包含规则。 |
| `I.region_fold` | 连续分段后按序合并相邻摘要。跨段置换需要额外依据。 |
| `I.region_scan` | 按序组合状态转移，输出要求的各段结果。 |
| `I.ordered` | 逐步传递状态，独立列仍可并行。 |

对于非交换合并，先合并 (a,b) 和 (c,d) 保持原序，改成 (a,c) 和 (b,d) 就改变了顺序。严格浮点模式可能连前一种重分组也不允许。开快速数学前先读[数值规则](architecture.md)。

## 04  增加一个输出字段

对照[统计程序](../examples/attention/statistics.py)与[区间概率程序](../examples/attention/interval_mass.py)。设峰值为 m，所有有效位置的 exp(score − m) 都应加入分母。只有 [lo, hi) 内的项进入新增分子。257 个等分数位置上，[47, 138) 应得到 91/257。若得到 1，先检查分母是否也被掩码过滤。

```sh
python examples/check_summary.py
python examples/trace_fold.py --emit run/source
python docs/trace_attention.py --target triton --emit run/attention
```

只有最后一条命令需要对应的设备和运行时。脚本将一项、四项和五项输出分别与独立计算比较。在导出的 IR 和目标源码中查看查询块、K/V 遍历、因果边界和每个输出的写回。

![三种执行模型](assets/execution.png)

## 05  限定调优预算并重放决策

编译器筛出合法候选，再根据设备成本排序。默认最多尝试四个完整方案。一种结构搭配两种启动设置占两个名额。多次调用的程序按整个执行计划计费。因资源限制而失败的原生编译也算一次尝试。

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

用 `tuning=False` 仅依靠模型选择，或用 `tuning={"candidates": [pair]}` 指定候选列表。多阶段程序和持久缓存见[重放说明](artifact.md)。报告成本时区分首次编译、新进程命中缓存和复用已准备调用。

## 06  按层定位问题

依次检查形状与类型、最小参考输出和目标源码。以加权 Gram 损失为例，可以复用对称的分数。当权重或目标不对称时，直接把一侧三角形的损失翻倍会改变结果。先[比较两种执行方案](../examples/weighted_loss.py)，再考察性能。

```sh
INTENT_CPU_THREADS=8 OMP_NUM_THREADS=8 python examples/weighted_loss.py --target mojo --weighted --emit run/weighted
```

工作线程数会影响行面板高度。比较 `run/weighted/` 中的 `full.mlir` 和 `paired.mlir`。在八线程 Xeon 上，只有后者出现 `cpu.symmetric_product`。行面板短到装不满一个向量时，两种设置可能生成相同代码。两者都必须和完整的 FP64 表达式一致。

### 在编辑器中查询手册

```sh
python -m pip install 'intentdsl[manual]'
```

把 MCP 的标准输入输出命令设置为 `intentdsl-manual`。用 `unfold` 在 [2, 7, 13, 19] 上取 3 × 3 窗口并补边一格，再将结果与 [17, 7, 3, 3]、`bchwij,fcij->bfhw` 传给 `contraction`。结果应为 [2, 17, 13, 19]。这些只读工具无需加速器。

## 07  扩展编译器

新增语义从[类型化 KIR](../levels/algorithm/kir/)入手。新增执行组织看[共享分析](../levels/structured/shared/)及对应的[执行层](../levels/execution/)或[存储层](../levels/storage/)。局部实现放到[目标出口](../exits/)，明确形状、布局、精度和容量条件。合法性判断不依赖程序名称。测试中加入相邻正例和必须拒绝优化的近似反例。

[语言参考](../python/intentdsl/authoring.md) · [源码结构](build-map.md) · [目标跟踪](trace_attention.py) · [IntentBench](https://github.com/Tianchen-ai/intentbench)
