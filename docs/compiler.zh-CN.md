# 从逻辑分段到五个目标程序

[English](compiler.md) · **简体中文** · [手册](README.zh-CN.md) · [语言](language.zh-CN.md)

## 从最容易出错的一行开始

执行 `python examples/trace_fold.py --emit build/attention`。打开 `build/attention/triton/interval_mass`。示例使用两个头，查询和键的长度均为 257，头宽为 64，输入为 FP16。最后一个查询看得到全部 257 个键，第一个查询只看得到一个键。两者都要返回向量和多个行统计量，其中包含 [lo, hi) 的概率。

1. **读算法。** [interval_mass.py](../examples/attention/interval_mass.py) 中，区间条件只作用于新增的分子。向量分子和分母始终包含所有可见的键。把同一个条件用于分母就改变了问题。
2. **读合并规则。** 在 `kir@canonical.mlir` 找到 `kir.region_fold`，比较随分段切片的源和每段共用的操作数。沿最大值、质量和选中部分的质量追踪各字段。合并时，分子和分母要换到同一最大值基准。
3. **找负责输出的任务。** 示例中的 SM90 配置选择 16 行查询与 128 个键。每个头的第 17 个任务只写一行。在 `block@segments.mlir` 中寻找程序编号、完整前缀和带有边界掩码的对角段。
4. **找两次矩阵乘。** 沿 `triton@fragments.mlir` 里的乘积读到 `kernel.py`。一次 `tl.dot` 生成分数，另一次的累加器输入已经过缩放。主循环与边界代码都能看到这两种操作。
5. **逐个核对输出。** 以上源码检查无需设备。配置好真实目标后，用 `python docs/trace_attention.py --target triton --emit run/triton` 对照独立的稠密计算。真实设备可能选择不同分块。

![同一行状态的三种组织方式](assets/execution.png)

## 按问题找编译阶段

| 选择 | 实现位置 | 不能忽略的反例 |
| --- | --- | --- |
| 共享维度、读写和辅助函数签名 | [前端](../python/intentdsl/unified/)和 [KIR 验证](../levels/algorithm/kir/ir/Canonical.cpp) | 发射结果的长度与对应源区间不一致。 |
| 已有计算能否共享 | [共享分析](../levels/structured/shared/analysis/) | 交叉乘积的两个输入独立，不能沿对角线复用。 |
| 最大值变化后多个字段如何更新 | [归一化矩](../levels/structured/shared/analysis/NormalizedMoment.cpp) | 中心化项除了缩放还需要加上与总质量成比例的偏移。 |
| GPU 查询行归属及遍历 | [Block 层](../levels/execution/block/) | 最后一个可见段不完整，不能整块无掩码读取。 |
| CPU 任务、面板和向量 | [CPU 层](../levels/execution/cpu/) | 可以相邻合并不代表可以奇偶交错。 |
| 片上存储和搬运 | [DSA 层](../levels/storage/dsa/) | 缓冲在最后一次使用结束前不能覆盖。 |

cuTile 可读 `cutile@fragments.mlir`。对于 Mojo 和 RVV C，可以对比 `cpu@panels.mlir` 与 `cpu@vectorized.mlir`。BANG C 在 `dsa@supplied.mlir` 中体现显式搬运和布局。解释循环前，先打开目标目录的 `plan.json` 看参数。

## 如何替换一段局部计算

[SM90 示例](inspect_gpu_product.py)固定方形分块和带保护的前瞻。在支持该机制的 GPU 上执行 `python docs/inspect_gpu_product.py --size 128 --emit run/pair`，比较普通版与成对发射版的源码和外围 IR。

[PairedMma.cpp](../exits/triton/transforms/PairedMma.cpp)检查数据依赖、对齐、容量和数值许可。[Implementations.cpp](../exits/triton/ir/Implementations.cpp)负责绑定局部操作。[Gluon 实现](../python/intentdsl/runtime/triton/kernels/paired_mma.py)指定 MMA 布局、缓冲生存期和等待点。第一个结果可用时，第二个乘积可能仍在执行，其寄存器操作数必须继续存活。

扩展其他目标时也遵循这个分工。局部实现声明可检查的前提。遍历、数据放置和复用决策保留在外围 IR 中。更多细节见[架构说明](architecture.md)和[开发指南](../CONTRIBUTING.zh-CN.md)。
