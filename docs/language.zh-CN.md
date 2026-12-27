# IntentDSL 语言和编译

[English](language.md) · [作者手册](README.zh-CN.md) · [示例](../examples/README.zh-CN.md) · [完整接口](../python/intentdsl/authoring.md)

## 一次调用绑定什么

`@I.kernel` 用形参指定输入、输出和原位更新。内核写入输出视图，`@I.fn` 辅助函数可以返回值。`@I.program` 通过工作区、初始化与内核调用组合多个阶段。一次内核调用在设备端也可能展开成多次启动。

以 `T = I.DType("T", floating=True)` 和 `I.In[T, ("*B", "N")]` 为例。输入形状为 (7,) 的 FP16 向量时，批次维元组为空，N 为 7。换成形状为 (2, 3, 7) 的 FP32 张量时，批次维为 (2, 3)，T 为 FP32。一个调用中所有同名的 T、*B、N 必须分别一致。

`I.In[I.f16, ("M", "N")]` 始终有两个维度。M、N 可以随调用改变。若使用前导批次维包，编译器在绑定时把它展开成具体秩。数据类型、形状及目标能力共同决定能否生成对应实现。运行时读取的偏移量或间接下标可以依输入变化。

[绑定逻辑](../python/intentdsl/signature.py) · [形状和类型单测](../test/kir/test_generic_signature.py)

## 写冲突

| 操作 | 要保证什么 |
| --- | --- |
| `I.In`、`I.Out`、`I.InOut` | 分别读、写和更新。运行时校验形状、元素类型、可写性及禁止的重叠。 |
| `I.parallel` | 各次迭代独立。使用不同的循环下标不一定写入不同的物理地址。 |
| `I.gather` | 在访问处提供掩码和填充值。`I.select` 的两个操作数都会求值。 |
| `I.scatter_unique` | 有效下标须在界内且目的地址互异。编译器无法事先知道任意索引张量的全部值。 |
| `I.scatter_reduce` | 对冲突给出明确的合并规则和初值。 |
| 私有缓冲和工作区 | 第一次读取前，先提供初值或完成定义写入。 |

例如向 [2, 2, 5] 三个下标写入 [3, 4, 6]，使用加法合并和零初值后，位置 2 得到 7，位置 5 得到 6。声明下标唯一就违反了这个输入的前提。可以对照[直方图与索引累加](../examples/indexing/ops.py)、[视图校验](../python/intentdsl/runtime/kir/binding/views.py)和[工作区检查](../test/kir/test_workspace_reads.py)。

## 连续区间如何合并

在[在线 Attention](../examples/attention/online.py) 中，R 是键、值和绝对位置构成的对齐区间。X 是各段共同读取的查询、查询坐标和缩放系数。切换 R 时 X 保持不变。

用 S 表示摘要类型，H 表示传入状态类型，Y(R) 表示这个区间的输出。把多个分量简写成一个元组后，回调的类型如下。

```text
summarize : (R, X) -> S
combine   : (S, S) -> S                     identity e : S
apply     : (S, H) -> H                     initial h : H
emit      : (R, H, X) -> Y(R)
```

设 F 是摘要函数，* 表示合并，++ 表示按原顺序拼接。对于相邻两段 A、B，作者提供的程序应满足相应等式。

```text
F(A ++ B, X) = F(A, X) * F(B, X)
e * a = a * e = a
apply(e, h) = h
apply(a * b, h) = apply(b, apply(a, h))
emit(A ++ B, h, X) = emit(A, h, X) ++ emit(B, apply(F(A, X), h), X)
```

`region_fold` 返回摘要，`region_scan` 还要返回每段对应的输出和最终状态。在[线性 Attention](../examples/recurrences/segments.py) 中，单位转移是零矩阵，实际传入状态可以是另一张矩阵。[前端](../python/intentdsl/unified/algebra.py)和[验证器](../levels/algorithm/kir/ir/Canonical.cpp)检查分段轴、回调实参和返回类型。任意回调是否满足以上等式，仍由作者负责。

`reduce` 在代数和数值许可下可以重排。`scan` 保留前缀，`region_fold` 允许相邻分段，跨段置换另需依据。`region_scan` 必须按序应用转移并输出结果。`ordered` 保留每一步的循环依赖。例如先乘二再加一得到 2x + 1，先加一再乘二则得到 2x + 2。函数复合满足结合律，也仍然存在这个顺序差别。

## 从四个输出到五个输出

[区间概率程序](../examples/attention/interval_mass.py)输出值向量、熵、概率平方和、立方和，以及指定区间内的概率。设局部峰值为 m，合并后的峰值为 M。以二为底计算时，换基准需要将局部权重乘以 r = 2^(m−M)。

| 字段 | 换到新峰值时的贡献 |
| --- | --- |
| 总权重、值向量分子、区间权重 | 乘以 r |
| 权重平方和、立方和 | 分别乘以 r²、r³ |
| 中心化一阶矩 C，总权重 Z | r × (C + (m−M) × Z) |

之后再把两侧贡献相加。只有最后一项的分子使用区间谓词。257 个位置有相同分数时，[47, 138) 的概率应为 91/257。空区间用有效位单独处理。有限数值下的推导不能替代对 NaN、无穷或近似计算的约定。

## 查看每一层的决定

```sh
python examples/check_summary.py
python examples/trace_fold.py --emit build/attention
```

第二条命令使用 (1, 2, 257, 64) 的输入和五份目标配置，仅生成代码。进入 `build/attention/triton/interval_mass/` 查看结果。

1. 在 `kir@canonical.mlir` 找到区域归约、矩阵收缩和区间权重。
2. 在 `block@segments.mlir` 查看任务、面板访问和局部状态。完全失效的后缀可以剪去，边界仍要保留掩码。
3. 对照 `triton@fragments.mlir` 与目标程序中的分数乘和加权值乘。循环主体及边界可能各有一对乘法指令。
4. CPU 路径的 `cpu@panels.mlir` 和 `cpu@vectorized.mlir` 展示面板和向量循环。MLU 路径的 `dsa@supplied.mlir` 展示显式传输。
5. 用 `plan.json` 核对物理结构与资源约束。设备执行和正确性检查由[运行示例](trace_attention.py)单独完成。

[SM90 局部实现](inspect_gpu_product.py)固定外围组织并替换块内计算。可以沿[合法性判断](../exits/triton/transforms/PairedMma.cpp)、[类型化绑定](../exits/triton/ir/Implementations.cpp)和 [Gluon 实现](../python/intentdsl/runtime/triton/kernels/paired_mma.py)查看线程束布局、共享内存及等待点。
