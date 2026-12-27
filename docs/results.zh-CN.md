# 如何读完整算子的实测结果

[English](results.md) · **简体中文** · [手册](README.zh-CN.md) · [IntentBench](https://github.com/Tianchen-ai/intentbench)

比较单位是同一设备上的一次完整算子调用。加速比分子为参考时延，分母为生成实现的时延。2× 表示时延减半。每组几何平均使用该组全部任务的未舍入比值。下文使用已保存的实测结果。自行运行时，可参考[执行和调优说明](artifact.md)。

## 手写 GPU 参考

![手写 Triton 对照](assets/gpu.png)

上图展示 44 个共同任务中的八个。最右侧统计包括全部 44 个任务。以 H100 为例，Softmax 两条路径都落后于参考，分块分页解码的两条路径则都快于参考。

![手写 cuTile 对照](assets/cutile.png)

第二组含 32 个手写 cuTile 参考。两张卡和两种生成目标合计 (44 + 32) × 2 × 2 = 304 项比较。对于完全相同的输入，5090 D 和 H100 也可能偏好不同目标。下图用两张卡各自的 cuTile 时延除以 Triton 时延，大于 1 表示 Triton 更快。

![两张 GPU 上的目标偏好](assets/preference.png)

[逐任务时延](assets/gpu-cases.csv) · [分组统计](assets/gpu.csv) · [Triton 原图](assets/eval-gpu-triton-reference.pdf) · [cuTile 原图](assets/eval-gpu-cutile-reference.pdf)

## CPU 和专用加速器

![原生 CPU、PyTorch、RISC-V 和 MLU 比较](assets/processors.png)

| 平台 | 参考 | 比较数 | 至少持平 | 几何平均 |
| :--- | :--- | ---: | ---: | ---: |
| x86 | PyTorch CPU | 180 | 140 | 2.680× |
| x86 | 手写 Mojo | 2 | 2 | 1.546× |
| x86 | Modular/MAX | 5 | 1 | 0.997× |
| K1 | GGML | 6 | 6 | 1.428× |
| MLU370 | 算子库 | 6 | 1 | 1.088× |

Xeon 固定为同一 NUMA 节点上的八个物理核心。K1 使用一个 X60 核，量化投影包含激活量化。MLU370 有 13 项验数，其中 6 项有同口径库对照。状态传递的提升幅度大于其他几项的损失，因此该组均值超过 1。

[组数据](assets/processor-groups.csv) · [x86 原生](assets/eval-cpu-mlu-native.pdf) · [PyTorch](assets/eval-cpu-mlu-pytorch.pdf) · [K1](assets/eval-cpu-mlu-riscv.pdf) · [MLU370](assets/eval-cpu-mlu-mlu.pdf)

## 哪一项决策改变了表现

![四种通用优化和两项局部供给选择](assets/mechanisms.png)

每一对只改变一个开关，用关闭时延除以开启时延。[22 对结果](assets/switches.csv)覆盖四类机制的五条路径和两组局部供给选择。此图中 H100 因果剪枝使用 128 × 64 分块。独立改变流水深度的[四臂对比](https://github.com/Tianchen-ai/intentbench/blob/main/docs/README.zh-CN.md)使用 128 × 128 分块。

## 同类程序能否复用优化

![窗口和矩阵程序](assets/transfer.png)

[五个程序](../examples/linalg/projections.py)分别使用规则形状和带尾部的形状，共 60 项 PyTorch 对照。另一个实验固定 Gram 残差，只切换乘积对称复用。在 K1 的规则形状上，只需计算 512 块中的 272 块，加速 1.658×。在 5090 D cuTile 的尾部形状上，计算从 25 块减少到 15 块，却只有全网格速度的 0.850×。减少算术工作也可能损失并行度。

[逐形状时延](assets/windows.csv) · [Gram 面板数](assets/gram-schedules.csv) · [实验方法](https://github.com/Tianchen-ai/intentbench/blob/main/docs/projection-transfer.md)

另有[独立的 204 项算子套件](https://github.com/Tianchen-ai/intentbench/tree/main/results/operators)，其中 51 项尾部输入只做验数，不计入以上图件。
