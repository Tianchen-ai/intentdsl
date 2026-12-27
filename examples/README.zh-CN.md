# IntentDSL 示例

[English](README.md) · **简体中文** · [手册](../docs/README.zh-CN.md) · [主页](../README.zh-CN.md)

安装 IntentDSL 后，从仓库根目录开始。前三条命令无需设备，后两条分别需要 CUDA 与 Triton、配有 Mojo 的 CPU。

```sh
python examples/inspect_algorithm.py --output gram.mlir
python examples/check_summary.py
python examples/trace_fold.py --emit build/attention
python examples/first_kernel.py
INTENT_CPU_THREADS=8 OMP_NUM_THREADS=8 python examples/weighted_loss.py --target mojo --weighted --emit run/weighted
```

最后一条命令输出两种调度的 MLIR 和 Mojo 源码。先比较 `full.mlir` 与 `paired.mlir`，通过 `cpu.symmetric_product` 判断是否真正复用了对称乘积。

[RMSNorm 完整示例](demo/rmsnorm_demo.py)使用 `--emit build/rmsnorm` 写出五种目标源码。加上 `--run mojo` 可在有 Mojo 的机器上逐元素验数。也可选择 `triton`、`cutile`、`rvv` 或 `bangc` 并配置对应的运行环境。

| 阅读入口 | 可尝试的变化 |
| --- | --- |
| [逐行 Softmax](first_kernel.py) | 查看 FP16 输入、FP32 归约和结果转换。 |
| [窗口与矩阵乘](linalg/projections.py) | 修改通道数或滤波器形状。 |
| [消元](linalg/elimination.py) | 找到下一个主元必须等待的读取。 |
| [注意力](attention/statistics.py) · [区间概率](attention/interval_mass.py) | 跟踪新增字段从局部摘要到最终归一化的变化。 |
| [Gated Delta](recurrences/delta.py) | 比较逐 token 与分块更新矩阵状态的方式。 |
| [量化记录](quantization/records.py) | 检查分组长度、位偏移及累加器类型。 |

按领域浏览其余程序。

[注意力](attention/) · [逐元素](elementwise/) · [索引](indexing/) · [线性代数](linalg/) · [量化](quantization/) · [递推](recurrences/) · [归约](reductions/)
