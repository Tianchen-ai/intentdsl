# IntentDSL

[English](README.md) · **简体中文**　·　[使用手册](https://tianchen-ai.github.io/intentdsl/zh/)　·　[示例](examples/README.zh-CN.md)　·　[PyPI](https://pypi.org/project/intentdsl/)　·　[IntentBench](https://github.com/Tianchen-ai/intentbench)

用 Python 写出张量算法，在 MLIR 中查看编译决策，在目标源码里检查实际执行方式。**IntentDSL** 支持 Triton、cuTile、Mojo、RVV C 和 BANG C 五个目标。

![IntentDSL](docs/assets/overview.png)

## 快速上手

```sh
python -m pip install intentdsl
intentdsl layout
python -m intentdsl.examples.inspect_algorithm --output gram.mlir
```

最后一条命令会检查卷积窗口的形状，并把 Gram 残差的算法 IR 写入文件，不需要加速器。预编译包内含 LLVM 和 MLIR，适用于 Linux x86‑64、glibc 2.35 及以上、Python 3.10 及以上。其他环境请参阅[源码构建说明](docs/artifact.md)。

## 两步写出一组滤波器

在信号上取逻辑窗口，再把通道和五个采样点与每个滤波器做收缩。`b`、`f`、`t` 分别表示批次、滤波器和时间。编译器可以在使用窗口的位置直接读取样本。

```python
import intentdsl as I

@I.kernel
def filter_bank(
    signal: I.In[I.f32, ("B", "C", "T")],
    filters: I.In[I.f32, ("F", "C", 5)],
    result: I.Out[I.f32, ("B", "F", "T")],
):
    windows = I.unfold(signal, (5,), padding=2)
    result[:, :, :] = I.einsum("bctk,fck->bft", windows, filters, acc=I.f32)
```

下例直接导入[随包提供的函数](examples/linalg/projections.py)。在已安装 PyTorch、CUDA 与 Triton 的环境中可和参考实现比对。

```python
import torch
import intentdsl as I
from intentdsl.examples.linalg.projections import filter_bank

x = torch.randn(2, 16, 1024, device="cuda")
w = torch.randn(32, 16, 5, device="cuda")
run = I.jit(filter_bank, backend="triton", tuning={"budget": 4})
y = run(x, w)
torch.testing.assert_close(y, torch.nn.functional.conv1d(x, w, padding=2),
                           rtol=2e-4, atol=2e-4)
```

## 沿一个程序读懂编译器

| 步骤 | 阅读入口 |
| --- | --- |
| 形状、读写与归约 | [手册](docs/README.zh-CN.md) · [API](python/intentdsl/authoring.md) |
| 为 Attention 增加第五个输出 | [统计量](examples/attention/statistics.py) · [区间概率质量](examples/attention/interval_mass.py) |
| 检查任务划分和存储位置 | [体系结构](docs/architecture.md) · [跟踪程序](docs/trace_attention.py) |
| 使用目标工具链运行 | [构建和回放](docs/artifact.md) · `intentdsl doctor` |
| 接入只读语言手册 | `python -m pip install 'intentdsl[manual]'` · `intentdsl-manual` |

## 同一份程序在不同硬件上的表现

五个程序分别使用逻辑窗口或矩阵乘。每格为规则尺寸和带尾部尺寸相对 PyTorch 加速比的几何平均，末列为该目标全部十项的几何平均。数值对应这组实验及其输入规模。

![窗口与矩阵乘实验](docs/assets/transfer.png)

[分组数据](docs/assets/transfer.csv) · [GPU 结果](docs/assets/gpu.png) · [源码导读](docs/build-map.md) · [Apache 2.0](LICENSE) · [第三方声明](NOTICE)
