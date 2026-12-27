# IntentDSL

[English](README.md) · **简体中文**　·　[中文 Wiki](https://tianchen-ai.github.io/intentdsl/zh/wiki/)　·　[示例](examples/README.zh-CN.md)　·　[PyPI](https://pypi.org/project/intentdsl/)　·　[IntentBench](https://github.com/Tianchen-ai/intentbench)

用 Python 写出张量算法，在 MLIR 中查看编译决策，在目标源码里检查实际执行方式。**IntentDSL** 支持 Triton、cuTile、Mojo、RVV C 和 BANG C 五个目标。

![IntentDSL](docs/assets/overview.png)

[总览原图](docs/assets/overview.pdf) · [安装与第一次运行](docs/start.zh-CN.md) · [编译器原理](docs/compiler.zh-CN.md) · [硬件结果](docs/results.zh-CN.md) · [编程助手与 MCP](agent/README.zh-CN.md)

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

torch.backends.cudnn.allow_tf32 = False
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

## 同一份算法，五个目标

在源码仓库根目录运行两条命令即可观察区间概率如何从算法落到五种目标语言。只需安装编译器，生成代码过程无需设备。

```sh
python examples/check_summary.py
python examples/trace_fold.py --emit build/attention
```

[算法、状态与类型](docs/language.zh-CN.md) · [三个输出版本的编译过程](examples/trace_fold.py) · [真机数值检查](docs/trace_attention.py)

### 从一个可运行的例子入手

在仓库根目录执行下面的命令。第一条只需编译器。第二条使用本机的 Mojo 编译器运行程序，并逐元素对照 FP64 参考结果。

```sh
python examples/demo/rmsnorm_demo.py --emit build/rmsnorm
python examples/demo/rmsnorm_demo.py --run mojo
```

[读 RMSNorm 源码](examples/demo/rmsnorm_demo.py) · [最小 CUDA 示例](examples/first_kernel.py) · [带尾部的矩阵损失](examples/weighted_loss.py)

## 编译器如何组织计算

因果 Attention 的同一行需要保存跨分段的状态。GPU 让一个程序实例负责一组查询行，CPU 把多组查询行组织成任务，MLU 还要为本地数据安排搬运和复用。

![Attention 的 GPU、CPU 和片上存储执行方式](docs/assets/execution.png)

[执行模型原图](docs/assets/execution.pdf) · [逐步读懂编译过程](docs/compiler.zh-CN.md) · [源码目录](docs/build-map.md)

```mermaid
flowchart TD
    P["Python · @I.kernel / @I.program"] --> K["类型化 KIR · 形状、状态和效果"]
    K --> S["共享分析 · 域、归约和乘积"]
    S --> B["块级 IR · 任务分配和遍历"]
    S --> C["CPU IR · 任务和面板"]
    B --> T["Triton"]
    B --> U["cuTile"]
    B --> D["DSA IR · 片上存储和搬运"]
    D --> M["BANG C"]
    C --> J["Mojo"]
    C --> V["RVV C"]
    classDef core fill:#E9EFF4,stroke:#55728A,color:#142635
    classDef impl fill:#E0F0EE,stroke:#4A827F,color:#13332E
    class P,K,S,B,C,D core
    class T,U,J,V,M impl
```

## 同一算子在各设备上的实测

下图选出八项 GPU 算子。最右侧汇总全部 44 个手写 Triton 对照。灰色代表参考，蓝色和红色分别代表生成的 Triton 与 cuTile。加速比为参考时延除以生成时延。

![GPU 对照](docs/assets/gpu.png)

[图件 PDF](docs/assets/eval-gpu-triton-reference.pdf) · [以 32 个手写 cuTile 程序为参考](docs/assets/eval-gpu-cutile-reference.pdf) · [304 项原始比较](docs/assets/gpu-cases.csv)

在 Xeon 上，参考分别为手写 Mojo、Modular/MAX 和 PyTorch。另两组对照分别使用 K1 上的 GGML 与 MLU370 上的库实现。各组独立汇总。

![Xeon、K1 和 MLU370 对照](docs/assets/processors.png)

[各组样本和时延](docs/results.zh-CN.md) · [五个出口的独立算子套件](https://github.com/Tianchen-ai/intentbench/tree/main/results/operators)

## 同一份程序在不同硬件上的表现

每个子图比较五个算子在两种尺寸下相对 PyTorch 的加速比。实心柱表示规则尺寸，斜线柱表示带尾部尺寸。GM 是该设备和目标语言上全部十项加速比的几何平均。

![窗口与矩阵乘实验](docs/assets/transfer.png)

Filter 和 Image 分别为一维滤波和二维图像特征计算。Gram、Cross 和 Energy 对应 Gram 残差、交叉乘积残差及投影后每行的平方范数。两种形状复用相同的算法定义。

[原图 PDF](docs/assets/window-products.pdf) · [输入形状和计时](docs/assets/windows.csv) · [分组数据](docs/assets/transfer.csv) · [Triton 来源的 GPU 算子](docs/assets/gpu.png) · [源码导读](docs/build-map.md) · [Apache 2.0](LICENSE) · [第三方声明](NOTICE)

## 编程助手和开发

使用 `python -m pip install 'intentdsl[manual]'` 安装语言手册。运行 `python agent/check_manual.py` 可以在本机通过标准输入输出连接六个只读工具。先检查窗口和收缩形状，再编译和验证程序。

[MCP 配置](agent/README.zh-CN.md) · [开发和测试](CONTRIBUTING.zh-CN.md) · [版本说明](CHANGELOG.md)
