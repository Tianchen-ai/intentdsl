# 安装与第一次运行

[English](start.md) · **简体中文** · [手册](README.zh-CN.md) · [示例](../examples/README.zh-CN.md)

## 选择安装方式

预编译的 Linux x86-64 wheel 要求 Python 3.10 或更新版本、glibc 2.35 或更新版本。它带有编译器和所需的 LLVM/MLIR 库。已有应用依赖特定版本的 PyTorch 或驱动时，可以单独建立 Python 环境。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --only-binary=intentdsl intentdsl
intentdsl layout
python -m intentdsl.examples.inspect_algorithm --output gram.mlir
```

最后一条命令先打印投影的结果形状 `(2, 17, 13, 19)`，再写出 Gram 残差的算法 IR。打开生成文件，找到同一个输入的两次读取。这一步无需加速卡、PyTorch 或厂商编译器。[发布页](https://github.com/Tianchen-ai/intentdsl/releases/latest)同时提供 wheel 和源码压缩包。下载后可用 `python -m pip install` 加文件路径安装。

### 从源码编译

其他平台请准备 C++20 编译器、Ninja、CMake 3.22 或更新版本，以及配套的 LLVM 和 MLIR 20 开发包。从仓库根目录执行，按实际安装位置修改 CMake 路径。

```sh
export CMAKE_ARGS="-DMLIR_DIR=/usr/lib/llvm-20/lib/cmake/mlir -DLLVM_DIR=/usr/lib/llvm-20/lib/cmake/llvm"
export CMAKE_BUILD_PARALLEL_LEVEL=8
python -m pip install -e .
```

如需直接构建动态库，请参考[原生构建与重放](artifact.md)。x86 预制面板可选用 oneDNN 3.13 或更高的 3.x 版本，需要事先开启实验微核接口，在编译前指定路径，并在运行时加载同一版本的库。内联路径可以独立工作。

## 检查一个 RMSNorm 算法

在克隆好的仓库根目录运行。

```sh
python examples/demo/rmsnorm_demo.py --emit build/rmsnorm
```

输入的每一行 x 和增益向量 g 决定 `x * g / sqrt(mean(x*x) + eps)`。默认输入为五行、每行 257 列，最后一个元素用来检查尾部处理。[算法定义](../examples/reductions/ops.py)指定累加和类型转换，[驱动](../examples/demo/rmsnorm_demo.py)用 FP64 独立计算参考值。

先打开 `build/rmsnorm/algorithm.mlir`。每个目标目录中有目标源码及 `plan.json`。此处用示例设备参数编译，不产生计时结果。

## 选择本机执行目标

| 目标 | 运行环境 | 参数 |
| --- | --- | --- |
| GPU，Triton | PyTorch、CUDA 驱动和兼容的 Triton | `--run triton` |
| GPU，cuTile | PyTorch、CUDA 和 cuda-tile | `--run cutile` |
| CPU，Mojo | PATH 里可用的 `mojo` 和 NumPy | `--run mojo` |
| CPU，RVV C | 支持向量扩展的 RISC-V 主机及对应的 C 编译器 | `--run rvv` |
| MLU，BANG C | Neuware、CNCC、PyTorch 和配套的 torch-mlu | `--run bangc` |

例如，在装有 Mojo 的 CPU 主机上执行。

```sh
intentdsl doctor --backend mojo
python examples/demo/rmsnorm_demo.py --run mojo
python examples/demo/rmsnorm_demo.py --run mojo --rows 3 --width 1024
```

程序先核对形状和 FP32 类型，再逐元素比较独立参考结果。GPU 和 MLU 版本在绑定参数前将数据放到对应设备。`doctor` 只检查工具链，运行示例才能得到数值结论。

## 常见问题

| 现象 | 建议检查 |
| --- | --- |
| pip 找不到合适的 wheel | 核对 `python --version`、`uname -m` 和 `ldd --version`。其他平台使用源码编译。 |
| 加载到另一个编译器 | 运行 `python -c "import intentdsl as I; print(I.__file__, I.library_path())"`。使用 wheel 时检查旧的 `PYTHONPATH` 和 `INTENTDSL_LIBRARY`。 |
| 有源码却运行失败 | 对所选目标执行 `intentdsl doctor --backend TARGET`，分别确认张量位置、编译工具链和驱动。 |
| 只有尾部不一致 | 对比最后一块的坐标和掩码，尝试只让最后一个位置有效。 |
| 调优后耗时变化 | 保存结构和启动行，在相同输入上按[调优示例](README.zh-CN.md)重放两个配置。 |

接下来可以[沿编译流程看状态怎么传递](compiler.zh-CN.md)，也可以[连接 MCP 手册](../agent/README.zh-CN.md)。
