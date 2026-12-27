# 参与 IntentDSL 开发

[English](CONTRIBUTING.md) · **简体中文** · [源码安装](docs/start.zh-CN.md) · [编译器导读](docs/compiler.zh-CN.md)

## 用最小程序说明变化

提交能复现问题的算法、输入形状、步长、读写方向、精度和预期结果。涉及优化时，指出需要的代数或硬件条件。加入一个同族程序和一个只差一项条件的反例。可以只改写算法来获得的收益应当作为算法差别单列。

## 选择测试

| 修改范围 | 从这些测试开始 |
| --- | --- |
| 张量类型、形状、效果与回调 | [前端与 KIR](test/kir/) |
| CPU 任务、SIMD、Mojo 与 RVV | [CPU](test/cpu/) |
| GPU 访存、矩阵操作、片上状态 | [GPU](test/gpu/) |
| 片上空间与显式传输 | [专用加速器](test/dsa/) |
| 安装、MCP、设备无关示例 | [手册](test/kir/test_authoring_manual.py)和[示例](test/kir/test_fold_tutorial.py) |

从仓库根目录执行。测试源代码时请先安装本地编译器，并确保加载的是本地构建的动态库。

```sh
python -m pip install -e '.[test,manual]'
python -m pytest -q test/kir/test_generic_signature.py test/kir/test_fold_tutorial.py
python agent/check_manual.py
```

在没有 GPU 或 RISC-V 开发板的机器上，可以从仓库根目录检查各目标的生成代码。

```sh
python -m pytest -q -rs test/kir/test_exit_fastpaths.py
```

这里检查 RVV 向量化与别名、Mojo 向量指令及 BANG C 舍入。RVV 数值测试另需原生开发板和 PyTorch。运行设备相关测试前先执行 `intentdsl doctor --backend mojo` 或换用所需目标。缺少目标硬件或依赖时，测试输出会单独列出跳过项。

## 哪些工作放在评测仓

IR 合法性、变换前提、目标代码、JIT 绑定和数值回归都随编译器维护。独立参考、跨框架的工作量对齐、设备计时和结果聚合由 [IntentBench](https://github.com/Tianchen-ai/intentbench) 维护。

修改微核时，请保留类型化输入和输出边界。让公共分析做合法性判断，把布局和硬件资源限制放到对应出口。不要让例子名称决定优化。
