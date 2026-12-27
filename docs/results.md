# Measuring complete operators

**English** · [简体中文](results.zh-CN.md) · [Handbook](README.md) · [IntentBench](https://github.com/Tianchen-ai/intentbench)

Each comparison measures the whole operation on one device. The numerator is the reference latency. The denominator is the generated latency. A speedup of 2× means the generated program takes half the time. Geometric means use the unrounded ratios for every task in a fixed group. These are recorded measurements. Installation and tuning choices for a new run are described in the [execution guide](artifact.md).

## Handwritten GPU programs

![Triton references](assets/gpu.png)

The eight examples are drawn from 44 common Triton tasks. Panel i includes all 44, even when a generated program is slower. For instance, the H100 Softmax point trails the reference while the H100 split-K attention example favors both generated paths.

![cuTile references](assets/cutile.png)

The second collection has 32 cuTile references. The two cards and two generated targets give (44 + 32) × 2 × 2 = 304 comparisons. The 5090 D and H100 can prefer different targets even on a fixed input. The next figure uses cuTile time divided by Triton time for each device. A value above one favors Triton.

![Per-task target preferences on both GPUs](assets/preference.png)

[Individual observations](assets/gpu-cases.csv) · [Group means](assets/gpu.csv) · [Triton figure](assets/eval-gpu-triton-reference.pdf) · [cuTile figure](assets/eval-gpu-cutile-reference.pdf)

## Native programs and accelerator libraries

![Native programs, PyTorch CPU, RISC-V and MLU](assets/processors.png)

| Platform | Reference | Cases | At least parity | GM speedup |
| :--- | :--- | ---: | ---: | ---: |
| x86 | PyTorch CPU | 180 | 140 | 2.680× |
| x86 | Authored Mojo | 2 | 2 | 1.546× |
| x86 | Modular/MAX | 5 | 1 | 0.997× |
| K1 | GGML | 6 | 6 | 1.428× |
| MLU370 | library | 6 | 1 | 1.088× |

The Xeon uses eight physical cores on one NUMA node. The K1 comparison uses one X60 core. Its quantized projections include activation quantization. Thirteen MLU370 cases have checked outputs. Six have matched library timings. The MLU mean above one reflects a large gain for state passing and smaller losses elsewhere.

[Group data](assets/processor-groups.csv) · [x86 native](assets/eval-cpu-mlu-native.pdf) · [PyTorch](assets/eval-cpu-mlu-pytorch.pdf) · [K1](assets/eval-cpu-mlu-riscv.pdf) · [MLU370](assets/eval-cpu-mlu-mlu.pdf)

## Which decision changed the result?

![Four optimization mechanisms and two local supply decisions](assets/mechanisms.png)

Each pair keeps the problem and comparison configuration fixed. Speedup is the time with one optimization disabled divided by the enabled time. The [22 matched pairs](assets/switches.csv) include five paths for each of four mechanisms plus two additional supply choices. The H100 pruning pair here uses 128 × 64 panels. A separate [four-way intervention](https://github.com/Tianchen-ai/intentbench/blob/main/docs/README.md) uses 128 × 128 panels and changes pipeline depth independently.

## Transfer to adjacent programs

![Window and matrix experiments](assets/transfer.png)

[Five programs](../examples/linalg/projections.py) each use a regular shape and a tail shape. The 60 measured pairs compare complete calls against PyTorch. A second test holds the Gram loss fixed and changes symmetric reuse. On the regular K1 case, 272 of 512 tiles suffice and the call is 1.658× as fast. The tail on 5090 D cuTile uses 15 of 25 tiles but runs at 0.850× the speed of the full grid. Saving arithmetic can reduce parallelism.

[Shape-level timings](assets/windows.csv) · [Gram schedules](assets/gram-schedules.csv) · [Transfer protocol](https://github.com/Tianchen-ai/intentbench/blob/main/docs/projection-transfer.md)

The [operator suite](https://github.com/Tianchen-ai/intentbench/tree/main/results/operators) gives a separate 204-case feature comparison. Its 51 tail checks contribute no times to any of the figures above.
