# IntentDSL examples

**English** · [简体中文](README.zh-CN.md) · [Handbook](../docs/README.md) · [Home](../README.md)

Start from the repository root after installing IntentDSL. The first three commands need no device. The last two require CUDA with Triton and a CPU with Mojo, respectively.

```sh
python examples/inspect_algorithm.py --output gram.mlir
python examples/check_summary.py
python examples/trace_fold.py --emit build/attention
python examples/first_kernel.py
INTENT_CPU_THREADS=8 OMP_NUM_THREADS=8 python examples/weighted_loss.py --target mojo --weighted --emit run/weighted
```

The last command writes MLIR and Mojo source for both settings. Compare `full.mlir` and `paired.mlir` for the `cpu.symmetric_product` marker to see whether the compiler shared a product.

The [RMSNorm example](demo/rmsnorm_demo.py) writes five programs with `--emit build/rmsnorm`. Add `--run mojo` to check every element on a host with Mojo. You can also select `triton`, `cutile`, `rvv` or `bangc` on an appropriate device.

| Read | Try changing |
| --- | --- |
| [Row Softmax](first_kernel.py) | Trace FP16 input, FP32 reduction and the final cast. |
| [Windows and matrix products](linalg/projections.py) | Change the number of channels or the shape of a filter. |
| [Elimination](linalg/elimination.py) | Find the read that forces the next pivot to wait. |
| [Attention](attention/statistics.py) · [Interval mass](attention/interval_mass.py) | Follow a new field from local summary to the normalized result. |
| [Gated Delta](recurrences/delta.py) | Compare token and chunk updates to the matrix state. |
| [Record operations](quantization/records.py) | Check group lengths, bit offsets and accumulator types. |

Explore the remaining programs by domain.

[Attention](attention/) · [Elementwise](elementwise/) · [Indexing](indexing/) · [Linear algebra](linalg/) · [Quantization](quantization/) · [Recurrences](recurrences/) · [Reductions](reductions/)
