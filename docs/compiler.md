# From a logical fold to five target programs

**English** · [简体中文](compiler.zh-CN.md) · [Handbook](README.md) · [Language](language.md)

## Trace a difficult row

Run `python examples/trace_fold.py --emit build/attention`. Inspect `build/attention/triton/interval_mass` for an FP16 call with two heads, 257 queries, 257 keys and head width 64. Start with the final query. It sees all 257 keys. The first query sees only one. Each needs the same output types, including the probability in [lo, hi).

1. **Find the source.** Open [interval_mass.py](../examples/attention/interval_mass.py). The selected numerator has an extra predicate. The value numerator and denominator still cover the whole visible region. Restricting the denominator would answer a different question.
2. **Find the law.** In `kir@canonical.mlir` locate `kir.region_fold`. Compare the source tuple with the fixed operands. Track the maximum, mass and selected mass through the two regions. The merge rescales the numerator and denominator to the same peak.
3. **Find the owner.** The example SM90 profile selects 16 query rows by 128 keys. The 17th owner for each head writes only one row. In `block@segments.mlir` find the program index, the complete prefix and the diagonal with its tail masks.
4. **Find the local products.** In `triton@fragments.mlir` follow the two products. In `kernel.py` one `tl.dot` forms scores. The other receives the rescaled accumulator as an input. Both the loop and boundary code contain these operations.
5. **Verify every field.** The saved source is inspectable on a laptop. On a configured host, `python docs/trace_attention.py --target triton --emit run/triton` checks the numerical results against a dense calculation. The real device profile may select a different plan.

![Three placements for the same row state](assets/execution.png)

## Read the pipeline by responsibility

| Decision | Implementation | A useful negative case |
| --- | --- | --- |
| Shared shapes, effects and helper signatures | [Frontend](../python/intentdsl/unified/) and [KIR verifier](../levels/algorithm/kir/ir/Canonical.cpp) | An emitted axis differs from the source length. |
| Reuse of already computed quantities | [Common analysis](../levels/structured/shared/analysis/) | The second input of a cross product is independent. Symmetric reuse would be wrong. |
| Field scaling after a peak change | [Normalized moments](../levels/structured/shared/analysis/NormalizedMoment.cpp) | A centered field also needs an offset proportional to the mass. |
| GPU owners and panel traversal | [Block](../levels/execution/block/) | The final visible panel is incomplete. A full unmasked read is illegal. |
| CPU distribution, panel and vector selection | [CPU](../levels/execution/cpu/) | Reassociating adjacent regions does not authorize permuting alternate lanes. |
| Local storage and transfers | [DSA](../levels/storage/dsa/) | A buffer cannot be reused before its last consumer. |

For cuTile inspect `cutile@fragments.mlir`. For Mojo and RVV C compare `cpu@panels.mlir` with `cpu@vectorized.mlir`. BANG C adds explicit local storage and transfer scheduling in `dsa@supplied.mlir`. Look in each target's `plan.json` before interpreting a particular loop nest.

## Change a local implementation

The [SM90 exercise](inspect_gpu_product.py) fixes a square partition and a guarded lookahead. On a compatible GPU run `python docs/inspect_gpu_product.py --size 128 --emit run/pair`. Compare the ordinary and paired sources and their outer IR.

[PairedMma.cpp](../exits/triton/transforms/PairedMma.cpp) checks independence, alignment, capacities and numerical permissions. [Implementations.cpp](../exits/triton/ir/Implementations.cpp) binds the local operation. The [Gluon implementation](../python/intentdsl/runtime/triton/kernels/paired_mma.py) specifies the MMA layout, buffer lifetime and waits. The first product may be consumed while the second remains pending. Discarding the register input of that pending product would be unsafe.

The general technique applies to other targets. Give the compiler a local operation with verifiable preconditions. Keep global traversal, placement and reuse decisions visible in the surrounding IR. The [architecture reference](architecture.md) gives more detail on permissions, CPU panels and framework integration. [Contributing](../CONTRIBUTING.md) explains where tests belong.
