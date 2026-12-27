# Developing an operator with IntentDSL

Start from the mathematical call. Name the inputs, outputs, dtypes, effects and required precision. Write down a reference that does not share the same decomposition. A short task request can include all of this in one paragraph.

1. Choose the author algorithm. Use a reduction when only the final result matters and permutation is permitted. A prefix needs a scan. A noncommutative transition can compose in order. An exact carried dependence needs `I.ordered`.
2. Select the smallest representative input. A row length of 257 exposes a tail with common hardware tile sizes. Include empty contributions, ties and nonfinite values when the definition permits them.
3. Use the [language manual](../README.md) to check view shapes, contracted axes and casts. Supply explicit output and alias contracts. Test a conflicting shape as well as one correct shape.
4. Check the algorithm first. For a fold, compare a whole summary with all splits of a short input. For a scan, also compare emitted values under a nonzero initial state. For indirect writes, establish uniqueness or use a reduction.
5. Compile and inspect. `python examples/trace_fold.py --emit build/attention` shows the same three author definitions through five exits. Look for the expected number of traversals and the placement of the carried state. The resulting source is not an execution result.
6. On a configured machine, compare all observable outputs with the independent calculation. Check mutations and buffer identity. Separate startup work from steady calls and compare like-for-like outputs with [IntentBench](https://github.com/Tianchen-ai/intentbench).

For a compiler extension, identify the legality condition in the common IR. Preserve the ordinary path if an optional optimization does not apply. Put implementation-specific layouts and resource limits in the target. Exercise a second consumer and a nearby case where the rewrite must decline.
