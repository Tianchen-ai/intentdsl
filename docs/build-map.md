# IntentDSL

IntentDSL is a typed MLIR-based compiler for expressing algorithmic intent and lowering one program through target-local execution pipelines.

## Structure

- `python/intentdsl` contains the author-facing language and compiler API.
- `levels/algorithm/kir` defines the canonical typed intent representation.
- `levels/structured/shared` contains target-independent legality and fold analyses.
- `levels/execution/block` plans resident GPU ownership and segmented reductions.
- `levels/execution/cpu` forms CPU owners, vector loops, matrix tasks, and host scheduling.
- `levels/storage/dsa` handles explicit local storage, transfers, tails, and reuse.
- `exits/` contains typed target terminals for Triton, cuTile, BANG C, Mojo, and RVV.

The shared layers decide legality and structure. A target terminal owns hardware capabilities, cost data, and source emission.

## Build

Requires LLVM/MLIR 20 and Ninja.

    cmake -S . -B build -G Ninja \
      -DMLIR_DIR=/usr/lib/llvm-20/lib/cmake/mlir \
      -DLLVM_DIR=/usr/lib/llvm-20/lib/cmake/llvm \
      -DCMAKE_BUILD_TYPE=Release
    cmake --build build -j

The Python package loads `libintentdsl.so`. `intentdsl.exits()` reports the public target manifest and device kind.

## Examples

Start with the [tensor authoring guide](tensors.md) for typed views,
reductions, indexed reads and contractions over logical windows.
The [language reference](../python/intentdsl/authoring.md) also works as a
read-only MCP server. Install the optional dependencies with
`python -m pip install '.[manual]'` and use `intentdsl-manual` as the
stdio command. Try `lookup` with `axes ij -> ji : i*` or check a window
and its contraction with `unfold` and `contraction`. These tools share the
frontend's shape rules and run without a device. The structured `result`
from `unfold` can be used directly as the `left` argument of `contraction`.
Inspect `shape`, `permutation`, `left`, `right`, `left_batch` and
`right_batch` in the returned object.

The [projection examples](../examples/linalg/projections.py) use the same
surface for a filter bank, an image projection with bias, and three
reductions over matrix products. For the Gram residual the target can be
asymmetric. Sharing a product tile with its transpose still requires
evaluating both residuals. To inspect this distinction, set the exit
option `reuse_symmetric_products` to `false` and compare the two plans.
The [ordered examples](../examples/linalg/elimination.py) show a private
working copy for elimination without pivoting and a first-winner
selection over the remaining rows of a column. The selection exposes
independent columns with `I.parallel`. Its inner `I.ordered` loop keeps
the diagonal seed and the first winner on ties.

`examples/attention/statistics.py` demonstrates one causal fold that publishes output, entropy, and higher-order moments from one K/V traversal. `examples/quantization/records.py` contains portable packed-record programs and `python/intentdsl/runtime/rvv/kernels/native.h` contains the small native RVV primitives used by the RVV terminal.

Use the [build and execution guide](artifact.md) to install the compiler,
run an attention example against a dense NumPy calculation, and inspect
the selected strategy. The [architecture guide](architecture.md)
describes the numerical permissions and the local product contracts.
To see how one, four and five outputs change the generated code, run
`python docs/trace_attention.py --target triton --emit out/trace` on a
supported GPU. The same [walkthrough](artifact.md#trace-a-causal-fold)
also accepts `cutile`, `mojo`, `rvv` and `bangc`.
