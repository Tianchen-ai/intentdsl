#pragma once
#include "intentdsl/levels/structured/shared/ir/SegmentProducts.h"
#include "llvm/Support/MathExtras.h"
#include <cstdint>

namespace intentdsl::dsa::panel {
// Additional scalar fields use the same private reduction arena. Only
// complete, checked expressions can request these buffers.
struct ProductFields {
  int64_t count = 1, nodes = 0, outputs = 0;
  bool centered = false;
  // A prefix with a proved geometric participation test can overwrite its
  // accumulator if the physical row group never straddles a segment start.
  bool joinedPrefix = false;
  static std::optional<ProductFields> get(mlir::func::FuncOp, int64_t rank,
                                           const shared::SegmentProducts &);
};

// Byte offsets in one private arena. A score tile becomes the weight tile
// after the row reduction. The projected output persists across all strips.
struct ProductWorkspace {
  int64_t size = 0;
  int64_t rows, keys, values, transposed, scores, narrowed;
  int64_t peak, mass, update, result, scratch, temporary;
  int64_t centered = 0;
  llvm::SmallVector<int64_t> terms, carries, partials, publication;
  ProductWorkspace(int64_t m, int64_t s, int64_t d, int64_t v, int64_t bank,
                   ProductFields fields) {
    auto take = [&](int64_t bytes) {
      int64_t off = size;
      size += llvm::alignTo(bytes, 128);
      return off;
    };
    rows = take(2 * m * d);
    keys = take(2 * s * d);
    values = take(2 * s * v);
    transposed = take(2 * s * v);
    scores = take(4 * m * s);
    narrowed = take(2 * m * std::max(s, v));
    peak = take(4 * m);
    mass = take(4 * m);
    update = take(4 * m * v);
    // Reuse the dead score panel for the final quotient. The grouped
    // division certificate reads its original dividend on exceptional lanes.
    result = fields.joinedPrefix && s % m == 0 && v <= s
                 ? update : take(4 * m * v);
    if (fields.centered)
      centered = take(4 * m * s);
    for (int64_t i = 0; i < fields.nodes; ++i)
      terms.push_back(take(4 * m * s));
    for (int64_t i = 1; i < fields.count; ++i) {
      carries.push_back(take(4 * m));
      partials.push_back(take(4 * m));
    }
    for (int64_t i = 0; i < fields.outputs; ++i)
      publication.push_back(take(4 * m));
    scratch = take(2 * std::max<int64_t>(4096, m * std::max(s, v)));
    temporary = take(1536 + 4 * m * std::max(bank, v));
  }
};
} // namespace intentdsl::dsa::panel
