#pragma once
#include "intentdsl/levels/storage/dsa/ir/Matrix.h"

namespace intentdsl::dsa {
// A cluster keeps a complete row panel of A in shared memory. All cores
// advance the same depth interval and own disjoint, adjacent columns of B.
struct ResidentLhsPlan {
  int64_t rows, columns, step, depth, width, groups;
  int64_t privateBytes() const {
    return 4 * rows * columns + 2 * step * (rows + 2 * columns);
  }
  int64_t sharedBytes() const { return 2 * rows * depth + 4 * width * step; }
  static std::optional<ResidentLhsPlan>
  get(block::MatrixAccess &, const MatrixStorage &, int64_t privateBudget);
};

// A cluster shares a depth slab of B. Each compute core owns a complete
// output tile and a pair of local [A, B] staging slots. Only the final
// writeback aliases a dead slot.
struct SharedRhsPlan {
  int64_t rows, columns, depth, slab, tail, groups;
  int64_t privateBytes() const {
    return 4 * rows * columns + 4 * (rows + columns) * depth + 2 * columns * depth;
  }
  static std::optional<SharedRhsPlan>
  get(block::MatrixAccess &, const MatrixStorage &, int64_t privateBudget);
};

// One work group owns a column panel for the entire M range. Each core
// retains its part of the RHS over all activation stages.
struct ResidentFilterPlan {
  int64_t rows, columns, depth, sliceDepth;
  // Nonzero when the cluster can stage both complete RHS stripes in
  // addition to the two activation buffers.
  int64_t sharedColumns = 0;
  int64_t privateBytes() const { return rows * (4 * depth + 6 * columns); }
  int64_t sharedBytes() const {
    return 4 * (rows * depth + sharedColumns * sliceDepth);
  }
  static std::optional<ResidentFilterPlan>
  get(block::MatrixAccess &, const MatrixStorage &, int64_t privateBudget);
};
} // namespace intentdsl::dsa
