#pragma once
#include "intentdsl/levels/algorithm/kir/ir/ColumnFold.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
namespace intentdsl::block {
using kir::ColumnFold;
std::optional<ColumnFold> ownerColumnFold(mlir::Operation &space,
                                          const CallFacts &facts);
inline int64_t columnLiveWords(const ColumnFold &p) {
  // Two values, an i64 position and two predicates per selection lane.
  return p.indexed ? 6 : 1 + p.matrixReads;
}
inline bool fitsColumnFold(const ColumnFold &p, const OwnerMachine &m,
                           int64_t w, int64_t h) {
  if (p.flat) {
    // Only split a vector too large for a complete resident reduction.
    // Both stages use full tiles. The ordinary lowering handles tails.
    if (m.warpSize < 1 || w != 1 || h < m.warpSize || h >= p.rows ||
        !llvm::isPowerOf2_64(h) || p.rows % h || p.rows / h > 65535 ||
        !llvm::isPowerOf2_64(p.rows / h))
      return false;
    int64_t capacity = m.residentRegisters / columnLiveWords(p);
    int64_t mergeWords = p.indexed ? columnLiveWords(p) : 2;
    return p.rows > capacity && h <= capacity && p.rows / h <= m.residentRegisters / mergeWords;
  }
  if (h == p.rows) {
    // A complete column panel needs no global partials. Charge input
    // fragments and one live reduction tile against the target budget.
    return w >= 2 && w <= 128 && h >= m.warpSize && h > 0 &&
           llvm::isPowerOf2_64(w) && llvm::isPowerOf2_64(h) &&
           p.columns % w == 0 && p.columns / w <= INT32_MAX &&
           h <= m.residentRegisters / w / (1 + p.matrixReads);
  }
  // The split-stage ABI and its temporary storage currently require FP32.
  if (p.modular)
    return false;
  if (w <= 0 || h <= 0 || !llvm::isPowerOf2_64(w) || !llvm::isPowerOf2_64(h) ||
      w > 128 || h > 512 || p.columns % w || p.rows % h || p.rows / h < 2 ||
      p.rows / h > 65535 || p.columns / w > INT32_MAX ||
      !llvm::isPowerOf2_64(p.rows / h))
    return false;
  return w * std::max(h, p.rows / h) <= m.residentRegisters / 2;
}
void expandColumnFold(mlir::func::FuncOp, mlir::Operation &,
                      llvm::StringRef unit);
// Shared partial-result ABI. A producer writes a disjoint row fragment
// per workgroup. The original entry combines those fragments.
mlir::func::FuncOp columnStage(mlir::func::FuncOp, llvm::StringRef unit,
                              int64_t parts, int64_t cols, int64_t height,
                              int64_t width, bool selection,
                              int64_t warps = 4, int64_t stages = 1,
                              int64_t phases = 1, bool integerCarrier = false,
                              int64_t packedOperand = -1, int64_t residentBlocks = 0);
mlir::func::FuncOp stageRowTerms(mlir::func::FuncOp, mlir::Operation &, llvm::StringRef,
                                 const OwnerMachine &);
void stageRepeatedRows(mlir::func::FuncOp, mlir::Operation &, llvm::StringRef unit,
                       const OwnerMachine &);
struct Tiles;
bool appendColumnTile(Tiles &, mlir::Value ordinal, llvm::ArrayRef<int64_t> domain,
                      int64_t span, llvm::SmallVectorImpl<mlir::Value> &ids,
                      llvm::SmallVectorImpl<int64_t> &sizes);
mlir::Value tileRead(Tiles &, mlir::Value, mlir::ValueRange tileIds,
                     llvm::ArrayRef<int64_t> sizes);
void storeRow(Tiles &, mlir::Value, mlir::Value, mlir::Value column,
              int64_t width, mlir::Value part = {});
mlir::BlockArgument countPublicationMask(mlir::func::FuncOp, mlir::Operation &);
void distributeMaskRanks(Tiles &, mlir::BlockArgument, const OwnerMachine &);
} // namespace intentdsl::block
