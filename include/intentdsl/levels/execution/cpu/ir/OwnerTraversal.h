#pragma once
#include "intentdsl/levels/execution/cpu/ir/Owners.h"
namespace intentdsl::cpu {
// Consecutive owners may visit one input interval even when the author's
// innermost owner is a split of that interval. Writes remain owner-local.
struct OwnerReuse {
  unsigned axis;
  int64_t group, extent;
  double readBytes;
  mlir::Value quotient;
  bool repeatable;
  bool disjointPublications;
  int64_t streamWidth;
  bool supports(int64_t lanes, int64_t grain) const {
    if (lanes < 1 || grain % lanes)
      return false;
    if (extent % lanes == 0)
      return group % lanes == 0;
    // A contiguous stream may instead use a masked final packet. No
    // column is published by two workers, even for a one-element tail.
    if (lanes == streamWidth && extent >= lanes && extent <= INT64_MAX - (lanes - 1))
      return true;
    // Shift the last packet inward. Both packets touching the overlap must
    // belong to one host task, even across consecutive planes.
    return repeatable && !quotient && extent >= lanes &&
           extent <= INT64_MAX - (lanes - 1) && grain / 2 >= lanes &&
           llvm::divideCeil(extent, lanes) * lanes % grain == 0;
  }
};
std::optional<OwnerReuse> sharedInterval(mlir::Operation *, const CallFacts &,
                                         const RowMachine &,
                                         std::optional<unsigned> axis = {});
bool invariantOwnerValue(mlir::Value, mlir::Operation &, const OwnerReuse &);
mlir::FailureOr<llvm::DenseSet<mlir::Operation *>>
commonOwnerOperations(mlir::Operation &, const OwnerReuse &);
mlir::LogicalResult markCommonOwnerOperations(mlir::Operation &,
                                              const OwnerReuse *);
// Group independent, contiguous states inside one program instance. Each
// widened lane still visits every time step, including all publications.
bool projectStatePackets(mlir::func::FuncOp, mlir::Operation &, const RowMachine &,
                         const CallFacts &, unsigned axis, int64_t lanes,
                         int64_t extent, int64_t grain);
llvm::SmallVector<unsigned> ownerRadices(mlir::Operation &);
} // namespace intentdsl::cpu
