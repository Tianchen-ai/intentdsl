#pragma once

#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace intentdsl::block {
std::optional<int64_t> foldDimension(mlir::memref::DimOp);
bool rectangularTokenLoad(kir::OwnerSlice, mlir::scf::ForOp);
// A complete panel may advance on a non-adjacent axis at a shifted
// origin. Each other coordinate must be invariant over the strip.
std::optional<unsigned> shiftedTokenAxis(kir::OwnerSlice, mlir::scf::ForOp,
                                         const CallFacts &, int64_t span);
bool fullFoldPanels(mlir::scf::ForOp, const CallFacts &, int64_t span);
// Length of an aligned, complete strip, even when its origin varies by owner.
std::optional<int64_t> fullFoldLength(mlir::scf::ForOp);
bool sharedCoordinate(mlir::Value, mlir::BlockArgument, mlir::scf::ForOp,
                      int64_t);
bool overlappingWindowBound(mlir::Value, mlir::BlockArgument, mlir::scf::ForOp,
                            int64_t);
bool sharedBounds(mlir::scf::ForOp, unsigned, int64_t);
int64_t alignedPageExtent(kir::OwnerSlice, mlir::scf::ForOp, const CallFacts &,
                          int64_t);
int64_t pageStreamExtent(kir::OwnerSlice, mlir::scf::ForOp, const CallFacts &);
mlir::Value causalPrefixOwner(mlir::scf::ForOp);
mlir::Value causalMaskOwner(mlir::scf::ForOp, bool *inclusive = nullptr);
} // namespace intentdsl::block
