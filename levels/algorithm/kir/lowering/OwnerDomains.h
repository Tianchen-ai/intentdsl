#pragma once

#include "BoundExtent.h"
#include "OwnerAssembly.h"

namespace intentdsl::kir {

struct OwnerDomain {
  struct Axis {
    mlir::Value base;
    int64_t dimension;
  };

  struct Partition {
    mlir::Operation *loop = nullptr;
    Axis axis{};
    int64_t width = 0;
    int64_t extent = 0;
    llvm::DenseMap<mlir::Operation *, unsigned> positions;
  };
  std::optional<Partition> partition;
  struct LinearDomain {
    llvm::SmallVector<int64_t> radices;
    llvm::SmallVector<std::pair<mlir::Value, unsigned>> digits;
  };
  std::optional<LinearDomain> linear;
  llvm::SmallVector<mlir::Operation *> pointwiseCarries;
  llvm::SmallVector<Axis> axes;
  llvm::SmallVector<Forall> parallel;
  llvm::SmallDenseSet<mlir::Operation *> slicePublications;
  llvm::SmallDenseSet<mlir::Operation *> tiledStores;
  llvm::SmallVector<unsigned> freeAxes;
  bool serial = false;
  bool bucketFirst = false;
};

bool coversRectangularDomain(Forall root, mlir::ValueRange coords,
                             llvm::ArrayRef<int64_t> shape,
                             OwnerDomain::LinearDomain *record = nullptr);
mlir::FailureOr<OwnerDomain> analyzeOwnerDomain(mlir::func::FuncOp fn, Forall root,
                                              bool block, const CallFacts *facts);
bool independentBuckets(mlir::func::FuncOp fn, mlir::Operation &store,
                        const CallFacts *facts);
bool consumedBeforeStore(mlir::Operation &load, const CallFacts *facts);
bool sameCoordinate(mlir::Value a, mlir::Value b);
std::optional<int64_t> projectedVectorBound(mlir::Value result, const CallFacts *facts);
bool projectedReadsBeforeWrite(mlir::Operation &load, const CallFacts *facts,
                               llvm::SmallVectorImpl<mlir::Operation *> &reads);
mlir::Operation *finalPointwiseWrite(mlir::Operation &load, mlir::Operation *owner,
                                     const CallFacts *facts,
                                     llvm::SmallVectorImpl<mlir::Value> &scalars);

} // namespace intentdsl::kir
