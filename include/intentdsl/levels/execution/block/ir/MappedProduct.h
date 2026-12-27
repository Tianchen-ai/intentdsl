#pragma once

#include "intentdsl/levels/algorithm/kir/ir/Performance.h"

namespace intentdsl::block {
struct OwnerMachine;
struct MappedProductShape {
  int64_t m, n, k;
  bool projectedF32 = false;
  bool maskedEdges = false;
  bool rowOperands = false;
  bool compoundDepth = false;
  bool shortProjection() const {
    return projectedF32 && maskedEdges && compoundDepth &&
           m >= 4 && n >= 128 && k >= 16 && k <= 32;
  }
  int64_t depth() const { return projectedF32 ? 16 : 32; }
  int64_t depth(int64_t rows, int64_t cols, const OwnerMachine *) const;
  int64_t depthParts(int64_t rows, int64_t cols, const OwnerMachine *,
                     int64_t participants) const;
  std::pair<int64_t, int64_t> tile(int64_t owners,
                                  const OwnerMachine *machine = nullptr) const;
  int64_t blocks(int64_t rows, int64_t columns) const {
    return (m / rows + (m % rows != 0)) * (n / columns + (n % columns != 0));
  }
};

struct SplitMappedProductInfo {
  MappedProductShape shape;
  double packedRhsBytes = 0.0;
  double lhsElemBytes = 2.0;
  double outElemBytes = 2.0;
  bool sameLhsOutType = false;
};

void planMappedProduct(mlir::Operation &, const CallFacts *);
struct StripTraffic {
  double sourceBytes = 0., resultBytes = 0.;
  int64_t independentLiveWords = 0, duplicateWords = 0, residentWords = 0;
  int64_t steps = 0;
};
std::optional<StripTraffic> stripTraffic(mlir::Operation &, const CallFacts &,
                                         unsigned axis, int64_t rows,
                                         const compiler::TargetProfile &);
std::optional<MappedProductShape> mappedProductShape(mlir::Operation &,
                                                     const CallFacts *);
std::optional<SplitMappedProductInfo>
splitMappedProductInfo(mlir::Operation &,
                       const intentdsl::compiler::TargetProfile &);
bool validSplitMappedTile(mlir::Operation &,
                          const intentdsl::compiler::TargetProfile &, int64_t tm,
                          int64_t tn, int64_t tk, int64_t splitKind);
} // namespace intentdsl::block
