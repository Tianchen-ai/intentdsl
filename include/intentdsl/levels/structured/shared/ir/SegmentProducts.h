#pragma once
#include "intentdsl/levels/structured/shared/ir/SegmentReduction.h"

namespace intentdsl::shared {
// Bind two contractions and their normalization purely from SSA roles.
// The caller proves layout, segment bounds and publication ownership.
struct ProductBinding {
  struct ScoreTerm {
    mlir::Value rows, keys;
    int64_t depth;
    // Each projected key bank can have its own grouping. The value bank
    // retains the independent grouping on ProductBinding.
    llvm::SmallVector<int64_t> groups;
  };
  // Applied in source order between the score contraction(s) and the
  // final scale. Preserve each map's rounding and denormal attributes
  // independently. The right operand, when present, is an owner invariant.
  struct ScoreStep {
    mlir::Operation *op;
    mlir::Value parameter;
  };
  mlir::Value rows, keys, values, result, scale, denominator;
  mlir::FloatAttr factor;
  llvm::SmallVector<int64_t> groups;
  mlir::Type element;
  bool reciprocal;
  // Opt in to a left-associated sum of independently rounded scores.
  // Single-product clients continue to reject additional terms. Indexed
  // groups retain the gather SSA value, including its logical coordinates.
  bool naturalExponent = false;
  mlir::Operation *logarithm = nullptr;
  // Preserve an explicit base conversion after the rounded log.
  mlir::FloatAttr logScale;
  static std::optional<ProductBinding> get(
      const SegmentReduction &, const NormalizedMoment &,
      llvm::SmallVectorImpl<ScoreTerm> *terms = nullptr,
      llvm::SmallVectorImpl<ScoreStep> *steps = nullptr);
};

// Closed scalar expressions proved against both arms of the merge. The
// three sections compute member contributions, rebase previous fields,
// and publish outputs. Negative references name incoming fields, other
// references name earlier nodes in the same section. Call check before use.
struct FieldMaps {
  mlir::ArrayAttr input;
  mlir::OpBuilder &b;
  mlir::Location loc;
  int64_t count = 1;
  bool check(mlir::func::FuncOp fn, int64_t rank);
  // A restriction applies only to this term. The consumer supplies the
  // actual member coordinate(s) of the scalar, packet or local panel.
  using Restrict = llvm::function_ref<mlir::Value(mlir::Value, mlir::ArrayAttr)>;
  llvm::SmallVector<mlir::Value> apply(unsigned phase, mlir::Value first,
                                       mlir::Value second, mlir::ValueRange fields = {},
                                       Restrict restrictTerm = {});
  mlir::Value destination(mlir::func::FuncOp fn, unsigned i);
};

// A pair of products sharing a normalized reduction. The connecting map
// has an inclusive prefix, a scalar scale and one rounded weight. Keep
// logical cut points independent of each execution model's physical tiles.
struct SegmentProducts {
  mlir::Value rows, members, values, result, scale;
  int64_t rowCount, memberCount, depth, columns, width;
  mlir::FloatAttr factor;
  bool bounded, joined, memberValidity;
  mlir::ArrayAttr fields;
  mlir::DenseI64ArrayAttr groups;
  // A prefix may project several outer query owners onto a common input
  // owner. This is independent of clipping the reduction interval.
  mlir::DenseI64ArrayAttr prefixGroups;
  bool approximateDivision;
  static void expose(const SegmentReduction &, const NormalizedMoment &,
                     const CallFacts &, int64_t width, bool bounded,
                     bool joined);
  static std::optional<SegmentProducts> get(mlir::func::FuncOp,
                                            mlir::Operation &space,
                                            bool acceptFields = false);
};
} // namespace intentdsl::shared
