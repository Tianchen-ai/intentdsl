#pragma once
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/ADT/SmallVector.h"

namespace intentdsl::shared {

// Logical iteration space of a record fold. A member may be represented by
// several views with different payload widths, or by its absolute coordinate.
// No field name, backend or tile size participates in the analysis.
struct SegmentInput {
  enum Role { Rows, Members, RowCoordinates, MemberCoordinates, Scalar };
  Role role;
  mlir::Value value;
  unsigned payload = 0;
  // Number of consecutive owners sharing each physical outer coordinate.
  // The output projection is always one-to-one.
  llvm::SmallVector<int64_t, 2> groups{};
};

struct SegmentReduction {
  // Gathered folds may take their member count from a scalar per owner.
  // In that case members is an extent estimate for scheduling only.
  struct Indexed {
    mlir::Value count, memberLane, rowLane;
    llvm::SmallVector<mlir::Value, 3> owners;
    unsigned rowAxis = 0;
    // Nonzero only for a statically bounded, disjoint partition. The
    // last panel may be shorter than the declared partition width.
    mlir::Value intervalBase;
    int64_t intervalWidth = 0, intervalExtent = 0;
    bool clipped = false, groupedRows = false;
    // Only an explicitly enabled lookup-table domain has a per-member
    // predicate. It need not contain a single valid entry.
    mlir::Value memberPredicate;
    // A summary can broadcast that predicate across its query rows.
    mlir::Value broadcastMask;
    int64_t memberGroup = 0;
    // Pricing only. Adjacent offsets suggest a shared index table.
    // They place no bound on any individual run-time segment.
    int64_t estimatedPartitions = 1;
  };
  std::optional<Indexed> indexed;
  mlir::func::FuncOp function;
  mlir::Operation *fold = nullptr;
  llvm::SmallVector<int64_t> outer;
  int64_t rows = 0, members = 0;
  int64_t reductionAxis = 0;
  llvm::SmallVector<SegmentInput> inputs;
  llvm::SmallVector<mlir::Operation *> stores;
  llvm::SmallVector<mlir::Value> initial;
  llvm::SmallVector<mlir::Attribute> keys;
  unsigned elementBits = 0, featureWidth = 0, valueWidth = 0;
  unsigned reductions = 0, products = 0, vectorFields = 0;
  // The author can either fold a matrix along its member dimension or
  // explicitly iterate its rows and fold a vector into a scalar record.
  mlir::Value rowCoordinate;
  // A full true predicate with the exact shape of a row by member score.
  mlir::Value completeMembers;
  llvm::SmallVector<mlir::Value> rowReads;
  // A read-only scalar indexed by a projection of the parallel owner.
  // Each index is an outer induction variable, independent of the member.
  struct OwnerScalar {
    mlir::Value value;
    llvm::SmallVector<unsigned, 2> axes;
  };
  llvm::SmallVector<OwnerScalar, 2> ownerScalars;
  // Membership i - extent < j <= i in logical member coordinates.
  // This proves an interval, independently of whether missing members
  // produce an identity in every field of the author's record.
  struct Band {
    mlir::Value predicate;
    int64_t extent;
  };
  std::optional<Band> band;
  std::optional<Band> constantBand() const;
  bool hasMatrixInput() const { return !rowCoordinate && reductionAxis == 0; }

  // For a segment whose every coordinate is greater than every row,
  // can the summary be replaced by the supplied record identity?
  bool hasIdentitySuffix() const;
  mlir::Value inclusivePrefixTest() const;
  bool inspectRegions();

  static std::optional<SegmentReduction>
  analyze(mlir::func::FuncOp function, const CallFacts &facts,
          unsigned payloadLimit = 256, bool recognizeFullMask = false,
          bool allowUniformInputs = false);
  // Prove the owner bijection and the read-only member coordinate DAG.
  // Backends accepting shifted coordinates must implement signed division.
  enum class Selection { None, FlatTable, Masked };
  static std::optional<SegmentReduction>
  analyzeIndexed(mlir::func::FuncOp function, const CallFacts &facts,
                 unsigned payloadLimit = 256, bool allowOffsets = false,
                 bool contiguousIntervals = false, Selection selection = Selection::None);
};

// Field indices follow the identity. Unproved fields keep their original
// local summary and both sides of the original combine.
struct NormalizedMoment {
  struct Field {
    unsigned index;
    bool translated;
    mlir::Value carry;
  };
  unsigned valid, center, mass, moment;
  mlir::Value member, score, weight, localCenter, localValidity;
  // True only for the reduction of the same predicate used by the score
  // and weights, never for a comparison against a reduced score.
  bool memberValidity;
  mlir::Value mergedCenter, mergedValidity, scaledOldMoment;
  mlir::Operation *product;
  llvm::SmallVector<mlir::Value> local, merged;
  llvm::SmallVector<Field> rebased;
  static std::optional<NormalizedMoment> match(const SegmentReduction &, bool unmasked = false,
                                               bool allowUnrounded = false);
};
} // namespace intentdsl::shared
