#pragma once
#include "intentdsl/Target/Translation.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/PassManager.h"

namespace intentdsl::kir {
mlir::Value contractionInitializer(mlir::Operation *dot);
// Derive a rectangular owner domain from the publication of pure tensor values.
mlir::LogicalResult formElementwiseOwners(mlir::func::FuncOp fn);
// Returns false for programs without a segment or normalized weighted
// reduction.
mlir::FailureOr<bool> formPanelProgram(mlir::func::FuncOp,
                                       int64_t segmentWidth);
mlir::LogicalResult verifyPanelProgram(mlir::func::FuncOp,
                                       llvm::StringRef dialect);
void useCarryStorage(mlir::OpPassManager &, const CallFacts &);
// Execution models can retain a projected reduction's scalar combine until
// they choose a local implementation. No target layout enters the KIR.
using RecordBuilder = mlir::Operation *(*)(mlir::OpBuilder &, mlir::Location,
                                          mlir::ValueRange, mlir::ValueRange);
void lowerPanelOwners(mlir::OpPassManager &, llvm::StringRef, const CallFacts *,
                      bool integerNarrowCarry = false, int64_t residentMembers = 0,
                      int64_t foldMembers = 0, bool selectIndexed = true,
                      RecordBuilder recordBuilder = nullptr,
                      bool mappedRowGuards = false, int64_t privateElements = 0,
                      int64_t addressableBytes = 0);
struct MatrixFeatures {
  bool scaledE5M2 = false;
  bool sparsePanels = false;
  bool sparseRows = false;
  bool segmentedSlices = false;
  bool routedSlices = false;
  bool q4kRecordPanels = false;
  bool pairedPanels = false;
  bool pairedContiguousColumns = false;
  bool (*routedElementSupported)(mlir::Type) = nullptr;
  bool (*pairedTypesSupported)(mlir::Type input, mlir::Type output) = nullptr;
};
bool selectMatrix(mlir::func::FuncOp, MatrixFeatures, const CallFacts *);
void populateRecordFolds(mlir::RewritePatternSet &, const CallFacts *);
bool selectIndexedRows(mlir::func::FuncOp, mlir::Operation *, llvm::StringRef dialect,
                       const CallFacts *);
mlir::LogicalResult specializeShapes(mlir::func::FuncOp fn, const CallFacts *facts);
void buildPanels(mlir::OpPassManager &, llvm::StringRef dialect, int64_t width, MatrixFeatures, const CallFacts *, int64_t residentWidth = 0, bool binary64Rows = false);
enum class MathTarget { Triton, CuTile, RVV, Mojo, BangC };
void legalizeElementwise(mlir::OpPassManager &, MathTarget, bool nativeBinary64 = false);
void exposePanelArithmetic(mlir::func::FuncOp);
void legalizeArithmetic(mlir::OpPassManager &, MathTarget);
void legalizeArithmetic(mlir::ModuleOp, MathTarget);
void registerElementwisePrinter(intentdsl::compiler::TerminalPrinter &, MathTarget);
llvm::StringRef rvvMathKind(llvm::StringRef standardOp);
} // namespace intentdsl::kir
