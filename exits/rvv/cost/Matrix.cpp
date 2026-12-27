#include "../legalize/Matrix.h"
#include "../legalize/Ordered.h"
#include "intentdsl/levels/execution/cpu/cost/PanelLayout.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include <algorithm>
#include <cmath>
#include "llvm/Support/MathExtras.h"

namespace intentdsl::rvv_pipeline {
bool supportsNativeSimdPanel(const intentdsl::compiler::TargetProfile &profile,
                             int64_t rows, int64_t columns, int64_t depth) {
  auto *machine = profile.services.get<intentdsl::cpu::RowMachine>();
  int64_t lanes = machine ? machine->vectorBits / 32 : 0;
  if (!profile.features.count("v") || !lanes || rows <= 0 || columns <= 0 ||
      depth <= 0 || columns < lanes)
    return false;
  // Each independent output strip needs an accumulator. Reserve two groups
  // for the RHS and the conversion of a narrow RHS before its FMA.
  auto groups = llvm::divideCeil(columns, lanes);
  return groups <= machine->ownerRegisters / (rows + 2) &&
         depth <= machine->ownerStackBytes / 4 / (rows + columns);
}

int64_t packedScoreDepth(const intentdsl::compiler::TargetProfile &profile, int64_t rows,
                         int64_t columns, int64_t depth, int64_t registerDepth) {
  if (depth <= registerDepth || !supportsNativeSimdPanel(profile, rows, columns, depth))
    return registerDepth;
  return intentdsl::cpu::orderedPackedScoreDepth(
      *profile.services.get<intentdsl::cpu::RowMachine>(), rows, columns, depth,
      registerDepth);
}

void nativePanelCost(intentdsl::compiler::Pipeline &u) {
  u.costModels.push_back(
      {"native-panels", "levels/execution/cpu::matrix-partition", "3",
        [](mlir::Operation *op, const intentdsl::compiler::StructuralCandidate &c,
           intentdsl::compiler::CostContext &ctx)
            -> llvm::Expected<intentdsl::compiler::CostEstimate> {
          const auto t = mlir::cast<mlir::DenseI64ArrayAttr>(c.value);
          auto &dot = intentdsl::cpu::calculation(*op);
          intentdsl::compiler::CostEstimate e;
          e.scope = "one native task";
          e.bottleneck = "SIMD/RVV register file and local array supply";
          auto g = intentdsl::kir::contractionShape(
              dot, op->getOperand(0),
              *ctx.target.services.get<intentdsl::CallFacts>());
          if (!g)
            return g.takeError();
          auto machine = ctx.target.services.get<intentdsl::cpu::RowMachine>();
          auto *rf = ctx.target.services.get<RecordFields>();
          int64_t workers = machine->workers;
          if (!rf || machine->vectorBits < 32 || t[3] <= 0)
            return llvm::createStringError("missing RVV register geometry");
          // Each live FP32 vector uses a register group. A fractional LMUL
          // still occupies one independently addressable register. Wider
          // logical packets split at the maximum supported LMUL.
          int64_t lanes = machine->vectorBits / 32;
          int64_t requested = llvm::PowerOf2Ceil(llvm::divideCeil(t[3] * 8, lanes));
          int64_t lmul8 = std::min(requested, rf->maxLmulEighths);
          int64_t group = std::max<int64_t>(1, lmul8 / 8);
          int64_t vl = std::max<int64_t>(1, lanes * lmul8 / 8);
          double columns = std::ceil(double(t[1]) / t[3]) * llvm::divideCeil(t[3], vl);
          int64_t vecRegs = rf->vectorRegisters;
          mlir::Type outElem =
              mlir::cast<mlir::MemRefType>(op->getOperand(0).getType())
                  .getElementType();
          mlir::Type lhsElem =
              mlir::cast<mlir::MemRefType>(dot.getOperand(0).getType())
                  .getElementType();
          bool rvvSoftBf16Out =
              machine->boundWidening && outElem.isBF16() &&
              !rf->zvfbfmin;
          bool rvvSoftBf16In =
              machine->boundWidening && lhsElem.isBF16() &&
              !rf->zvfbfmin;
          double rowRegs = columns * group;
          double epilogue = rvvSoftBf16Out ? 4 * rowRegs + 1 : 0;
          double temporaries = machine->boundWidening
              ? (3 + int(rvvSoftBf16In)) * rowRegs + 4
              : rowRegs + 2;
          double live = std::max(epilogue, t[0] * rowRegs + temporaries);
          double spill = std::max(0.0, live - vecRegs) * (machine->vectorBits / 8) *
                         2.0 * g->k;

          bool dynamicColTail = (g->n > t[1]) && (g->n % t[1] != 0);

          int64_t packCode = t.size() > 4 ? t[4] : 0;
          bool registerFma =
              t.size() == 6 &&
              ctx.target.services.get<intentdsl::cpu::MatrixMachine>()
                  ->contracts[t[5]].registerFma;
          double rawElemBytes =
              (dot.getName().stripDialect() == "scaled_contract" ||
               dot.getName().stripDialect() == "quant_contract")
                  ? 4.0
                  : double(lhsElem.getIntOrFloatBitWidth()) / 8.0;
          double inBytes = (packCode == 3 ||
                            (dot.getName().stripDialect() == "window_contract" &&
                             packCode == 1))
                               ? 4.0
                               : rawElemBytes;
          bool inF32 = (inBytes == 4.0 && !lhsElem.isInteger(32));

          double effRows =
              std::min<double>(std::max<int64_t>(1, g->m), t[0]);
          double maxLiveRows =
              std::max(1.0, std::floor((vecRegs - temporaries) / rowRegs));
          double simultaneousRows =
              inF32 ? std::min<double>(effRows, maxLiveRows)
                    : (machine->boundWidening
                           ? (rawElemBytes == 1.0
                                  ? std::min<double>(effRows, 2.0)
                                  : 1.0)
                           : std::min<double>(effRows, maxLiveRows));
          // A widened panel with a narrow output cannot use the FP32 outer
          // product. materializeSoftwarePanel shares an RHS across at most
          // two rows, or just one row for ragged or odd row counts.
          if (machine->boundWidening && packCode == 3 && !outElem.isF32())
            simultaneousRows = std::min(
                effRows, !intentdsl::kir::contractOffsets(dot) && g->m % 2 == 0
                             ? 2.0 : 1.0);
          if (registerFma)
            simultaneousRows = effRows;
          double reloads =
              (std::ceil(effRows / simultaneousRows) - 1.0) * t[1] * g->k *
              inBytes;

          double arrayCopyBytes =
              machine->boundWidening
                  ? (dynamicColTail ? 2.0 * effRows * t[1] * 4.0 * g->k : 0.0)
                  : ((effRows + double(t[1])) * g->k * (inBytes + 1.0) +
                     effRows * t[1] * 5.0);
          if (registerFma)
            arrayCopyBytes = 0.0;
          if (registerFma && g->routed) {
            // An expert contributes at most one partial panel per contiguous
            // interval. Its live FP32 rows are copied and the rest zero-filled.
            double blocks = intentdsl::cpu::matrixRowBlocks(*g, t[0]);
            double tailFraction = std::min(1.0, g->batches / blocks);
            arrayCopyBytes = tailFraction * 2.0 * t[0] * g->k * sizeof(float);
            e.terms["estimated_routed_tail_copy_bytes"] = {arrayCopyBytes, "B"};
          }

          double inLoopWiden =
              !inF32 ? double(g->k) * (columns + effRows) *
                           (machine->boundWidening ? 1.5 : 1.0)
                     : 0.0;
          double l1Loads = double(g->k) * (effRows + columns);

          double packGatherPerWaveNs = 0.0;
          if (packCode != 0 && dot.getName().stripDialect() == "contract") {
            auto *facts = ctx.target.services.get<intentdsl::CallFacts>();
            auto rhsArg = mlir::dyn_cast<mlir::BlockArgument>(dot.getOperand(1));
            if (facts && rhsArg &&
                rhsArg.getArgNumber() < facts->arguments.size()) {
              int rhsK = dot.getAttrOfType<mlir::IntegerAttr>("rhs_k").getInt();
              int rhsBatch =
                  dot.getAttrOfType<mlir::IntegerAttr>("rhs_batch").getInt();
              int lhsBatch =
                  dot.getAttrOfType<mlir::IntegerAttr>("lhs_batch").getInt();
              int column = 0;
              while (column == rhsK || column == rhsBatch)
                ++column;
              auto *argObj = facts->arguments[rhsArg.getArgNumber()].getAsObject();
              auto *strides = argObj ? argObj->getArray("strides") : nullptr;
              if (strides && size_t(column) < strides->size() &&
                  (*strides)[column].getAsInteger()) {
                double colStride =
                    std::abs(double(*(*strides)[column].getAsInteger()));
                double extraOnce = std::max(
                    0.0, std::min(64.0, colStride * rawElemBytes) - rawElemBytes);
                double rhsBanks = rhsBatch < 0 ? 1.0 : double(g->batches);
                double lhsBanks = lhsBatch < 0 ? 1.0 : double(g->batches);
                double jobs = intentdsl::cpu::matrixRowBlocks(*g, t[0]) *
                              std::ceil(double(g->n) / t[1]);
                double waves =
                    std::max(1.0, std::ceil(jobs / std::max<int64_t>(1, workers)));
                auto read1Bw = intentdsl::quantity(ctx, "read_1", "B/ns");
                auto write1Bw = intentdsl::quantity(ctx, "write_1", "B/ns");
                if ((packCode == 1 || packCode == 2) && read1Bw && *read1Bw > 0.0) {
                  double gatherBytes = rhsBanks * double(g->n) * g->k * extraOnce;
                  packGatherPerWaveNs += (gatherBytes / *read1Bw) / waves;
                } else if (packCode == 3 && lhsElem.isF32() && write1Bw &&
                           *write1Bw > 0.0) {
                  double redundantAllocBytes =
                      (lhsBanks * double(g->m) + rhsBanks * double(g->n)) *
                      g->k * 4.0;
                  packGatherPerWaveNs +=
                      (redundantAllocBytes / *write1Bw) / waves;
                }
              }
            }
          }

          e.terms["vector_register_budget"] = {double(vecRegs), "count"};
          e.terms["accumulator_lmul"] = {lmul8 / 8.0, "ratio"};
          e.terms["live_vector_registers"] = {live, "count"};
          e.terms["native_simultaneous_rows"] = {simultaneousRows, "count"};
          e.terms["rhs_reloads"] = {reloads, "B"};
          e.terms["local_array_bytes"] = {arrayCopyBytes, "B"};
          e.terms["spill_bytes_per_task"] = {spill, "B"};
          auto bw = intentdsl::quantity(ctx, "read_1_private_bw", "B/ns"),
               writeBw = intentdsl::quantity(ctx, "write_1_private_bw", "B/ns"),
               rate = intentdsl::quantity(ctx, "vector", "FLOP/ns");
          if (bw && writeBw && rate) {
            double widths = workers * t[3];
            e.timeNs = packGatherPerWaveNs + reloads / *bw +
                       ((spill + arrayCopyBytes) / 2.0) * workers *
                           (1.0 / *bw + 1.0 / *writeBw) +
                       ((l1Loads * 0.6 + inLoopWiden) * widths) / *rate;
          } else if (bw) {
            e.timeNs =
                packGatherPerWaveNs + (reloads + spill + arrayCopyBytes) / *bw;
          } else {
            // Uncalibrated lower bound: one FP32 FMA or one VLEN-sized
            // transfer per issue. No fixed byte width from another ISA.
            double effRate = 2.0 * lanes;
            e.timeNs = packGatherPerWaveNs +
                       (reloads + spill + arrayCopyBytes) / (machine->vectorBits / 8.0) +
                       ((l1Loads * 0.6 + inLoopWiden) * t[3]) / effRate;
          }
          return e;
        }});
}
} // namespace intentdsl::rvv_pipeline
