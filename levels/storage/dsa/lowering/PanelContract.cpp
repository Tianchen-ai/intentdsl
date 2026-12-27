#include "PanelTiling.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/storage/dsa/ir/FilterSlice.h"

namespace intentdsl::dsa::panel {
namespace {
// Read promotion still wraps each private view in a staging region.
// Inspect the exact value that region will yield on inlining. The DSA
// verifier repeats both checks on the resulting direct local views.
Value stagedView(Value value) {
  if (auto stage = value.getDefiningOp<scf::ExecuteRegionOp>()) {
    if (!llvm::hasSingleElement(stage.getRegion()))
      return {};
    auto term = dyn_cast<scf::YieldOp>(stage.getRegion().front().getTerminator());
    if (!term)
      return {};
    return term.getOperand(cast<OpResult>(value).getResultNumber());
  }
  return value;
}
} // namespace

void PanelTiling::product(arith::MulFOp productOp, Value outF32, Value lhsHalf,
                          Value rhsFilterMajor, int64_t Kdim, int64_t Cdim,
                          bool accumulate) {
  auto runWram = [&](bool guardedWindow) {
    auto canPack = [&]() {
      if (!(halfTy.isF32() || halfTy.isF16()) ||
          (accumulate && (M <= 1 || Cdim > S)))
        return false;
      auto rhs = stagedView(rhsFilterMajor), lhs = stagedView(lhsHalf);
      auto local = b.getStringAttr("private");
      return lhs && rhs &&
             hasFullPanelFilter<LocalViewOp, LocalAllocOp, LocalAllocOp>(
                 filter, rhs, Cdim, Kdim, b.getStringAttr("weights"), local) &&
             disjointPrivatePanels<LocalViewOp, LocalAllocOp>(
                 accumulate ? panelWork : outF32, lhs, rhs, M, Cdim, Kdim, local);
    };
    auto contract = [&](Value dst, Value rhs, bool carry) {
      emitPanelContract(b, *productOp, dst, lhsHalf, rhs, filter, M,
                        bankColumns, Kdim, carry, guardedWindow);
    };
    if (Cdim == bankColumns) {
      fence(FenceScope::Compute);
      transfer(filter, rhsFilterMajor, cI64(bankColumns * Kdim));
      contract(outF32, rhsFilterMajor, accumulate);
      fence(FenceScope::Compute);
    } else if (Cdim < bankColumns) {
      // A complete group of rows forms a legal filter itself. Compute
      // the product in transposed output order, keeping K unchanged.
      if (M == bankColumns && Kdim == S && Cdim <= S && halfTy.isF32() &&
          productOp->hasTrait<OpTrait::IsCommutative>()) {
        fence(FenceScope::Compute);
        transfer(filter, lhsHalf, cI64(M * Kdim));
        emitPanelContract(b, *productOp, convTmp, rhsFilterMajor, lhsHalf,
                          filter, Cdim, M, Kdim, false, guardedWindow);
        fence(FenceScope::Compute);
        b.create<TransposePanelOp>(loc, accumulate ? panelWork : outF32,
                                    convTmp, cI64(Cdim), cI64(M));
        fence(FenceScope::Compute);
        if (accumulate) {
          addStrip(outF32, outF32, panelWork, cI64(M * Cdim));
          fence(FenceScope::Compute);
        }
        return;
      }
      Value padNram = nramPtr(
          storage,
          cI64(layout().getAs<IntegerAttr>("conversion_offset").getInt() +
               M * bankColumns * 4),
          halfTy);
      fillVec(padNram, cI64(bankColumns * Kdim),
              b.create<arith::ConstantOp>(loc, b.getZeroAttr(halfTy)));
      fence(FenceScope::Compute);
      transfer(padNram, rhsFilterMajor, cI64(Cdim * Kdim));
      fence(FenceScope::Transfer);
      transfer(filter, padNram, cI64(bankColumns * Kdim));
      contract(convTmp, padNram, false);
      fence(FenceScope::Compute);
      if (M > 1 && Cdim <= S) {
        b.create<StridedTransferOp>(loc, accumulate ? panelWork : outF32, convTmp,
                                    cI64(Cdim), cI64(Cdim), cI64(bankColumns),
                                    cI64(M - 1), false);
        fence(FenceScope::Transfer);
        if (accumulate) {
          addStrip(outF32, outF32, panelWork, cI64(M * Cdim));
          fence(FenceScope::Compute);
        }
        return;
      }
      forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
        Value dstRow = makeAddr(outF32, {r}, {cI64(Cdim)});
        Value srcRow = makeAddr(convTmp, {r}, {cI64(bankColumns)});
        if (accumulate)
          addStrip(dstRow, dstRow, srcRow, cI64(Cdim));
        else
          transfer(dstRow, srcRow, cI64(Cdim));
      });
      fence(FenceScope::Compute);
    } else if (canPack()) {
      // Reuse the existing WRAM allocation when it can hold all channel
      // banks at once. Keep K intact and write the full output in place.
      fence(FenceScope::Compute);
      b.create<FilterSliceOp>(loc, filter, rhsFilterMajor, Cdim, Kdim, 0, Kdim);
      emitPanelContract(b, *productOp, accumulate ? panelWork : outF32,
                        lhsHalf, rhsFilterMajor, filter, M, Cdim, Kdim, false,
                        guardedWindow);
      fence(FenceScope::Compute);
      if (accumulate) {
        // Keep the original FP32 rounding before the carried state add.
        addStrip(outF32, outF32, panelWork, cI64(M * Cdim));
        fence(FenceScope::Compute);
      }
    } else {
      bool gather = M > 1 && Cdim % bankColumns == 0 &&
                    (!accumulate || Cdim <= S);
      forLoop(cI64(0), cI64(Cdim), cI64(bankColumns), [&](Value fOff) {
        Value fltSrc = makeAddr(rhsFilterMajor, {fOff}, {cI64(Kdim)});
        fence(FenceScope::Compute);
        transfer(filter, fltSrc, cI64(bankColumns * Kdim));
        contract(convTmp, fltSrc, false);
        fence(FenceScope::Compute);
        if (gather) {
          Value base = accumulate ? panelWork : outF32;
          b.create<StridedTransferOp>(loc, offset(base, fOff), convTmp,
                                      cI64(bankColumns), cI64(Cdim),
                                      cI64(bankColumns), cI64(M - 1), false);
          fence(FenceScope::Transfer);
          return;
        }
        forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
          Value dstRow = makeAddr(outF32, {r, fOff}, {cI64(Cdim), cI64(1)});
          Value srcRow = makeAddr(convTmp, {r}, {cI64(bankColumns)});
          if (accumulate)
            addStrip(dstRow, dstRow, srcRow, cI64(bankColumns));
          else
            transfer(dstRow, srcRow, cI64(bankColumns));
        });
      });
      if (gather && accumulate) {
        addStrip(outF32, outF32, panelWork, cI64(M * Cdim));
        fence(FenceScope::Compute);
      }
    }
  };

  if (halfTy.isBF16() && !kir::permitsBf16Dot(productOp)) {
    fence(FenceScope::Compute);
    auto scratch = layout().getAs<IntegerAttr>("guard_elements");
    Value okL =
        b.create<NormalProductPanelOp>(loc, b.getI1Type(), lhsHalf, magScratch,
                                       flagScratch, cI64(M * Kdim), scratch);
    Value okR = b.create<NormalProductPanelOp>(
        loc, b.getI1Type(), rhsFilterMajor, magScratch, flagScratch,
        cI64(Cdim * Kdim), scratch);
    Value bothOk = b.create<arith::AndIOp>(loc, okL, okR);
    ifThenElse(
        bothOk, {}, [&]() { runWram(/*guardedWindow=*/true); },
        [&]() {
          if (!accumulate)
            fillVec(outF32, cI64(M * Cdim), cF32(0.0f));
          fence(FenceScope::Compute);
          emitPanelContract(b, *productOp, outF32, lhsHalf, rhsFilterMajor,
                            filter, M, Cdim, Kdim, /*accumulate=*/true, /*guarded=*/false,
                            /*preserveSubnormals=*/true);
        });
  } else {
    runWram(/*guardedWindow=*/false);
  }
}
} // namespace intentdsl::dsa::panel
