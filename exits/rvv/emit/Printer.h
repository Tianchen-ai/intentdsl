#pragma once

#include "intentdsl/Target/Translation.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSwitch.h"

#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::rvv_pipeline {
using namespace intentdsl::compiler;
using namespace mlir;
using namespace intentdsl::rvvhost;

inline void addEnterRule(
    TerminalPrinter &p, StringRef name,
    std::function<llvm::Error(const LocalOpView &, PrintContext &)> fn) {
  p.operations[name.str()] = PrintRule::local(
      [fn = std::move(fn)](const LocalOpView &view, PrintPoint point,
                           PrintContext &c) -> llvm::Error {
        if (point != PrintPoint::Enter)
          return llvm::Error::success();
        return fn(view, c);
      });
}
void addTaskRules(TerminalPrinter &p);
void addHostScalarRules(TerminalPrinter &p);
void addHostControlRules(TerminalPrinter &p);
void addHostMemoryRules(TerminalPrinter &p);
void addHostEntryRules(TerminalPrinter &p);
} // namespace intentdsl::rvv_pipeline
