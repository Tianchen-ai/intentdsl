#pragma once

#include "intentdsl/Target/Translation.h"
#include "intentdsl/exits/bangc/ir/Dialect.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Interfaces/InferIntRangeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::bangc_pipeline {
class Rules {
public:
  explicit Rules(intentdsl::compiler::TerminalPrinter &printer) : printer(printer) {}

  template <typename Op>
  intentdsl::compiler::PrintRule &rule() {
    return printer.operations[Op::getOperationName().str()];
  }

  template <typename Op, typename Fn>
  void enter(Fn fn) {
    rule<Op>() = intentdsl::compiler::PrintRule::local(
        [fn](const intentdsl::compiler::LocalOpView &view, intentdsl::compiler::PrintPoint pt,
             intentdsl::compiler::PrintContext &ctx) -> llvm::Error {
          if (pt == intentdsl::compiler::PrintPoint::Enter)
            return fn(view, ctx);
          return llvm::Error::success();
        });
  }

private:
  intentdsl::compiler::TerminalPrinter &printer;
};

std::string ctype(mlir::Type type);
void registerCallableRules(Rules &rules);
void registerControlRules(Rules &rules);
void registerMemoryRules(Rules &rules);
void registerScalarRules(Rules &rules);
} // namespace intentdsl::bangc_pipeline
