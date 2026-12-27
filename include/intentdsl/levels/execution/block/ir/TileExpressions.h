#pragma once
#include "intentdsl/Target/Translation.h"
#include <functional>
namespace intentdsl::block {
struct TileExpressions {
  intentdsl::compiler::TerminalPrinter &printer;
  void operator()(llvm::StringRef operation,
                  std::function<std::string(const intentdsl::compiler::LocalOpView &)>
                      expression) const;
};
struct TileCastSyntax {
  std::string cast, uintPrefix, predicate;
  std::string (*dtype)(mlir::Type);
};
void registerTileArithmetic(TileExpressions, TileCastSyntax);
} // namespace intentdsl::block
