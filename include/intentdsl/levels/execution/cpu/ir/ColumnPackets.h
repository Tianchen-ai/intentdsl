#pragma once
#include "mlir/IR/Block.h"

namespace intentdsl {
struct CallFacts;
namespace cpu {
// Interleave disjoint columns of a nested ordered fold. The execution model
// supplies the packet width and how many independent carries it can afford.
void interleaveColumns(mlir::Block &owner, const CallFacts &facts,
                       int64_t width, int64_t packets);
} // namespace cpu
} // namespace intentdsl
