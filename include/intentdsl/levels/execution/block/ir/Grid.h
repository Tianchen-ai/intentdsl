#pragma once
#include "mlir/IR/Builders.h"
#include "llvm/Support/JSON.h"
#include <optional>
namespace intentdsl::block {
// A partial rectangle pads each projected axis separately. Retain the
// logical owner count and derive the same physical grid for range analysis,
// replay verification and launch. Both extents are bounded before multiplying.
inline std::optional<int64_t> projectedGrid(mlir::Operation &op) {
  auto dims = op.getAttrOfType<mlir::DenseI64ArrayAttr>("block.product_extents");
  if (!dims || dims.size() != 2)
    return {};
  auto tile = op.getAttrOfType<mlir::DenseI64ArrayAttr>("block.product_tile");
  auto count = op.getAttrOfType<mlir::IntegerAttr>("block.owners");
  auto width = op.getAttrOfType<mlir::IntegerAttr>("block.owner_tile");
  if (!tile || tile.size() != 3 || !count || !width)
    return {};
  int64_t blocks = 1;
  for (unsigned i = 0; i < 2; ++i) {
    if (dims[i] <= 0 || dims[i] > INT32_MAX ||
        tile[i] <= 0 || !llvm::isPowerOf2_64(tile[i]))
      return {};
    // A depth-one outer product can have a single masked row packet.
    // Matrix instructions still require at least one full rectangle.
    if (tile[i] > dims[i] && !(i == 0 && tile[2] == 1 && tile[i] < 16 &&
                               tile[i] == int64_t(llvm::PowerOf2Ceil(dims[i]))))
      return {};
    blocks *= llvm::divideCeil(dims[i], tile[i]);
  }
  if (dims[0] * dims[1] != count.getInt() || tile[0] * tile[1] != width.getInt())
    return {};
  return blocks;
}
inline mlir::ArrayAttr grid(mlir::Builder &b, bool columns) {
  auto rows = b.getStrArrayAttr({"ceildiv","M","rows"});
  if (!columns) return rows;
  return b.getArrayAttr({b.getStringAttr("mul"),rows,b.getStrArrayAttr({"ceildiv","N","width"})});
}
inline llvm::json::Value gridExpression(mlir::Attribute a) {
  if (auto s=mlir::dyn_cast<mlir::StringAttr>(a)) return s.str();
  llvm::json::Array expr;
  for(auto member:mlir::cast<mlir::ArrayAttr>(a)) expr.push_back(gridExpression(member));
  return expr;
}
}
