#include "intentdsl/Compiler/Pipeline.h"
#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "intentdsl/levels/algorithm/kir/ir/Literal.h"
#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "intentdsl/levels/execution/block/ir/Grid.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/StringExtras.h"
namespace intentdsl::cutile_pipeline {
using namespace mlir;
namespace {
// On SM90, TileIR 1.6 can fail to complete an eight-warp launch with
// occupancy 2 when the checked matrix loops issue TMA before dispatch.
// Both masked and split loops exhibit the stall. Inspect the legalized
// transfer rather than an option or a workload name.
bool checkedLoopTransfers(Operation &entry) {
  if (!entry.hasAttr("block.value_bounds") || !entry.hasAttr("block.pair_axis"))
    return false;
  return entry.walk([&](Operation *op) {
    if (op->getName().getStringRef() == "ct_src.rect_read") {
      auto tma = op->getAttrOfType<BoolAttr>("allow_tma");
      auto loop = op->getParentOfType<scf::ForOp>();
      if (tma && tma.getValue() && loop && loop->getParentOp() == &entry)
        return WalkResult::interrupt();
    }
    return WalkResult::advance();
  }).wasInterrupted();
}
} // namespace

llvm::Error describeArtifact(ModuleOp m, llvm::raw_pwrite_stream &out) {
  SmallVector<func::FuncOp, 2> fns(m.getOps<func::FuncOp>());
  auto fn = fns.back();
  if (fn.front().front().getName().getStringRef() == "ct_src.tile_program" ||
      intentdsl::kir::orderedOwners(fn)) {
    if (auto conv =
            fn.front().front().getAttrOfType<StringAttr>("calling_convention");
        conv && conv.getValue() == "matrix") {
      llvm::json::Object views;
      if (auto attr = fn->getAttrOfType<StringAttr>("ct_src.native_views")) {
        auto value = llvm::json::parse(attr.getValue());
        if (!value)
          return value.takeError();
        if (!value->getAsObject())
          return llvm::createStringError("invalid native array views");
        views = std::move(*value->getAsObject());
      }
      return intentdsl::block::emitMatrixPackage(fn, "", out, 3,
                                                 std::move(views));
    }
    bool coupled = false;
    fn.walk([&](Operation *op) {
      auto name = op->getName().stripDialect();
      coupled |= name == "summary_reduce" || name == "summary_collect";
    });
    if (coupled || fn.front().front().hasAttr("block.pair_axis") ||
        fn.front().front().hasAttr("block.panel_solve") ||
        fn.front().front().hasAttr("block.panel_carry")) {
      SmallVector<llvm::json::Object, 3> launches;
      auto &entry = fn.front().front();
      bool checkedTma = checkedLoopTransfers(entry);
      for (int occupancy : {1, 2, 4}) {
        // The guarded paths share a register budget. With eight worker
        // warps, the four-block target fails to compile in tileiras 1.6.
        if (entry.hasAttr("ct_src.wide_workers") && entry.hasAttr("block.value_bounds") &&
            occupancy > (checkedTma ? 1 : 2))
          continue;
        llvm::json::Object hints{{"num_ctas", 1}, {"occupancy", occupancy}, {"opt_level", 3}};
        if (fn.front().front().hasAttr("ct_src.wide_workers"))
          hints["num_worker_warps"] = 8;
        else if (coupled)
          // Keep the base collective launch reproducible when the target
          // also offers a wider issue group for a resident summary.
          hints["num_worker_warps"] = 4;
        launches.push_back(std::move(hints));
      }
      // Retain smaller groups for panels limited by memory traffic.
      if (entry.hasAttr("ct_src.single_group_candidate") && entry.hasAttr("ct_src.wide_workers")) {
        // Compare worker geometry before asking for higher residency.
        launches.insert(launches.begin() + 1, llvm::json::Object{
            {"num_ctas", 1}, {"occupancy", 1}, {"opt_level", 3}, {"num_worker_warps", 4}});
      } else if (entry.hasAttr("ct_src.shared_product_layout")) {
        // The panel, its transposed view and the running state must be
        // local to one CTA. A native multi-CTA launch has no such proof.
        if (!entry.hasAttr("ct_src.wide_workers"))
          for (int occupancy : {1, 2})
            if (!checkedTma || occupancy == 1)
              launches.push_back(llvm::json::Object{{"num_ctas", 1}, {"occupancy", occupancy},
                                                  {"opt_level", 3}, {"num_worker_warps", 8}});
      } else if (entry.hasAttr("block.value_bounds") && entry.hasAttr("ct_src.wide_workers") &&
                 entry.hasAttr("ct_src.offer_wide_panel")) {
        // The checked arm can reuse its normalized accumulator in place.
        // Compare a single four-warp group with the conservative capacity
        // estimate that also covers the literal arm.
        launches.push_back(llvm::json::Object{{"num_ctas", 1}, {"occupancy", 1},
                                              {"opt_level", 3}, {"num_worker_warps", 4}});
      } else if (!entry.hasAttr("ct_src.wide_workers") && entry.hasAttr("ct_src.offer_wide_panel"))
        launches.push_back(llvm::json::Object{{"num_ctas", 1}, {"occupancy", 1},
                                              {"opt_level", 3}, {"num_worker_warps", 8}});
      return intentdsl::block::emitOwnerArtifact(fn, "", launches, 3, out);
    }
    bool hasFetchAdd = false, hasAtomicAdd = false, hasPanelExtract = false;
    bool radixCounts = false;
    fn.walk([&](Operation *op) {
      auto name = op->getName().getStringRef();
      if (name == "ct_src.tile_atomic_fetch_add")
        hasFetchAdd = true;
      else if (name == "ct_src.tile_atomic_add")
        hasAtomicAdd = true;
      else if (name == "ct_src.panel_extract")
        hasPanelExtract = true;
      else if (name == "ct_src.tile_histogram" || name == "ct_src.radix_groups")
        radixCounts = true;
    });
    if (radixCounts)
      return intentdsl::block::emitOwnerArtifact(
          fn, "", llvm::json::Object{{"num_ctas", 1}, {"num_worker_warps", 4},
                                     {"occupancy", 8}, {"opt_level", 3}}, 3, out);
    if (hasFetchAdd)
      return intentdsl::block::emitOwnerArtifact(
          fn, "",
          llvm::json::Object{
              {"num_ctas", 1}, {"occupancy", 4}, {"opt_level", 3}},
          3, out);
    if (hasAtomicAdd)
      return intentdsl::block::emitOwnerArtifact(
          fn, "",
          ArrayRef<llvm::json::Object>{
              llvm::json::Object{{"num_ctas", 1}, {"occupancy", 2}, {"opt_level", 3}},
              llvm::json::Object{{"num_ctas", 1}, {"occupancy", 4}, {"opt_level", 3}}},
          3, out);
    auto &entry = fn.front().front();
    if (auto tile = entry.getAttrOfType<DenseI64ArrayAttr>("block.product_tile");
        tile && tile.size() == 3 && tile[2] == 64 && tile[0] * tile[1] >= 4096) {
      // A deeper operand pair increases both live words and pipeline
      // depth. Offer a wide team at one resident CTA and a compact team
      // with extra occupancy, using the same two-dimensional schedule.
      return intentdsl::block::emitOwnerArtifact(
          fn, "", ArrayRef<llvm::json::Object>{
              llvm::json::Object{{"num_ctas", 1}, {"occupancy", 1},
                                 {"num_worker_warps", 8}, {"opt_level", 3}},
              llvm::json::Object{{"num_ctas", 1}, {"occupancy", 2},
                                 {"num_worker_warps", 4}, {"opt_level", 3}}},
          3, out);
    }
    if (auto tile = entry.getAttrOfType<DenseI64ArrayAttr>("block.product_tile");
        tile && tile.size() == 3 && tile[2] == 8 && tile[0] * tile[1] >= 4096) {
      // A shallow SIMT step can reuse the same small input fragments
      // over a full register panel with one four-warp worker group.
      SmallVector<llvm::json::Object, 2> launches;
      for (int occupancy : {1, 2})
        launches.push_back(llvm::json::Object{{"num_ctas", 1}, {"occupancy", occupancy},
                                              {"opt_level", 3}, {"num_worker_warps", 4}});
      return intentdsl::block::emitOwnerArtifact(fn, "", launches, 3, out);
    }
    if (auto shape = entry.getAttrOfType<DenseI64ArrayAttr>("block.atomic_panels")) {
      if (shape.size() != 5)
        return llvm::createStringError("rectangular reduction requires an atomic issue");
      return intentdsl::block::emitOwnerArtifact(
          fn, "", llvm::json::Object{{"num_ctas", 1}, {"occupancy", shape[4]},
                                    {"num_worker_warps", shape[3]}, {"opt_level", 3}},
          3, out);
    }
    if (fn->hasAttr("block.stream_live_words"))
      return intentdsl::block::emitOwnerArtifact(
          fn, "",
          ArrayRef<llvm::json::Object>{
              llvm::json::Object{{"num_ctas", 1}, {"occupancy", 2}, {"opt_level", 3}},
              llvm::json::Object{{"num_ctas", 1}, {"occupancy", 1}, {"opt_level", 3},
                                 {"num_worker_warps", 4}},
              llvm::json::Object{{"num_ctas", 1}, {"occupancy", 4}, {"opt_level", 3}}},
          3, out);
    if (intentdsl::block::needsWideOwnerTeam(entry)) {
      SmallVector<llvm::json::Object, 2> launches;
      for (int workers : {8, 4})
        launches.push_back(llvm::json::Object{{"num_ctas", 1}, {"occupancy", 1},
                                              {"opt_level", 3}, {"num_worker_warps", workers}});
      return intentdsl::block::emitOwnerArtifact(fn, "", launches, 3, out);
    }
    if (entry.hasAttr("block.ordered_map")) {
      SmallVector<llvm::json::Object, 4> launches;
      launches.push_back(llvm::json::Object{});
      for (int occupancy : {1, 2, 4})
        launches.push_back(llvm::json::Object{{"num_ctas", 1}, {"occupancy", occupancy},
                                              {"opt_level", 3}, {"num_worker_warps", 4}});
      return intentdsl::block::emitOwnerArtifact(fn, "", launches, 3, out);
    }
    if (entry.hasAttr("block.window_group") || entry.hasAttr("block.window_panel")) {
      SmallVector<llvm::json::Object, 4> launches;
      bool panel = entry.hasAttr("block.window_panel");
      for (int occupancy : {panel ? 4 : 2, panel ? 2 : 4})
        launches.push_back(llvm::json::Object{{"num_ctas", 1}, {"occupancy", occupancy},
                                              {"opt_level", 3}, {"num_worker_warps", 4}});
      return intentdsl::block::emitOwnerArtifact(fn, "", launches, 3, out);
    }
    if (entry.hasAttr("block.reduction_panel") || entry.hasAttr("block.panel_chain")) {
      SmallVector<llvm::json::Object, 3> choices;
      for (int workers : {4, 8})
        for (int occupancy : {1, 2})
          if (occupancy * workers <= 8)
            choices.push_back(llvm::json::Object{{"num_ctas", 1}, {"num_worker_warps", workers},
                                                 {"occupancy", occupancy}, {"opt_level", 3}});
      return intentdsl::block::emitOwnerArtifact(fn, "", choices, 3, out);
    }
    if (entry.hasAttr("block.resident_row") &&
        (entry.hasAttr("ct_src.contiguous_rows") || entry.hasAttr("block.token_span"))) {
      SmallVector<llvm::json::Object, 2> launches;
      if (auto hint = entry.getAttrOfType<IntegerAttr>("ct_src.row_residency")) {
        int64_t ctas = hint.getInt();
        if (ctas != 2 && ctas != 4)
          return llvm::createStringError("invalid resident row occupancy");
        launches.push_back(llvm::json::Object{{"num_ctas", 1}, {"occupancy", ctas},
                                              {"num_worker_warps", 16 / ctas}, {"opt_level", 3}});
      }
      launches.push_back(llvm::json::Object{{"num_ctas", 1}, {"occupancy", 1},
                                            {"num_worker_warps", 8}, {"opt_level", 3}});
      return intentdsl::block::emitOwnerArtifact(fn, "", launches, 3, out);
    }
    if ((entry.hasAttr("block.complete_strip") || entry.hasAttr("ct_src.contiguous_rows")) &&
        entry.hasAttr("ct_src.wide_workers")) {
      // The wider configuration permits a 128-bit input per thread on
      // a 2048-element half strip. Keep the original occupancy choices.
      SmallVector<llvm::json::Object, 4> launches;
      for (bool wide : {false, true})
        for (int occupancy : {2, 4}) {
          llvm::json::Object hints{{"num_ctas", 1}, {"occupancy", occupancy}, {"opt_level", 3}};
          if (wide)
            hints["num_worker_warps"] = 8;
          launches.push_back(std::move(hints));
        }
      return intentdsl::block::emitOwnerArtifact(fn, "", launches, 3, out);
    }
    if (auto workers = entry.getAttrOfType<IntegerAttr>("ct_src.carry_workers"))
      return intentdsl::block::emitOwnerArtifact(
          fn, "", llvm::json::Object{{"num_ctas", 1}, {"occupancy", 1}, {"opt_level", 3},
                                    {"num_worker_warps", workers.getInt()}}, 3, out);
    if (entry.hasAttr("ct_src.live_update") && entry.hasAttr("ct_src.offer_carry_workers"))
      return intentdsl::block::emitOwnerArtifact(
          fn, "",
          ArrayRef<llvm::json::Object>{
              llvm::json::Object{{"num_ctas", 1}, {"occupancy", 2}, {"opt_level", 3}},
              llvm::json::Object{{"num_ctas", 1}, {"occupancy", 1}, {"opt_level", 3},
                                 {"num_worker_warps", 8}},
              llvm::json::Object{{"num_ctas", 1}, {"occupancy", 2}, {"opt_level", 3},
                                 {"num_worker_warps", 8}}},
          3, out);
    if (entry.hasAttr("ct_src.live_update"))
      return intentdsl::block::emitOwnerArtifact(
          fn, "",
          ArrayRef<llvm::json::Object>{
              llvm::json::Object{{"num_ctas", 1}, {"occupancy", 2}, {"opt_level", 3}},
              llvm::json::Object{{"num_ctas", 1}, {"occupancy", 1}, {"opt_level", 3}}},
          3, out);
    if (entry.hasAttr("block.token_span") || hasPanelExtract) {
      auto ts =
          fn.front().front().getAttrOfType<IntegerAttr>("block.token_span");
      if (ts && ts.getInt() <= 64 && !hasPanelExtract &&
          !fn.front().front().hasAttr("block.pair_axis"))
        return intentdsl::block::emitOwnerArtifact(
            fn, "",
            ArrayRef<llvm::json::Object>{
                llvm::json::Object{
                    {"num_ctas", 1}, {"occupancy", 8}, {"opt_level", 3}},
                llvm::json::Object{
                    {"num_ctas", 1}, {"occupancy", 4}, {"opt_level", 3}},
                llvm::json::Object{
                    {"num_ctas", 1}, {"occupancy", 2}, {"opt_level", 3}}},
            3, out);
      return intentdsl::block::emitOwnerArtifact(
          fn, "",
          ArrayRef<llvm::json::Object>{
              llvm::json::Object{{"num_ctas", 1}, {"occupancy", 2}, {"opt_level", 3}},
              llvm::json::Object{{"num_ctas", 1}, {"occupancy", 4}, {"opt_level", 3}}},
          3, out);
    }
    return intentdsl::block::emitOwnerArtifact(fn, "", llvm::json::Object{}, 3, out);
  }

  auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
  if (!abi)
    return abi.takeError();
  llvm::json::Array rows;
  for (auto a : fn->getAttrOfType<ArrayAttr>("block.configs")) {
    auto d = cast<DictionaryAttr>(a);
    auto hints = llvm::json::parse(d.getAs<StringAttr>("payload").getValue());
    if (!hints)
      return hints.takeError();
    rows.push_back(
        llvm::json::Object{{"id", d.getAs<IntegerAttr>("id").getInt()},
                           {"rows", d.getAs<IntegerAttr>("rows").getInt()},
                           {"width", d.getAs<IntegerAttr>("width").getInt()},
                           {"native", std::move(*hints)}});
  }
  Builder b(fn.getContext());
  auto formula = intentdsl::block::gridExpression(fn->getAttr("block.grid"));
  auto guard = fn->getAttrOfType<DenseI64ArrayAttr>("block.guard");
  llvm::json::Object summary;
  if (auto key = fn->getAttrOfType<DictionaryAttr>("block.key_summary")) {
    auto kind = key.getAs<StringAttr>("operation");
    if (!kind || (kind != "count_keys" && kind != "column_sum"))
      return llvm::createStringError("invalid composed key reduction");
    summary["operation"] = kind.str();
    for (auto name : {"input", "output", "span"}) {
      auto value = key.getAs<IntegerAttr>(name);
      if (!value || value.getInt() < 0 ||
          (StringRef(name) != "span" && value.getInt() >= fn.getNumArguments()))
        return llvm::createStringError("invalid composed key reduction member");
      summary[name] = value.getInt();
    }
  }
  out << llvm::json::Value(llvm::json::Object{
      {"key_summary", std::move(summary)},
      {"domain", intentdsl::publishDomain(fn)},
      {"abi", std::move(*abi)},
      {"version", 3},
      {"column_tiles_parameter",
       fn->getAttr("block.grid") == intentdsl::block::grid(b, true)},
      {"outer_shape_slot",
       cast<MemRefType>(fn.getArgument(intentdsl::domainSlot(fn)).getType())
                   .getRank() > 2
           ? intentdsl::domainSlot(fn)
           : -1},
      {"source", ""},
      {"entry", fn->getAttrOfType<StringAttr>("ct_src.entry").str()},
      {"grid",
       llvm::json::Array{
           std::move(formula),
           std::max<int64_t>(
               1, llvm::count_if(fn.front(),
                                 [](Operation &op) {
                                   return op.getName().getStringRef() ==
                                          "ct_src.output_partition";
                                 })),
           1}},
      {"rows", std::move(rows)},
      {"guard",
       llvm::json::Object{{"min_width", guard[0]},
                          {"max_width", guard[1] < 0
                                            ? llvm::json::Value(nullptr)
                                            : llvm::json::Value(guard[1])}}}});
  return llvm::Error::success();
}
} // namespace intentdsl::cutile_pipeline
