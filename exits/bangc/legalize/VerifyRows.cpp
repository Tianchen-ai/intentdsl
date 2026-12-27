#include "Rows.h"
#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "intentdsl/levels/execution/block/decisions/Verify.h"
#include "intentdsl/levels/storage/dsa/ir/Matrix.h"
#include "intentdsl/levels/storage/dsa/ir/Supply.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include <set>

namespace intentdsl::bangc_pipeline {
using namespace mlir;
using namespace intentdsl::compiler;

void stampScfCarryId(Operation &op, int64_t id) {
  auto attr = Builder(op.getContext()).getI64IntegerAttr(id);
  op.setAttr("bangc.carry_id", attr);
  for (Region &region : op.getRegions())
    for (Block &block : region)
      block.getTerminator()->setAttr("bangc.carry_id", attr);
}

void stampScfCarryIds(ModuleOp m) {
  int64_t nextId = 0;
  m.walk([&](Operation *op) {
    if (!isa<scf::ForOp, scf::IfOp, scf::WhileOp>(op) ||
        op->getNumResults() == 0)
      return;
    stampScfCarryId(*op, nextId++);
  });
}

int64_t nextScfCarryId(Operation &op) {
  int64_t id = 0;
  op.getParentOfType<ModuleOp>().walk([&](Operation *site) {
    if (auto carry = site->getAttrOfType<IntegerAttr>("bangc.carry_id"))
      id = std::max(id, carry.getInt() + 1);
  });
  return id;
}

LogicalResult verifyScfCarryIds(ModuleOp m) {
  std::set<int64_t> seenIds;
  bool bad = m.walk([&](Operation *op) {
                if (isa<scf::ForOp, scf::IfOp, scf::WhileOp>(op)) {
                  unsigned nRes = op->getNumResults();
                  auto idAttr = op->getAttrOfType<IntegerAttr>("bangc.carry_id");
                  if (nRes == 0) {
                    if (idAttr) {
                      op->emitError("unexpected bangc.carry_id on void scf op");
                      return WalkResult::interrupt();
                    }
                    return WalkResult::advance();
                  }
                  if (!idAttr || idAttr.getInt() < 0 ||
                      !seenIds.insert(idAttr.getInt()).second) {
                    op->emitError(
                        "missing or duplicate bangc.carry_id on value-carrying "
                        "scf op");
                    return WalkResult::interrupt();
                  }
                  for (Region &reg : op->getRegions()) {
                    for (Block &blk : reg) {
                      if (blk.empty() ||
                          blk.back().getAttr("bangc.carry_id") != idAttr) {
                        op->emitError(
                            "scf region terminator disagrees with parent "
                            "bangc.carry_id");
                        return WalkResult::interrupt();
                      }
                    }
                  }
                  return WalkResult::advance();
                }
                if (isa<scf::YieldOp>(op) && op->getNumOperands() > 0) {
                  auto *parent = op->getParentOp();
                  if (!parent ||
                      op->getAttr("bangc.carry_id") !=
                          parent->getAttr("bangc.carry_id") ||
                      !op->getAttrOfType<IntegerAttr>("bangc.carry_id")) {
                    op->emitError(
                        "value-carrying scf.yield missing verified "
                        "bangc.carry_id");
                    return WalkResult::interrupt();
                  }
                }
                if (isa<scf::ConditionOp>(op) && op->getNumOperands() > 1) {
                  auto *parent = op->getParentOp();
                  if (!parent ||
                      op->getAttr("bangc.carry_id") !=
                          parent->getAttr("bangc.carry_id") ||
                      !op->getAttrOfType<IntegerAttr>("bangc.carry_id")) {
                    op->emitError(
                        "value-carrying scf.condition missing verified "
                        "bangc.carry_id");
                    return WalkResult::interrupt();
                  }
                }
                return WalkResult::advance();
              }).wasInterrupted();
  return success(!bad);
}

namespace {
// Ordered owners, matrix programs and row kernels publish the same queue
// calling convention, including signless carriers for integer payloads.
static bool matchesScalar(Type t, StringRef dtype) {
  if (t.isInteger(8))
    return dtype == "i8" || dtype == "u8";
  if (t.isInteger(32))
    return dtype == "i32" || dtype == "u32";
  if (t.isInteger(64))
    return dtype == "i64" || dtype == "u64" || dtype == "index";
  return (t.isF32() && dtype == "f32") || (t.isF16() && dtype == "f16") ||
         (t.isBF16() && dtype == "bf16");
}

LogicalResult verifyAbi(func::FuncOp fn, bool row) {
  auto spec = fn->getAttrOfType<StringAttr>("kir.abi");
  if (!spec || fn->getAttrOfType<StringAttr>("bangc.entry") != "intent_enqueue")
    return fn.emitError("missing published queue entry or buffer slots");
  auto parsed = llvm::json::parse(spec.getValue());
  if (!parsed) {
    llvm::consumeError(parsed.takeError());
    return fn.emitError("invalid argument descriptor");
  }
  auto *args = parsed->getAsArray();
  if (!args || args->size() != fn.getNumArguments())
    return fn.emitError("native arity differs from author slots");
  for (auto [value, desc] : llvm::zip(fn.getArguments(), *args)) {
    auto *slot = desc.getAsObject();
    auto view = dyn_cast<MemRefType>(value.getType());
    auto t = view ? view.getElementType() : value.getType();
    if (!slot || !slot->getArray("dims"))
      return fn.emitError("missing BANG C slot dimensions");
    auto dtype = slot->getString("dtype").value_or("");
    auto direction = slot->getString("direction").value_or("");
    auto rank = slot->getArray("dims")->size();
    if (t.isF64())
      return fn.emitError("BANG C cannot represent binary64 queue arguments");
    if (!view) {
      if (direction != "Scalar" || rank != 0 || !matchesScalar(t, dtype))
        return fn.emitError("unsupported BANG C scalar slot for ") << t;
      continue;
    }
    if (!row)
      continue;
    if (rank != unsigned(view.getRank()) || rank > 4 ||
        !((t.isF16() && dtype == "f16") || (t.isBF16() && dtype == "bf16") ||
          (t.isF32() && dtype == "f32") || (t.isInteger(32) && dtype == "i32") ||
          (t.isSignlessInteger(64) && dtype == "i64")) ||
        (direction != "In" && direction != "Out" && direction != "InOut"))
      return fn.emitError(
          "row ABI dtype, extent or direction inconsistent with function");
  }
  return success();
}
} // namespace

// The storage boundary has checked the footprint. Here check only that the
// terminal declarations implement the supplied memref types and multiplicities.
// The terminal declares concrete storage using a pointer and an element
// count. Signed and unsigned integer carriers share a physical storage type.
static LogicalResult verifyBufferBindings(func::FuncOp fn) {
  auto plan = fn->getAttrOfType<DictionaryAttr>("dsa.buffers");
  if (!plan)
    return fn.emitError("missing supplied buffer types");
  Builder b(fn.getContext());
  auto declaration = [&](int64_t count, Type element, Attribute space) {
    if (auto i = dyn_cast<IntegerType>(element))
      element = b.getIntegerType(i.getWidth());
    return MemRefType::get({count}, element, AffineMap{}, space);
  };
  DenseMap<Type, int64_t> remaining;
  for (auto entry : plan) {
    auto attr = dyn_cast<TypeAttr>(entry.getValue());
    auto type = attr ? dyn_cast<MemRefType>(attr.getValue()) : MemRefType{};
    if (!type || type.getRank() != 2 || !type.hasStaticShape())
      return fn.emitError("invalid supplied buffer type");
    auto space = dyn_cast_or_null<StringAttr>(type.getMemorySpace());
    if (!space ||
        (space != "private" && space != "weights" && space != "shared"))
      return fn.emitError("unknown supplied buffer address space");
    auto id = b.getI32IntegerAttr(space == "private"   ? 1
                                  : space == "weights" ? 3
                                                       : 4);
    remaining[declaration(type.getDimSize(1), type.getElementType(), id)] +=
        type.getDimSize(0);
  }
  auto walk = fn.walk([&](Operation *op) {
    auto name = op->getName().getStringRef();
    int id = name == "bangc_src.nram_buffer"   ? 1
             : name == "bangc_src.wram_buffer" ? 3
             : name == "bangc_src.sram_buffer" ? 4
                                               : 0;
    if (!id)
      return WalkResult::advance();
    auto ptr = dyn_cast<MemRefType>(op->getResult(0).getType());
    auto n = op->getAttrOfType<IntegerAttr>("elements");
    if (!n || !ptr || ptr.getMemorySpace() != b.getI32IntegerAttr(id) ||
        --remaining[declaration(n.getInt(), ptr.getElementType(),
                                ptr.getMemorySpace())] < 0) {
      op->emitError("no supplied allocation for this declaration");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (walk.wasInterrupted())
    return failure();
  for (auto [type, count] : remaining)
    if (count)
      return fn.emitError("missing declaration for supplied buffer ") << type;
  return success();
}

// Terminal verification checks the lowering's declarations and instructions;
// the DSA verifier owns admission to the physical storage spaces.
static LogicalResult verifyTerminalBindings(ModuleOp m, func::FuncOp fn,
                                            const TargetProfile &profile) {
  if (failed(verifyBufferBindings(fn)))
    return failure();
  intentdsl::compiler::IntegerRangeContext rangeCtx(fn.getOperation());
  std::set<std::string> declaredResources, requiredResources;
  bool walkFailed = m.walk([&](Operation *op) {
                       auto ns = op->getName().getDialectNamespace();
                       if (ns != "builtin" && ns != "func" &&
                           ns != "bangc_src" && ns != "scf" && ns != "arith" && ns != "math") {
                         op->emitError("unlowered non-terminal operation in "
                                       "bangc@callable");
                         return WalkResult::interrupt();
                       }
                       auto fullName = op->getName().getStringRef();
                       if (fullName == "bangc_src.address") {
                         auto bits = op->getAttrOfType<IntegerAttr>("index_bits");
                         if (!bits ||
                             (bits.getInt() != 64 &&
                              (bits.getInt() != 32 ||
                               !canNarrowAddress(*op, fn, &rangeCtx)))) {
                           op->emitError("address requires i64 or proven i32 "
                                         "signed bounds");
                           return WalkResult::interrupt();
                         }
                       }
                       if (fullName == "bangc_src.runtime_source") {
                         auto key =
                             op->getAttrOfType<FlatSymbolRefAttr>("implementation");
                         if (!key)
                           return WalkResult::interrupt();
                         for (StringRef dep : rowPrerequisites(key.getValue())) {
                           auto p = profile.implementations.find(dep.str());
                           if (p == profile.implementations.end() ||
                               !declaredResources.count(p->second.resource)) {
                             op->emitError("missing preceding runtime source for ") << dep;
                             return WalkResult::interrupt();
                           }
                         }
                         auto it = profile.implementations.find(
                             key.getValue().str());
                         if (it == profile.implementations.end() ||
                             it->second.source !=
                                 ImplementationSource::Runtime ||
                             !declaredResources.insert(it->second.resource)
                                  .second) {
                           op->emitError(
                               "invalid or duplicate runtime_source binding");
                           return WalkResult::interrupt();
                         }
                       }
                       if (auto impl =
                               op->getAttrOfType<StringAttr>("intent.implementation")) {
                         for (StringRef dep : rowPrerequisites(impl.getValue())) {
                           auto p = profile.implementations.find(dep.str());
                           if (p == profile.implementations.end())
                             return WalkResult::interrupt();
                           requiredResources.insert(p->second.resource);
                         }
                         auto it = profile.implementations.find(
                             impl.getValue().str());
                         if (it != profile.implementations.end() &&
                             it->second.source == ImplementationSource::Runtime)
                           requiredResources.insert(it->second.resource);
                       }
                       return WalkResult::advance();
                     }).wasInterrupted();
  if (walkFailed)
    return failure();

  if (declaredResources != requiredResources)
    return fn.emitError(
        "runtime_source declarations disagree with bound implementations");
  return success();
}
LogicalResult verifyCallableRows(ModuleOp m, const TargetProfile &profile) {
  auto funcs = m.getOps<func::FuncOp>();
  if (!llvm::hasSingleElement(funcs))
    return m.emitError("requires one tile function");
  auto fn = *funcs.begin();
  if (failed(intentdsl::verifyDomain(fn)) || failed(verifyAbi(fn, /*row=*/true)))
    return failure();
  if (auto configs = fn->getAttrOfType<ArrayAttr>("block.configs"))
    if (auto err = intentdsl::verifyRows(
            fn, configs, fn->getAttrOfType<StringAttr>("block.topology"),
            fn->getAttrOfType<DenseI64ArrayAttr>("block.guard"), profile))
      return fn.emitError() << llvm::toString(std::move(err));
  auto layout = fn->getAttrOfType<DictionaryAttr>("dsa.layout");
  if (!layout || !layout.contains("library_impl") ||
      !layout.getAs<ArrayAttr>("rows") ||
      layout.getAs<ArrayAttr>("rows").empty() ||
      fn->getAttrOfType<StringAttr>("bangc.space") !=
          "external.cnnl" ||
      fn->getAttrOfType<StringAttr>("bangc.participant") !=
          "host-queue")
    return fn.emitError("missing CNNL implementation or host queue mapping");
  if (fn.empty() || !llvm::hasSingleElement(fn.getBody()) ||
      fn.front().getOperations().size() != 2)
    return fn.emitError("expected lowered bangc_src.row_program and return");
  auto &prog = fn.front().front();
  if (prog.getName().getStringRef() != "bangc_src.row_program" ||
      fn.front().back().getName().getStringRef() != "func.return")
    return fn.emitError("expected terminal bangc_src.row_program");

  llvm::SmallVector<char> expected;
  llvm::raw_svector_ostream os(expected);
  if (auto err = describeRowArtifact(fn, os))
    return fn.emitError() << llvm::toString(std::move(err)), failure();
  auto package = m->getAttrOfType<StringAttr>("bangc_src.package");
  if (!package ||
      package.getValue() != StringRef(expected.data(), expected.size()))
    return fn.emitError(
        "BANG C package disagrees with verified ABI or specialization rows");

  if (failed(verifyTerminalBindings(m, fn, profile)))
    return failure();

  if (failed(verifyScfCarryIds(m)))
    return failure();

  return rowPrinter().verify(m, profile);
}

LogicalResult verifyCallableMatrix(ModuleOp m, const TargetProfile &profile) {
  auto funcs = m.getOps<func::FuncOp>();
  if (!llvm::hasSingleElement(funcs))
    return m.emitError("requires one matrix function");
  auto fn = *funcs.begin();
  if (failed(intentdsl::verifyDomain(fn)) ||
      failed(verifyAbi(fn, /*row=*/false)))
    return failure();
  if (fn.empty() || !llvm::hasSingleElement(fn.getBody()) ||
      fn.front().getOperations().size() != 2)
    return fn.emitError("expected lowered bangc_src.matrix_program and return");
  auto &prog = fn.front().front();
  if (prog.getName().getStringRef() != "bangc_src.matrix_program" ||
      fn.front().back().getName().getStringRef() != "func.return")
    return fn.emitError("expected terminal bangc_src.matrix_program");

  auto bm = prog.getAttrOfType<IntegerAttr>("tile_m");
  auto bn = prog.getAttrOfType<IntegerAttr>("tile_n");
  auto bk = prog.getAttrOfType<IntegerAttr>("tile_k");
  auto extents = prog.getAttrOfType<DenseI64ArrayAttr>("extents");
  auto tasks = prog.getAttrOfType<IntegerAttr>("participants");
  auto scratch = prog.getAttrOfType<IntegerAttr>("scratch_bytes");
  if (!bm || !bn || !bk || !extents || extents.size() != 4 || !tasks ||
      !scratch || bm.getInt() < 1 || bn.getInt() < 1 || bk.getInt() < 1 ||
      tasks.getInt() < 1 || scratch.getInt() < 0)
    return prog.emitError("invalid matrix tile or launch parameters");

  if (failed(verifyTerminalBindings(m, fn, profile)))
    return failure();

  auto abiJson =
      llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi").getValue());
  if (!abiJson)
    return llvm::consumeError(abiJson.takeError()),
           fn.emitError("invalid matrix ABI JSON");
  uint64_t grid =
      llvm::divideCeil(uint64_t(extents[0]), uint64_t(bm.getInt())) *
      llvm::divideCeil(uint64_t(extents[1]), uint64_t(bn.getInt())) *
      uint64_t(extents[3]);
  llvm::SmallVector<char> expected;
  llvm::raw_svector_ostream os(expected);
  llvm::json::Object matPkg{
      {"version", 2},
      {"source", ""},
      {"abi", std::move(*abiJson)},
      {"domain", intentdsl::publishDomain(fn)},
      {"grid", llvm::json::Array{int64_t(grid), 1, 1}},
      {"guard", llvm::json::Object{{"min_width", 0}, {"max_width", nullptr}}},
      {"rows",
       llvm::json::Array{llvm::json::Object{{"id", 0},
                                            {"rows", bm.getInt()},
                                            {"width", bn.getInt()},
                                            {"pitch", bk.getInt()},
                                            {"bytes", scratch.getInt()},
                                            {"tasks", tasks.getInt()}}}}};
  if (prog.hasAttr("cnnl"))
    matPkg["cnnl"] = true;
  os << llvm::json::Value(std::move(matPkg));
  auto package = m->getAttrOfType<StringAttr>("bangc_src.package");
  if (!package ||
      package.getValue() != StringRef(expected.data(), expected.size()))
    return fn.emitError(
        "BANG C matrix package disagrees with verified ABI or tile row");

  if (failed(verifyScfCarryIds(m)))
    return failure();

  return rowPrinter().verify(m, profile);
}

LogicalResult verifyCallableOrdered(ModuleOp m, const TargetProfile &profile) {
  auto funcs = m.getOps<func::FuncOp>();
  if (!llvm::hasSingleElement(funcs))
    return m.emitError("requires one ordered function");
  auto fn = *funcs.begin();
  if (failed(intentdsl::verifyDomain(fn)) ||
      failed(verifyAbi(fn, /*row=*/false)))
    return failure();
  if (fn.empty() || !llvm::hasSingleElement(fn.getBody()) ||
      fn.front().getOperations().size() != 2)
    return fn.emitError("expected lowered bangc_src.ordered_program and return");
  auto &prog = fn.front().front();
  if (prog.getName().getStringRef() != "bangc_src.ordered_program" ||
      fn.front().back().getName().getStringRef() != "func.return")
    return fn.emitError("expected terminal bangc_src.ordered_program");

  auto tile = prog.getAttrOfType<IntegerAttr>("owner_tile");
  auto owners = prog.getAttrOfType<IntegerAttr>("owners");
  auto tasks = prog.getAttrOfType<IntegerAttr>("participants");
  auto ownerBytes = prog.getAttrOfType<IntegerAttr>("owner_bytes");
  if (!tile || !owners || !tasks || !ownerBytes || tile.getInt() < 1 ||
      owners.getInt() < 0 || tasks.getInt() < 1 || ownerBytes.getInt() < 0)
    return prog.emitError("invalid ordered owner launch parameters");
  auto &deviceBody = prog.getRegion(1);
  auto &hostBody = prog.getRegion(2);
  if (!llvm::hasSingleElement(deviceBody) || deviceBody.front().empty() ||
      !llvm::hasSingleElement(hostBody) || hostBody.front().empty())
    return prog.emitError("missing ordered device or host entry");
  auto &device = deviceBody.front().front();
  auto &host = hostBody.front().front();
  auto span = host.getAttrOfType<IntegerAttr>("dispatch_span");
  if (device.getAttr("dispatch_span") != span || (span && span.getInt() < 1))
    return prog.emitError("invalid ordered dispatch span");

  if (failed(verifyTerminalBindings(m, fn, profile)))
    return failure();

  auto sumSlot = host.getAttrOfType<IntegerAttr>("participant_sum");
  unsigned publications = 0;
  bool nested = false;
  prog.walk([&](Operation *op) {
    if (op->getName().getStringRef() == "bangc_src.publish_partial") {
      ++publications;
      nested |= op->getParentOp() != &device;
    }
  });
  if (device.getAttr("participant_sum") != sumSlot || nested ||
      publications != unsigned(bool(sumSlot)))
    return prog.emitError("partial sum requires one publication per worker");
  if (sumSlot) {
    int64_t slot = sumSlot.getInt();
    if (span || host.getName().getStringRef() != "bangc_src.block_enqueue" ||
        slot < 0 || slot >= fn.getNumArguments() || slot >= host.getNumOperands() ||
        host.getOperand(slot) != fn.getArgument(slot) ||
        !getElementTypeOrSelf(host.getOperand(slot)).isF32())
      return prog.emitError("invalid partial-sum destination");
    auto dims = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.shape");
    auto signature = fn->getAttrOfType<StringAttr>("kir.abi");
    if (!signature) return prog.emitError("missing participant sum signature");
    auto abi = llvm::json::parse(signature.getValue());
    if (!abi)
      return llvm::consumeError(abi.takeError()), failure();
    auto *args = abi->getAsArray();
    auto *arg = args && uint64_t(slot) < args->size() ? (*args)[slot].getAsObject() : nullptr;
    if (!dims || dims.asArrayRef() != ArrayRef<int64_t>{1} ||
        !arg || arg->getString("direction") != "Out")
      return prog.emitError("participant sum requires one output element");
  }
  auto expected = orderedPackage(fn, owners.getInt(), tile.getInt(), tasks.getInt(),
                                 ownerBytes.getInt(), sumSlot ? sumSlot.getInt() : -1);
  auto package = m->getAttrOfType<StringAttr>("bangc_src.package");
  if (failed(expected) || package != *expected)
    return fn.emitError(
        "BANG C ordered package disagrees with verified ABI or launch row");

  if (failed(verifyScfCarryIds(m)))
    return failure();

  return rowPrinter().verify(m, profile);
}
} // namespace intentdsl::bangc_pipeline
