#ifndef INTENTDSL_OWNER_INTERFACES
#define INTENTDSL_OWNER_INTERFACES
include "mlir/IR/OpBase.td"

def OwnerRegion : OpInterface<"OwnerRegion"> {
  let cppNamespace = "::intentdsl::kir";
  let methods = [
    InterfaceMethod<"Supports owner-private allocations", "bool",
                    "supportsPrivateStorage">
  ];
}

// Private storage remains addressable as an owner moves from the shared
// representation into a target dialect. Multi-index accesses have no
// flat coordinate until their layout has been proved and linearized.
def OwnerPrivateAccess : OpInterface<"OwnerPrivateAccess"> {
  let cppNamespace = "::intentdsl::kir";
  let methods = [
    InterfaceMethod<"Owner-local storage", "::mlir::Value", "getPrivateBuffer", (ins),
                    [{}], [{ return $_op.getBuffer(); }]>,
    InterfaceMethod<"Read result or stored scalar", "::mlir::Value", "getPrivateValue", (ins),
                    [{}], [{ return $_op.getValue(); }]>,
    InterfaceMethod<"True for a publication", "bool", "isPrivateWrite", (ins),
                    [{}], [{ return $_op->getNumResults() == 0; }]>,
    InterfaceMethod<"Linear cell index when available", "::mlir::Value", "getPrivateOffset">
  ];
}

def OwnerSlice : OpInterface<"OwnerSlice"> {
  let cppNamespace = "::intentdsl::kir";
  let methods = [
    InterfaceMethod<"Backing view", "::mlir::Value", "getOwnerView", (ins),
                    [{}], [{ return $_op.getView(); }]>,
    InterfaceMethod<"Unprojected coordinates", "::mlir::ValueRange", "getOwnerIndices", (ins),
                    [{}], [{ return $_op.getIndices(); }]>,
    InterfaceMethod<"Member axis", "int64_t", "getMemberAxis", (ins),
                    [{}], [{ return $_op.getAxis(); }]>,
    InterfaceMethod<"Published value, empty for a read", "::mlir::Value", "getStoredMember">
  ];
}
def OwnerLaneSum : OpInterface<"OwnerLaneSum"> {
  let cppNamespace = "::intentdsl::kir";
  let methods = [InterfaceMethod<"Member values", "::mlir::Value", "getMembers", (ins),
                                  [{}], [{ return $_op.getValues(); }]>];
}
def OwnerLaneSplat : OpInterface<"OwnerLaneSplat"> {
  let cppNamespace = "::intentdsl::kir";
  let methods = [
    InterfaceMethod<"Splat source", "::mlir::Value", "getSplatValue", (ins),
                    [{}], [{ return $_op.getScalar(); }]>,
    InterfaceMethod<"Shape view", "::mlir::Value", "getSplatView", (ins),
                    [{}], [{ return $_op.getShapeView(); }]>,
    InterfaceMethod<"Member axis", "int64_t", "getSplatAxis", (ins),
                    [{}], [{ return $_op.getAxis(); }]>
  ];
}
def OwnerAtomicAccess : OpInterface<"OwnerAtomicAccess"> {
  let cppNamespace = "::intentdsl::kir";
  let methods = [InterfaceMethod<"Backing view", "::mlir::Value", "getAtomicView", (ins),
                                  [{}], [{ return $_op.getBase(); }]>];
}
def OwnerRecordPublication : OpInterface<"OwnerRecordPublication"> {
  let cppNamespace = "::intentdsl::kir";
  let methods = [
    InterfaceMethod<"Backing input", "::mlir::Value", "getReadView", (ins),
                    [{}], [{ return $_op.getSource(); }]>,
    InterfaceMethod<"Backing output", "::mlir::Value", "getWriteView", (ins),
                    [{}], [{ return $_op.getDestination(); }]>,
    InterfaceMethod<"Independent outer coordinates", "::mlir::OperandRange", "getPrefix", (ins),
                    [{}], [{ return $_op.getIndices(); }]>
  ];
}
def OwnerSummaryMerge : OpInterface<"OwnerSummaryMerge"> {
  let cppNamespace = "::intentdsl::kir";
  let methods = [InterfaceMethod<"Binary scalar summary combiner", "::mlir::Region &",
                                "getCombineRegion", (ins), [{}], [{ return $_op.getBody(); }]>];
}
def OwnerRecordProduct : OpInterface<"OwnerRecordProduct"> {
  let cppNamespace = "::intentdsl::kir";
  let methods = [
    InterfaceMethod<"Weights", "::mlir::Value", "getWeightView", (ins),
                    [{}], [{ return $_op.getWeights(); }]>,
    InterfaceMethod<"Activations", "::mlir::Value", "getActivationView", (ins),
                    [{}], [{ return $_op.getActivations(); }]>
  ];
}
def OwnerRowPublication : OpInterface<"OwnerRowPublication"> {
  let cppNamespace = "::intentdsl::kir";
  let methods = [
    InterfaceMethod<"Read-only source view", "::mlir::Value", "getReadView",
                    (ins), [{}], [{ return $_op.getSource(); }]>,
    InterfaceMethod<"Destination view", "::mlir::Value", "getWriteView",
                    (ins), [{}], [{ return $_op.getDestination(); }]>,
    InterfaceMethod<"Destination row coordinate", "::mlir::Value", "getRowIndex",
                    (ins), [{}], [{ return $_op.getRow(); }]>
  ];
}
#endif
