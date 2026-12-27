include "mlir/IR/OpBase.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Dialect/Arith/IR/ArithBase.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def RVVHost_Dialect : Dialect {
  let name = "rvv_host";
  let cppNamespace = "::intentdsl::rvvhost";
  let useDefaultTypePrinterParser = 0;
  let extraClassDeclaration = [{
    ::mlir::Type parseType(::mlir::DialectAsmParser &parser) const override;
    void printType(::mlir::Type type,
                   ::mlir::DialectAsmPrinter &printer) const override;
  }];
}

// ---------------- Terminal Program Containers ----------------

def MatrixProgramOp : Op<RVVHost_Dialect, "matrix_program"> {
  let arguments = (ins DenseI64ArrayAttr:$tile, DenseI64ArrayAttr:$extents,
                       FlatSymbolRefAttr:$implementation,
                       ArrayAttr:$slot_types, ArrayAttr:$slot_writes,
                       DenseI64ArrayAttr:$task_ranks,
                       DenseI64ArrayAttr:$contiguous_slots);
  let regions = (region AnyRegion:$task, AnyRegion:$host);
}

def OwnerProgramOp : Op<RVVHost_Dialect, "owner_program"> {
  let arguments = (ins I64Attr:$owners, I64Attr:$grain,
                       ArrayAttr:$shape_parameters,
                       DenseI64ArrayAttr:$contiguous_slots,
                       DenseI64ArrayAttr:$task_ranks);
  let regions = (region AnyRegion:$task, AnyRegion:$host);
}

def EndOp : Op<RVVHost_Dialect, "end", [Pure, ReturnLike, Terminator]> {}

// ---------------- Region 0 ("task.mlir") Terminal Ops ----------------

def TaskKernelOp : Op<RVVHost_Dialect, "task_kernel", [IsolatedFromAbove]> {
  let arguments = (ins FlatSymbolRefAttr:$sym,
                       I32Attr:$source_kind,
                       ArrayAttr:$view_types,
                       ArrayAttr:$arg_access,
                       DenseI64ArrayAttr:$arg_aliases,
                       ArrayAttr:$shape_symbols,
                       DenseI64ArrayAttr:$strided_slots);
  let regions = (region AnyRegion:$body);
}

def TaskConstOp : Op<RVVHost_Dialect, "task_const"> {
  let arguments = (ins AnyAttr:$value);
  let results = (outs AnyType:$res);
}

def TaskNewOp : Op<RVVHost_Dialect, "task_new"> {
  let arguments = (ins AnyType:$scalar);
  let results = (outs AnyType:$res);
}

def TaskSliceOp : Op<RVVHost_Dialect, "task_slice"> {
  let arguments = (ins Variadic<AnyType>:$operands, ArrayAttr:$selectors,
                       TypeAttr:$slice_type, BoolAttr:$admit);
  let results = (outs AnyType:$res);
}

def TaskSubviewOp : Op<RVVHost_Dialect, "task_subview"> {
  let arguments = (ins Variadic<AnyType>:$operands, I64Attr:$static_extent,
                       OptionalAttr<DenseI64ArrayAttr>:$static_extents,
                       OptionalAttr<I64Attr>:$container_extent,
                       BoolAttr:$admit);
  let results = (outs AnyType:$res);
}

def TaskReshapeOp : Op<RVVHost_Dialect, "task_reshape"> {
  let arguments = (ins AnyType:$input, DenseI64ArrayAttr:$order);
  let results = (outs AnyType:$res);
}

def TaskUnaryOp : Op<RVVHost_Dialect, "task_unary"> {
  let arguments = (ins AnyType:$input, StrAttr:$kind);
  let results = (outs AnyType:$res);
}

def TaskExpU10Op : Op<RVVHost_Dialect, "task_exp_u10",
                     [Pure, SameOperandsAndResultType]> {
  let arguments = (ins AnyType:$input, I64Attr:$lmul);
  let results = (outs AnyType:$res);
  let hasVerifier = 1;
}

def TaskBinaryOp : Op<RVVHost_Dialect, "task_binary"> {
  let arguments = (ins AnyType:$lhs, AnyType:$rhs, StrAttr:$kind,
                       OptionalAttr<Arith_FastMathAttr>:$fastmath);
  let results = (outs AnyType:$res);
}

def TaskFmaOp : Op<RVVHost_Dialect, "task_fma", [SameOperandsAndResultType]> {
  let arguments = (ins AnyType:$lhs, AnyType:$rhs, AnyType:$acc);
  let results = (outs AnyType:$res);
}

def TaskCompareOp : Op<RVVHost_Dialect, "task_compare"> {
  let arguments = (ins AnyType:$lhs, AnyType:$rhs, StrAttr:$predicate);
  let results = (outs AnyType:$res);
}

def TaskAssumeOp : Op<RVVHost_Dialect, "task_assume"> {
  let arguments = (ins AnyType:$cond);
}

def TaskSelectOp : Op<RVVHost_Dialect, "task_select"> {
  let arguments = (ins AnyType:$cond, AnyType:$true_val, AnyType:$false_val);
  let results = (outs AnyType:$res);
}

def TaskCastOp : Op<RVVHost_Dialect, "task_cast"> {
  let arguments = (ins AnyType:$input, StrAttr:$op_kind);
  let results = (outs AnyType:$res);
}

def TaskReduceOp : Op<RVVHost_Dialect, "task_reduce"> {
  let arguments = (ins AnyType:$input, StrAttr:$kind, I64Attr:$axis);
  let results = (outs AnyType:$res);
}

def TaskScanOp : Op<RVVHost_Dialect, "task_scan"> {
  let arguments = (ins AnyType:$input, I64Attr:$axis, BoolAttr:$reverse);
  let results = (outs AnyType:$res);
  let regions = (region AnyRegion:$combine);
}

def TaskScanYieldOp : Op<RVVHost_Dialect, "task_scan_yield",
                         [Pure, ReturnLike, Terminator]> {
  let arguments = (ins AnyType:$value);
}

def TaskLocalShapeOp : Op<RVVHost_Dialect, "task_local_shape"> {
  let arguments = (ins Index:$extent, I64Attr:$id);
  let results = (outs Index:$res);
}

def TaskDynamicIotaOp : Op<RVVHost_Dialect, "task_dynamic_iota"> {
  let arguments = (ins Index:$bound);
  let results = (outs AnyType:$res);
}

def TaskIotaOp : Op<RVVHost_Dialect, "task_iota"> {
  let arguments = (ins I64Attr:$start, I64Attr:$end);
  let results = (outs AnyType:$res);
}

def TaskLocalAllocOp : Op<RVVHost_Dialect, "task_local_alloc"> {
  let arguments = (ins I64Attr:$elements, I64Attr:$alignment);
  let results = (outs AnyType:$res);
}

def TaskPanelMatmulOp : Op<RVVHost_Dialect, "task_panel_matmul"> {
  let arguments = (ins Arg<AnyType, "", [MemRead]>:$lhs,
                       Arg<AnyType, "", [MemRead]>:$rhs,
                       Arg<AnyType, "", [MemRead, MemWrite]>:$dst,
                       I64Attr:$m, I64Attr:$n, I64Attr:$k,
                       I64Attr:$rows, I64Attr:$lmul, BoolAttr:$accumulate,
                       Arg<Optional<AnyType>, "", [MemRead]>:$row_scale);
  let hasVerifier = 1;
}

def TaskPtrLoadOp : Op<RVVHost_Dialect, "task_ptr_load"> {
  let arguments = (ins AnyType:$ptr, AnyType:$offset, AnyType:$mask,
                       AnyType:$other);
  let results = (outs AnyType:$res);
}

def TaskPtrStoreOp : Op<RVVHost_Dialect, "task_ptr_store"> {
  let arguments = (ins AnyType:$ptr, AnyType:$offset, AnyType:$mask,
                       AnyType:$value);
}

// Local streams operate on one logical, unit-stride row. The containing
// owner task supplies row selection, parallelism and scalar epilogues.
def TaskRowSquaredNormOp : Op<RVVHost_Dialect, "task_row_squares"> {
  let arguments = (ins Arg<AnyType, "", [MemRead]>:$source, Index:$row);
  let results = (outs F32:$sum);
  let hasVerifier = 1;
}
def TaskRowScaleOp : Op<RVVHost_Dialect, "task_row_scale"> {
  let arguments = (ins Arg<AnyType, "", [MemRead]>:$source,
                       Arg<AnyType, "", [MemWrite]>:$destination, Index:$row, F32:$scale,
                       Arg<Optional<AnyType>, "", [MemRead]>:$weight);
  let hasVerifier = 1;
}
def TaskRowExpSumOp : Op<RVVHost_Dialect, "task_row_exp_sum"> {
  let arguments = (ins Arg<AnyType, "", [MemRead]>:$source,
                       Arg<AnyType, "", [MemWrite]>:$destination,
                       Index:$row, F32:$shift, Arith_FastMathAttr:$fastmath);
  let results = (outs F32:$sum);
  let hasVerifier = 1;
}

def TaskRecordTransformOp : Op<RVVHost_Dialect, "task_record_transform"> {
  let arguments = (ins Arg<AnyType, "", [MemRead]>:$source,
                       Arg<AnyType, "", [MemWrite]>:$destination,
                       Variadic<Index>:$indices, TypeAttr:$format, BoolAttr:$prefer_negative);
  let hasVerifier = 1;
}
def TaskRecordProductOp : Op<RVVHost_Dialect, "task_record_product"> {
  let arguments = (ins Arg<AnyType, "", [MemRead]>:$weights,
                       Arg<AnyType, "", [MemRead]>:$activations,
                       Index:$row, Index:$column, Index:$group,
                       TypeAttr:$lhs_format, TypeAttr:$rhs_format);
  let results = (outs F32:$value);
  let hasVerifier = 1;
}
// A small set of weight columns consumes one activation record. The
// inter-record fold, allocation and publication remain ordinary CPU IR.
def TaskRecordTileOp : Op<RVVHost_Dialect, "task_record_tile"> {
  let arguments = (ins Arg<AnyType, "", [MemRead]>:$weights,
                       Arg<AnyType, "", [MemRead]>:$activations,
                       Index:$row, Index:$group, Variadic<Index>:$columns,
                       TypeAttr:$lhs_format, TypeAttr:$rhs_format);
  let results = (outs Variadic<F32>:$products);
  let hasVerifier = 1;
}
// A complete minor strip is shared by several signed integer row products.
// The caller owns the seed and all post-reduction arithmetic.
def TaskWideningProductsOp : Op<RVVHost_Dialect, "task_widening_products"> {
  let arguments = (ins Arg<AnyType, "", [MemRead]>:$lhs,
                       Arg<AnyType, "", [MemRead]>:$rhs, AnyType:$seed,
                       Variadic<Index>:$rows, I64Attr:$depth, I64Attr:$lmul);
  let results = (outs Variadic<AnyType>:$products);
  let hasVerifier = 1;
}
// One or two RHS panels share a column coordinate. Each result is a
// register-width FP32 packet for one (panel, row) in panel-major order.
def TaskRegisterProductsOp : Op<RVVHost_Dialect, "task_register_products",
    [AttrSizedOperandSegments]> {
  let arguments = (ins Arg<AnyType, "", [MemRead]>:$source, Index:$column,
                       Variadic<Index>:$rows,
                       Arg<Variadic<AnyType>, "", [MemRead]>:$panels,
                       I64Attr:$depth, BoolAttr:$widening_fma,
                       BoolAttr:$join_panels, BoolAttr:$reassoc_dot,
                       I64Attr:$stream_rows, I64Attr:$lmul);
  let results = (outs Variadic<AnyType>:$products);
  let hasVerifier = 1;
}
def TaskBindAtomicView : Op<RVVHost_Dialect, "task_bind_atomic_view"> {
  let arguments = (ins AnyType:$ptr, Variadic<Index>:$extentsAndStrides);
  let results = (outs AnyType:$view);
}

def TaskPtrAtomic : Op<RVVHost_Dialect, "task_ptr_atomic"> {
  let arguments = (ins AnyType:$ptr, AnyType:$offset, AnyType:$mask,
                       AnyType:$update, AnyType:$expected, StrAttr:$kind,
                       StrAttr:$ordering);
  let results = (outs AnyType:$old);
}

def TaskAtomicRmwOp : Op<RVVHost_Dialect, "task_atomic_rmw"> {
  let arguments = (ins AnyType:$value, AnyType:$slice, StrAttr:$kind,
                       StrAttr:$ordering);
  let results = (outs AnyType:$res);
}

def TaskContractOp : Op<RVVHost_Dialect, "task_contract", [Pure]> {
  let arguments = (ins Variadic<AnyType>:$inputs, StrAttr:$kind,
                       DenseI64ArrayAttr:$over, TypeAttr:$acc_type,
                       StrAttr:$engine, BoolAttr:$allow_subnormal_ftz);
  let results = (outs AnyType:$res);
}

def TaskWhileOp : Op<RVVHost_Dialect, "task_while"> {
  let arguments = (ins Variadic<AnyType>:$inits);
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region AnyRegion:$body);
}

def TaskForOp : Op<RVVHost_Dialect, "task_for"> {
  let arguments = (ins Index:$lb, Index:$ub, Index:$step,
                       Variadic<AnyType>:$inits);
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region AnyRegion:$body);
}

def TaskIfOp : Op<RVVHost_Dialect, "task_if"> {
  let arguments = (ins AnyType:$cond);
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region AnyRegion:$thenRegion, AnyRegion:$elseRegion);
}

def TaskYieldOp : Op<RVVHost_Dialect, "task_yield",
                     [Pure, ReturnLike, Terminator]> {
  let arguments = (ins Variadic<AnyType>:$values);
}

def TaskExtractOp : Op<RVVHost_Dialect, "task_extract"> {
  let arguments = (ins AnyType:$input, AnyType:$point, StrAttr:$selector,
                       OptionalAttr<UnitAttr>:$keep_columns);
  let results = (outs AnyType:$res);
}

def TaskUpdateOp : Op<RVVHost_Dialect, "task_update"> {
  let arguments = (ins AnyType:$input, AnyType:$value, Index:$point,
                       OptionalAttr<UnitAttr>:$keep_columns);
  let results = (outs AnyType:$res);
}

def TaskLookupOp : Op<RVVHost_Dialect, "task_lookup"> {
  let arguments = (ins AnyType:$table, AnyType:$indices, StrAttr:$bounds,
                       DefaultValuedAttr<BoolAttr, "false">:$use_indexed);
  let results = (outs AnyType:$res);
}

def TaskCommitOp : Op<RVVHost_Dialect, "task_commit"> {
  let arguments = (ins AnyType:$value, AnyType:$slice);
}

// ---------------- Region 1 ("host.c") Terminal Ops ----------------

def AddressOp : Op<RVVHost_Dialect, "address"> {
  let arguments = (ins Variadic<Index>:$indices, DenseI64ArrayAttr:$strides,
                       I32Attr:$index_bits);
  let results = (outs Index:$offset);
}

def HostFnOp : Op<RVVHost_Dialect, "host_fn", [IsolatedFromAbove]> {
  let arguments = (ins ArrayAttr:$arg_types, DenseI64ArrayAttr:$extents,
                       DenseI64ArrayAttr:$tile, BoolAttr:$uses_bf16_math,
                       BoolAttr:$uses_f16_math, BoolAttr:$uses_mx8_math,
                       BoolAttr:$uses_u16_pack_transpose,
                       OptionalAttr<ArrayAttr>:$quant_formats);
  let regions = (region AnyRegion:$body);
}

def HostOwnerFnOp : Op<RVVHost_Dialect, "host_owner_fn", [IsolatedFromAbove]> {
  let arguments = (ins ArrayAttr:$arg_types, I64Attr:$owners, I64Attr:$grain);
  let regions = (region AnyRegion:$body);
}


def HostOmpTidOp : Op<RVVHost_Dialect, "host_omp_tid"> {
  let results = (outs Index:$tid);
}

def HostOmpNthOp : Op<RVVHost_Dialect, "host_omp_nth"> {
  let results = (outs Index:$nth);
}

def HostStatusNonzeroOp : Op<RVVHost_Dialect, "host_status_nonzero"> {
  let results = (outs I1:$bad);
}

def HostInitPartialOp : Op<RVVHost_Dialect, "host_init_partial"> {
  let arguments = (ins AnyType:$slot_ptr, I64Attr:$elements);
  let results = (outs Index:$partial);
}

def HostAllocOp : Op<RVVHost_Dialect, "host_alloc"> {
  let arguments = (ins Index:$count, Variadic<Index>:$cleanup,
                       TypeAttr:$elem_type, I64Attr:$ws_slot,
                       StrAttr:$placement, I64Attr:$elem_bytes,
                       OptionalAttr<I64Attr>:$static_count,
                       OptionalAttr<DenseI64ArrayAttr>:$cleanup_slots);
  let results = (outs Index:$buf);
}

def HostStackBufferOp : Op<RVVHost_Dialect, "host_stack_buffer"> {
  let arguments = (ins Index:$count, TypeAttr:$elem_type, I64Attr:$alignment,
                       OptionalAttr<I64Attr>:$static_count);
  let results = (outs Index:$buf);
}

def HostWorkspaceBufferOp : Op<RVVHost_Dialect, "host_workspace_buffer"> {
  let arguments = (ins Index:$count, Variadic<Index>:$cleanup,
                       TypeAttr:$elem_type, I64Attr:$ws_slot,
                       DenseI64ArrayAttr:$cleanup_slots);
  let results = (outs Index:$buf);
}

def HostInvocationBufferOp : Op<RVVHost_Dialect, "host_invocation_buffer"> {
  let arguments = (ins Index:$count, Variadic<Index>:$cleanup,
                       TypeAttr:$elem_type);
  let results = (outs Index:$buf);
}

def HostIfOp : Op<RVVHost_Dialect, "host_if"> {
  let arguments = (ins I1:$cond);
  let regions = (region AnyRegion:$body);
}

def HostOmpParallelOp : Op<RVVHost_Dialect, "host_omp_parallel"> {
  let arguments = (ins Variadic<AnyType>:$extra_operands,
                       BoolAttr:$has_num_threads, BoolAttr:$has_if_cond);
  let regions = (region AnyRegion:$body);
}

def HostOmpForOp : Op<RVVHost_Dialect, "host_omp_for"> {
  let arguments = (ins Index:$lb, Index:$ub, Index:$step,
                       Variadic<AnyType>:$extra_operands,
                       BoolAttr:$parallel, BoolAttr:$simd,
                       StrAttr:$schedule, OptionalAttr<I64Attr>:$chunk_size,
                       BoolAttr:$has_num_threads, BoolAttr:$has_if_cond,
                       BoolAttr:$has_or_reduction,
                       OptionalAttr<BoolAttr>:$nowait,
                       OptionalAttr<DenseI64ArrayAttr>:$private_columns);
  let regions = (region AnyRegion:$body);
}

def HostForOp : Op<RVVHost_Dialect, "host_for"> {
  let arguments = (ins Index:$lb, Index:$ub, Index:$step);
  let regions = (region AnyRegion:$body);
}

def HostWhileOp : Op<RVVHost_Dialect, "host_while"> {
  let arguments = (ins Index:$var, Index:$ub);
  let regions = (region AnyRegion:$body);
}

def HostGuardReturnOp : Op<RVVHost_Dialect, "host_guard_return"> {
  let arguments = (ins I1:$cond, I32Attr:$code);
}

def HostGuardContinueOp : Op<RVVHost_Dialect, "host_guard_continue"> {
  let arguments = (ins I1:$cond);
}

def HostDefI64Op : Op<RVVHost_Dialect, "host_def_i64"> {
  let arguments = (ins Index:$input, OptionalAttr<BoolAttr>:$is_mut,
                       OptionalAttr<I64Attr>:$max_bound);
  let results = (outs Index:$val);
}

def HostAssignOp : Op<RVVHost_Dialect, "host_assign"> {
  let arguments = (ins Index:$dst, Index:$val);
}

def HostLoadScalarOp : Op<RVVHost_Dialect, "host_load_scalar"> {
  let arguments = (ins AnyType:$base, Index:$index, TypeAttr:$elem_type);
  let results = (outs AnyType:$val);
}

def HostPtrOffsetOp : Op<RVVHost_Dialect, "host_ptr_offset"> {
  let arguments = (ins AnyType:$base, Index:$offset, TypeAttr:$elem_type,
                       BoolAttr:$is_const);
  let results = (outs Index:$ptr);
}




def HostStoreElementOp : Op<RVVHost_Dialect, "host_elem_store"> {
  let arguments = (ins AnyType:$dst, AnyType:$dst_index, AnyType:$value, TypeAttr:$dst_type);
}
def HostMx8ScaleElementOp : Op<RVVHost_Dialect, "host_elem_mx8_scale"> {
  let arguments = (ins AnyType:$dst, AnyType:$dst_index, AnyType:$src, AnyType:$src_index);
}
def HostMx8MulElementOp : Op<RVVHost_Dialect, "host_elem_mx8_mul"> {
  let arguments = (ins AnyType:$dst, AnyType:$dst_index, AnyType:$src, AnyType:$src_index, AnyType:$scale);
}
def HostOrNonfiniteOp : Op<RVVHost_Dialect, "host_elem_or_nonfinite"> {
  let arguments = (ins AnyType:$flag, AnyType:$src, AnyType:$index,
                       TypeAttr:$src_type, I64Attr:$exponent_mask);
}

def HostMx8ScaleOp : Op<RVVHost_Dialect, "host_mx8_scale"> {
  let arguments = (ins AnyType:$src_ptr, Index:$index);
  let results = (outs F32:$scale);
}


def HostViewPtrOp : Op<RVVHost_Dialect, "host_view_ptr"> {
  let arguments = (ins Variadic<AnyType>:$inputs, TypeAttr:$elem_type,
                       BoolAttr:$is_const);
  let results = (outs Index:$ptr);
}

def HostCallTaskOp : Op<RVVHost_Dialect, "host_call_task"> {
  let arguments = (ins Variadic<Index>:$operands, DenseI64ArrayAttr:$strides);
}

def HostCallOwnerTaskOp : Op<RVVHost_Dialect, "host_call_owner_task"> {
  let arguments = (ins Variadic<AnyType>:$operands, FlatSymbolRefAttr:$callee,
                       I64Attr:$num_slots, BoolAttr:$empty_extent,
                       OptionalAttr<I64Attr>:$finite_slot);
}

def HostFreeOp : Op<RVVHost_Dialect, "host_free"> {
  let arguments = (ins Index:$buf, I64Attr:$ws_slot,
                       OptionalAttr<UnitAttr>:$invocation);
}
def HostCopyElementOp : Op<RVVHost_Dialect, "host_elem_assign"> {
  let arguments = (ins AnyType:$dst, Index:$dst_index, AnyType:$src, Index:$src_index, TypeAttr:$element);
}
