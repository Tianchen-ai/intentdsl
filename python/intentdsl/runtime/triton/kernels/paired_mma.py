"""SM90 register and shared-memory operands for independent paired products.

Adapted from the local layouts in the triton_mma runtime.
The enclosing schedule and the scalar arithmetic remain in the
emitted Triton program. Gluon is part of the installed Triton toolchain.
"""

from triton.experimental import gluon
from triton.experimental.gluon import language as tl
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared, mbarrier, tma, warpgroup_mma, warpgroup_mma_wait,
)
from triton.language import broadcast_to


@gluon.jit
def hg_lanes(n: tl.constexpr):
    mma: tl.constexpr = tl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[tl.num_warps(), 1], instr_shape=[16, n, 16])
    return tl.arange(0, n, layout=tl.SliceLayout(1, mma)).to(tl.int64)


@gluon.jit
def hg_broadcast(value, shape: tl.constexpr, axis: tl.constexpr):
    mma: tl.constexpr = tl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[tl.num_warps(), 1], instr_shape=[16, shape[-1], 16])
    if tl.constexpr(len(shape) == 1):
        return tl.full(shape, value, value.dtype, layout=tl.SliceLayout(1, mma))
    elif tl.constexpr(axis == -1):
        return tl.full(shape, value, value.dtype, layout=mma)
    else:
        layout: tl.constexpr = tl.SliceLayout(1 - axis, mma)
        vector = tl.convert_layout(value, layout)
        return broadcast_to(tl.expand_dims(vector, 1 - axis), shape)


@gluon.jit
def hg_transfer(desc, row, col, shared):
    bar = tl.allocate_shared_memory(tl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(bar, count=1)
    mbarrier.expect(bar, desc.block_type.nbytes)
    tma.async_copy_global_to_shared(desc, [row, col], bar, shared)
    return shared, bar


@gluon.jit
def hg_read(desc, row, col):
    shared = tl.allocate_shared_memory(desc.dtype, desc.block_type.shape, desc.layout)
    return hg_transfer(desc, row, col, shared)


@gluon.jit
def hg_bank(desc):
    # The second product can be in flight when the next transfer starts.
    buf = tl.allocate_shared_memory(desc.dtype, [2] + desc.block_type.shape, desc.layout)
    return desc, buf


@gluon.jit
def hg_alternate(bank, row, col):
    desc, buf = bank
    slot = (row // tl.constexpr(desc.block_type.shape[0])) % 2
    return hg_transfer(desc, row, col, buf.index(slot))


@gluon.jit
def hg_loaded(tile):
    shared, bar = tile
    mbarrier.wait(bar, phase=0, deps=(shared,))
    mbarrier.invalidate(bar)
    return shared


@gluon.jit
def hg_store(desc, row, col, value):
    shared = tl.allocate_shared_memory(desc.dtype, desc.block_type.shape, desc.layout)
    shared.store(value)
    fence_async_shared()
    tma.async_copy_shared_to_global(desc, [row, col], shared)
    tma.store_wait(pendings=0)


@gluon.jit
def hg_contract(lhs, rhs, size: tl.constexpr, asynchronous: tl.constexpr):
    mma: tl.constexpr = tl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[tl.num_warps(), 1], instr_shape=[16, size, 16])
    zero = tl.full((size, size), 0., tl.float32, layout=mma)
    return warpgroup_mma(lhs, hg_loaded(rhs).permute([1, 0]), zero,
                         use_acc=False, is_async=asynchronous)


@gluon.jit
def hg_accumulate(lhs, rhs, carry, size: tl.constexpr, asynchronous: tl.constexpr):
    mma: tl.constexpr = tl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[tl.num_warps(), 1], instr_shape=[16, size, 16])
    reg: tl.constexpr = tl.DotOperandLayout(operand_index=0, parent=mma, k_width=2)
    return warpgroup_mma(tl.convert_layout(lhs, reg), hg_loaded(rhs), carry, is_async=asynchronous)


@gluon.jit
def hg_initial(carry, storage: tl.constexpr):
    # The register LHS of the pending product must live through its wait.
    # Give the initial, already-complete carry the same dependency shape.
    mma: tl.constexpr = carry.type.layout
    reg: tl.constexpr = tl.DotOperandLayout(operand_index=0, parent=mma, k_width=2)
    return carry, tl.convert_layout(carry.to(storage), reg)


@gluon.jit
def hg_pair(a, b, c, d, carry, factor, size: tl.constexpr):
    # The old accumulator is first touched here. Each iteration can compute
    # the next row factors before waiting for the previous second product.
    previous, _, scale = warpgroup_mma_wait(0, deps=(carry[0], carry[1], factor))
    scaled = previous * scale
    first = hg_contract(a, b, size, True)
    mma: tl.constexpr = scaled.type.layout
    reg: tl.constexpr = tl.DotOperandLayout(operand_index=0, parent=mma, k_width=2)
    lhs = tl.convert_layout(c, reg)
    second = warpgroup_mma(lhs, hg_loaded(d), scaled, is_async=True)
    # Keep both panels live until the first group is complete. Only the
    # first result may be read before the next wait, including at loop exit.
    ready, pending, _, _ = warpgroup_mma_wait(1, deps=(first, second, b[0], d[0]))
    return ready, (pending, lhs)


@gluon.jit
def hg_finish(carry):
    result, _ = warpgroup_mma_wait(0, deps=(carry[0], carry[1]))
    return result
