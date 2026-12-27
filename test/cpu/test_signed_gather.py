"""Signed narrow offsets have a native gather without narrowing the pointer."""

import json
import os
import shutil
import subprocess

import numpy as np
import pytest

import intentdsl as I
from compiler_profiles import specialize
from examples.indexing.ops import _csr_spmv


@I.kernel
def row_mass(cuts: I.In[I.i32, ("P",)], ids: I.In[I.i32, ("N",)],
             bank: I.In[I.f32, ("C",)], output: I.Out[I.f32, ("M",)]):
    for r in I.parallel(output.dim(0)):
        members = I.indices(I.domain(I.cast(cuts[r], I.index), I.cast(cuts[r + 1], I.index)))
        slots = I.gather(ids, members, True, I.i32(0))
        output[r] = I.sum(I.gather(bank, slots, True, I.f32(0)), axis=0)


@I.kernel
def wide_mass(cuts: I.In[I.i32, ("P",)], ids: I.In[I.i64, ("N",)],
              bank: I.In[I.f32, ("C",)], output: I.Out[I.f32, ("M",)]):
    for r in I.parallel(output.dim(0)):
        members = I.indices(I.domain(I.cast(cuts[r], I.index), I.cast(cuts[r + 1], I.index)))
        slots = I.gather(ids, members, True, I.i64(0))
        output[r] = I.sum(I.gather(bank, slots, True, I.f32(0)), axis=0)


def plan(cc, **options):
    profile = {"vector_bits": 512, "vector_registers": 32, "workers": 8, "calibration": "x86"}
    return cc.derive({"exits": {"mojo": {"options": {**profile, **options}}}})


@pytest.mark.parametrize("program", [_csr_spmv, row_mass, wide_mass])
@pytest.mark.parametrize("peel", [False, True])
def test_gather_selection_requires_signed_word_offsets_and_a_matching_exit(program, peel):
    shapes = [(1025,), (32768,)] + ([(32768,)] if program is _csr_spmv else []) + [(513,), (1024,)]
    cc, src = specialize("mojo", program, shapes)
    with plan(cc, peel_indexed_tails=peel) as native, plan(
            cc, dword_gather=False, peel_indexed_tails=peel) as portable:
        mid = native.compile(src, exit="mojo", through="cpu@vectorized", text=True)
        assert mid == portable.compile(src, exit="mojo", through="cpu@vectorized", text=True)
        assert b"vector.gather" in mid
        assert (b"cpu.scalar_tail" in mid) == peel
        assert (b"vector.create_mask" in mid) != peel
        assert "unsafe_gather" in json.loads(portable.compile(src, exit="mojo"))["source"]
        data = json.loads(native.compile(src, exit="mojo"))
        if program is wide_mass:
            assert "unsafe_gather" in data["source"]
            assert "gather.dps" not in data["source"]
            return
        assert 'llvm.x86.avx512.mask.gather.dps.512' in data["source"]
        ir = native.compile(mid, exit="mojo", after="cpu@vectorized", through="mojo@realized", text=True)
        assert b'mojo_row.masked_gather_dword' in ir
        assert native.compile(ir, exit="mojo", after="mojo@realized")
        with pytest.raises(I.CompilationError, match="dword gather"):
            portable.compile(ir, exit="mojo", after="mojo@realized")
        with plan(cc, vector_bits=256, vector_registers=16) as narrow:
            assert "gather.dps" not in json.loads(narrow.compile(src, exit="mojo"))["source"]
            with pytest.raises(I.CompilationError):
                narrow.compile(ir, exit="mojo", after="mojo@realized")
        damaged = ir.replace(b' {intent.implementation = "exits/mojo::gather-f32-i32"}', b'')
        assert damaged != ir
        with pytest.raises(I.CompilationError, match="bound implementation"):
            native.compile(damaged, exit="mojo", after="mojo@realized")


@pytest.mark.parametrize("program", [row_mass, _csr_spmv, wide_mass])
def test_local_queues_preserve_owner_and_gather_arithmetic(program):
    shapes = [(32772,), (100000,)] + ([(100000,)] if program is _csr_spmv else []) + [
        (513,), (32771,)]
    cc, src = specialize("mojo", program, shapes)
    with plan(cc, l1_cache_bytes=49152) as native, plan(cc, l1_cache_bytes=256) as small:
        ir = native.compile(src, exit="mojo", through="mojo@realized", text=True)
        assert b"local_queues = 8 " in ir
        pkg = json.loads(native.compile(ir, exit="mojo", after="mojo@realized"))
        fallback = json.loads(small.compile(src, exit="mojo"))
        assert pkg["source"] == fallback["source"]
        assert "omp_get_num_threads()" in pkg["host"]
        assert "schedule(dynamic, 1)" in fallback["host"]
        for count in (0, 64, 65):
            with pytest.raises(I.CompilationError, match="local queue"):
                native.compile(ir.replace(b"local_queues = 8 ", f"local_queues = {count} ".encode()),
                               after="mojo@realized", exit="mojo")


@pytest.mark.skipif(not shutil.which("gcc"), reason="requires a host OpenMP compiler")
def test_reduced_openmp_team_visits_each_owner_exactly_once(tmp_path):
    # An ordinary store cannot reveal duplicate owners. Count the actual calls
    # at the task ABI, including the residual partial chunk.
    cc, src = specialize("mojo", row_mass, [(32772,), (100000,), (513,), (32771,)])
    with plan(cc, l1_cache_bytes=49152) as native:
        host = json.loads(native.compile(src, exit="mojo"))["host"]
    assert "omp_get_num_threads()" in host
    stub = """
    static int hits[32771];
    void owner_task(void *a, void *b, void *c, void *d, int64_t lo, int64_t hi) {
        if (lo < 0 || hi > 32771 || hi <= lo) __builtin_abort();
        for (int64_t i = lo; i < hi; ++i)
            __atomic_fetch_add(&hits[i], 1, __ATOMIC_RELAXED);
    }
    int main(void) {
        for (int rep = 0; rep < 10; ++rep) {
            if (intent_entry(0,1,0,1,0,1,0,1,32771,1,256,1,8)) return 1;
            for (int i = 0; i < 32771; ++i)
                if (hits[i] != rep + 1) return 2;
        }
        return 0;
    }
    """
    exe = tmp_path / "visit"
    subprocess.run(["gcc", "-O2", "-std=c11", "-fopenmp", "-x", "c", "-", "-o", exe],
                   input=host + stub, text=True, check=True)
    for limit in ("1", "3", "8"):
        subprocess.run([exe], check=True, env={**os.environ, "OMP_THREAD_LIMIT": limit})


def test_partial_member_groups_cannot_be_peeled_with_only_reassociation():
    shapes = [(1025,), (32768,), (32768,), (513,), (1024,)]
    cc, src = specialize("mojo", _csr_spmv, shapes)
    with plan(cc, peel_indexed_tails=True) as kernel:
        buf = kernel.compile(src, exit="mojo", through="cpu@buffers", text=True)
        restricted = buf.replace(b"kir.permutable_reduction, ", b"")
        assert restricted != buf and b"kir.reassociate" in restricted
        ir = kernel.compile(restricted, exit="mojo", after="cpu@buffers",
                            through="cpu@vectorized", text=True)
        assert b"cpu.scalar_tail" not in ir and b"vector.gather" not in ir
        assert b"cpu.full_packets" not in ir


@pytest.mark.parametrize("program", [row_mass, _csr_spmv])
@pytest.mark.parametrize("items,packets", [(16, 1), (39, 2), (48, 3), (80, 0)])
def test_short_gather_version_uses_only_checked_complete_packets(program, items, packets):
    extent = items * 1024
    shapes = [(1025,), (extent,)] + ([(extent,)] if program is _csr_spmv else []) + [
        (513,), (1024,)]
    cc, src = specialize("mojo", program, shapes)
    with plan(cc) as kernel:
        ir = kernel.compile(src, exit="mojo", through="cpu@vectorized", text=True)
        assert ir.count(b"vector.gather") == packets + 1
        assert ir.count(b"cpu.scalar_tail") == 1
        assert ir.count(b"vector.reduction") == 1
        if packets:
            assert f"cpu.full_packets = {packets} ".encode() in ir
        else:
            assert b"cpu.full_packets" not in ir
        assert kernel.compile(ir, exit="mojo", after="cpu@vectorized")


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("program", [row_mass, _csr_spmv])
def test_packet_version_and_general_loop_share_residual_and_empty_rows(program):
    # Average exactly two 16-lane packets. The input visits both arms with
    # zero, partial and full tails, and no extra storage after the final row.
    lengths = np.tile([0, 15, 16, 31, 32, 33, 47, 82], 65)
    assert lengths.mean() == 32
    cuts = np.cumsum(np.r_[0, lengths], dtype=np.int32)
    rng = np.random.default_rng(152)
    ids = rng.integers(1, 251, size=cuts[-1], dtype=np.int32)
    table = rng.integers(-32, 33, size=251).astype("f")
    table[0] = np.nan
    values = rng.integers(-8, 9, size=cuts[-1]).astype("f")
    weighted = program is _csr_spmv
    elements = table[ids] * (values if weighted else 1)
    ref = np.array([elements[a:b].sum() for a, b in zip(cuts[:-1], cuts[1:], strict=True)], "f")
    args = (cuts, ids, values, table) if weighted else (cuts, ids, table)
    result = np.full(len(lengths), np.nan, dtype="f")
    I.jit(program, backend="mojo")(*args, outputs=(result,))
    np.testing.assert_array_equal(result, ref)


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("program", [row_mass, _csr_spmv])
def test_masked_partial_rows_keep_original_padding_and_slot_order(program):
    rng = np.random.default_rng(71)
    lengths = np.tile([0, 1, 15, 16, 17, 31, 32, 33, 65], 41)
    cuts = np.cumsum(np.r_[0, lengths], dtype=np.int32)
    ids = rng.integers(0, 257, size=cuts[-1], dtype=np.int32)
    table = rng.integers(-32, 33, size=257).astype("f")
    # Padding an inactive lane with index zero would fetch a NaN.
    ids[ids == 0] = 256
    table[0] = np.nan
    values = rng.integers(-8, 9, size=cuts[-1]).astype("f")
    weighted = program is _csr_spmv
    elements = table[ids] * (values if weighted else 1)
    ref = np.array([elements[a:b].sum() for a, b in zip(cuts[:-1], cuts[1:], strict=True)], "f")
    args = (cuts, ids, values, table) if weighted else (cuts, ids, table)
    for enabled, peel in [(False, False), (True, False), (False, True), (True, True)]:
        config = {"exits": {"mojo": {"options": {
            "dword_gather": enabled, "peel_indexed_tails": peel}}}}
        result = np.full(len(lengths), np.nan, dtype="f")
        I.jit(program, backend="mojo", configuration=config)(*args, outputs=(result,))
        np.testing.assert_array_equal(result, ref)
