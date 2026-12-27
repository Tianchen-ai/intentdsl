"""Typed reductions and order-sensitive traversals use distinct contracts."""
import os
import shutil

import numpy as np
import pytest

import intentdsl as I
from examples.reductions import compositions as online
from examples.recurrences.queues import segmented_moments
from examples.recurrences.segments import linear_scan
from examples.attention.online import online_attention
from test_segmented_programs import specialize


@I.fn
def add_statistics(a, b):
    return I.record(total=a.total + b.total, count=a.count + b.count,
                    fourth=a.fourth + b.fourth)


@I.kernel
def statistics(x: I.In[I.f64, ("B", "N")],
               count: I.Out[I.i64, ("B",)],
               total: I.Out[I.f64, ("B",)],
               fourth: I.Out[I.f64, ("B",)]):
    for r in I.parallel(x.dim(0)):
        a = x[r, :]
        square = a * a
        sample = I.record(count=I.full(a.shape, 1, dtype=I.i64),
                          total=a, fourth=square * square)
        seed = I.record(count=I.i64(3), total=I.f64(5), fourth=I.f64(7))
        result = I.reduce(sample, axis=0, init=seed, combine=add_statistics)
        count[r] = result.count
        total[r] = result.total
        fourth[r] = result.fourth


@I.fn
def choose(a, b):
    left = (a.score > b.score) | ((a.score == b.score) & (a.position < b.position))
    return I.record(score=I.select(left, a.score, b.score),
                    position=I.select(left, a.position, b.position))


@I.kernel
def prefix_statistics(x: I.In[I.f64, ("B", "N")], n: I.i32,
                      count: I.Out[I.i64, ("B",)],
                      total: I.Out[I.f64, ("B",)]):
    for row in I.parallel(x.dim(0)):
        data = x[row, :I.cast(n, I.index)]
        sample = I.record(count=I.full(data.shape, 1, dtype=I.i64),
                          total=data, fourth=data * data)
        seed = I.record(count=I.i64(3), total=I.f64(5), fourth=I.f64(7))
        result = I.reduce(sample, axis=0, init=seed, combine=add_statistics)
        count[row] = result.count
        total[row] = result.total


@I.kernel
def ranked(x: I.In[I.f32, ("B", "N")], ids: I.In[I.i64, ("B", "N")],
           result: I.Out[I.i64, ("B",)]):
    for r in I.parallel(x.dim(0)):
        best = I.reduce(I.record(score=x[r, :], position=ids[r, :]),
                        axis=0, combine=choose,
                        init=I.record(score=I.f32(-I.inf), position=I.i64(2147483647)))
        result[r] = best.position


@I.kernel
def ordered_sub(x: I.In[I.f32, ("B", "N")], out: I.Out[I.f32, ("B",)]):
    for row in I.parallel(x.dim(0)):
        state = I.f32(0)
        for k in I.ordered(x.dim(1)):
            state = x[row, k] - state
        out[row] = state


@I.kernel
def ordered_integer_state(x: I.In[I.i32, ("B", "N")], out: I.Out[I.i32, ("B",)]):
    for r in I.parallel(x.dim(0)):
        state = I.i32(3)
        for j in I.ordered(x.dim(1)):
            state = state + x[r, j]
        out[r] = state


@pytest.mark.parametrize("backend", ["mojo", "rvv"])
def test_ordered_primitive_does_not_enter_the_unordered_member_vectorizer(backend):
    cc, src = specialize(backend, ordered_integer_state, [(8, 1024), (8,)])
    vector = cc.compile(src, exit=backend, through="cpu@vectorized", text=True)
    assert b"vector.reduction <add>" not in vector
    assert b"kir.permutable_reduction" not in vector
    ir = cc.compile(src, exit=backend, through="cpu@formed", text=True)
    assert b"kir.sequential_state" in ir
    unsafe = ir.replace(b"kir.sequential_state", b"kir.sequential_state, kir.permutable_reduction")
    with pytest.raises(I.CompilationError, match="sequential state"):
        cc.compile(unsafe, exit=backend, after="cpu@formed", through="cpu@tasked")


@pytest.mark.parametrize("fn", [online.stable_softmax_online, online.streamed_online_softmax,
                                 online.streamed_online_softmax_inline,
                                 online.streamed_online_softmax_f16])
def test_record_tree_requires_permutation_and_numerical_permission(fn):
    cc, src = specialize("mojo", fn, [(4, 273)]*2)
    formed = cc.compile(src, exit="mojo", through="cpu@formed", text=True)
    assert b"kir.permutable_reduction" in formed and b"cpu.record_merge" in formed
    with cc.derive({"exits": {"mojo": {"options": {"partial_records": False}}}}) as off:
        assert b"cpu.partial_records" not in off.compile(src, exit="mojo", through="cpu@vectorized", text=True)
    bad = formed.replace(b"kir.permutable_reduction", b"kir.reassociated_only")
    with pytest.raises(I.CompilationError, match="permutable"):
        cc.compile(bad, exit="mojo", after="cpu@formed", through="cpu@vectorized", text=True)
    for flag in (b"kir.strict_numerics", b'kir.normalization = "source"'):
        strict = src.replace(b"kir.structured", flag + b", kir.structured")
        assert strict != src
        assert b"cpu.partial_records" not in cc.compile(strict, exit="mojo", through="cpu@vectorized", text=True)
    vec = cc.compile(src, exit="mojo", through="cpu@vectorized", text=True)
    assert b"cpu.partial_records" in vec and b"vector.shuffle" in vec


@pytest.mark.parametrize("fn,shapes", [
    (segmented_moments, [(2, 65)] * 4),
    (ordered_sub, [(2, 65), (2,)]),
    (linear_scan, [(2, 65, 8)]*3 + [(2, 8, 8), (2, 65, 8), (2, 8, 8)]),
    (online_attention, [(1, 2, 65, 64)]*4 + [None]),
])
def test_ordered_programs_do_not_acquire_permutation(fn, shapes):
    cc, src = specialize("mojo", fn, shapes)
    for stage in ("cpu@formed", "cpu@vectorized"):
        ir = cc.compile(src, exit="mojo", through=stage, text=True)
        assert b"kir.permutable_reduction" not in ir and b"cpu.partial_records" not in ir
    if fn is ordered_sub:
        forged = src.replace(b"}) : (index, index, index, f32)",
                             b"}) {kir.permutable_reduction} : (index, index, index, f32)")
    else:
        forged = src.replace(b"}) {axis = 0 : i64,", b"}) {kir.permutable_reduction, axis = 0 : i64,")
    assert forged != src
    for permission in (b"kir.permutable_reduction", b"kir.reassociate",
                       b"kir.reduce_fold", b"kir.contract_fold"):
        with pytest.raises(I.CompilationError, match="permutation proof"):
            cc.compile(forged.replace(b"kir.permutable_reduction", permission),
                       exit="mojo", through="kir@canonical", text=True)


@pytest.mark.parametrize("fn,shapes", [
    (statistics, [(3, 67)] + [(3,)] * 3),
    (ranked, [(3, 67), (3, 67), (3,)]),
])
def test_wide_record_tree(fn, shapes):
    cc, src = specialize("mojo", fn, shapes)
    ir = cc.compile(src, exit="mojo", through="cpu@vectorized", text=True)
    assert b"cpu.partial_records" in ir and b"vector<4xi64>" in ir
    assert b"cpu.record_merge" not in ir
    assert cc.compile(src, exit="mojo")


@pytest.mark.parametrize("length,registers,paired", [
    (259, 32, True), (251, 32, False), (259, 16, False), (67, 32, False),
])
def test_independent_record_chains_need_two_complete_streams(length, registers, paired):
    cc, src = specialize("mojo", statistics, [(4, length)] + [(4,)] * 3)
    options = dict(vector_bits=512, vector_registers=registers)
    with cc.derive({"exits": {"mojo": {"options": options}}}) as driver:
        ir = driver.compile(src, exit="mojo", through="cpu@vectorized", text=True)
        assert b"cpu.partial_records" in ir
        assert (b"cpu.record_chains = 2" in ir) == paired


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("length", [67, 259])
def test_record_results_and_noncommutative_prefixes(length):
    rng = np.random.default_rng(771)
    x = rng.integers(-3, 4, size=(4, length))
    count, total, fourth = I.jit(statistics, backend="mojo")(x.astype("d"))
    np.testing.assert_array_equal(count, length + 3)
    np.testing.assert_array_equal(total, 5 + x.sum(axis=1))
    np.testing.assert_array_equal(fourth, 7 + (x**4).sum(axis=1))
    ids = np.stack([rng.permutation(length) for _ in range(4)]).astype(np.int64)
    indices = I.jit(ranked, backend="mojo")(x.astype("f"), ids)
    np.testing.assert_array_equal(indices, np.where(x == x.max(axis=1)[:, None], ids, length).min(axis=1))
    events = x.astype("i")
    keep = np.ones_like(events)
    keep[:, [4, 16, 63, 64]] = 0
    got = I.jit(segmented_moments, backend="mojo")(events, keep)
    for result, vals in zip(got, (events, events**2), strict=True):
        expected = vals.copy()
        for i in range(1, length):
            expected[:, i] += keep[:, i] * expected[:, i-1]
        np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("vectorize", [False, True])
@pytest.mark.parametrize("tree", [False, True])
def test_output_packets_and_record_tree_have_independent_footprints(vectorize, tree):
    cc, src = specialize("mojo", online.streamed_online_softmax_f16, [(2, 8192)] * 2)
    options = {
        "nodes": {"cpu": {"optimizations": {
            "levels/execution/cpu::member-vectors": vectorize}}},
        "exits": {"mojo": {"options": {"partial_records": tree}}},
    }
    with cc.derive(options) as variant:
        ir = variant.compile(src, exit="mojo", through="cpu@vectorized", text=True)
    assert (b"vector.transfer_write" in ir) == vectorize
    assert (b"cpu.partial_records" in ir) == tree
    assert (b"vector.shuffle" in ir) == tree


def test_dynamic_record_tree_guards_the_first_vector():
    cc, src = specialize("mojo", prefix_statistics, [(2, 67), None, (2,), (2,)])
    ir = cc.compile(src, exit="mojo", through="cpu@vectorized", text=True)
    assert b"cpu.partial_records" in ir and b"scf.if" in ir


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
def test_runtime_record_tail_and_exceptional_values():
    kernel = I.jit(prefix_statistics, backend="mojo")
    for n in (0, 1, 3, 4, 7, 8, 9, 64, 67):
        values = np.arange(134, dtype="d").reshape(2, 67)
        values[:, n:] = np.nan
        count, total = kernel(values, n)
        np.testing.assert_array_equal(count, n + 3)
        np.testing.assert_array_equal(total, values[:, :n].sum(axis=1) + 5)
    x = np.ones((4, 67), dtype="d")
    x[0, 63], x[1, 65], x[2, 0], x[2, 66], x[3, 15] = np.inf, -np.inf, np.inf, -np.inf, np.nan
    count, total, fourth = I.jit(statistics, backend="mojo")(x)
    np.testing.assert_array_equal(count, 70)
    np.testing.assert_array_equal(total, [np.inf, -np.inf, np.nan, np.nan])
    np.testing.assert_array_equal(fourth, [np.inf, np.inf, np.inf, np.nan])
