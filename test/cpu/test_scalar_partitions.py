"""Reduction partitions carry worker ordinals, even for a one-element output."""
import os
import shutil

import pytest
import intentdsl as I
from examples.linalg.layouts import vector_dot
from rvv_support import vector_options


@I.kernel
def distance(x: I.In[I.f32, ("N",)], y: I.In[I.f32, ("N",)], z: I.Out[I.f32, (1,)]):
    delta = x[:] - y[:]
    z[0] = I.sum(delta * delta, axis=0)


@I.kernel
def ordered_sum(x: I.In[I.f32, ("N",)], y: I.In[I.f32, ("N",)], z: I.Out[I.f32, (1,)]):
    v = I.f32(0)
    for k in I.ordered(x.dim(0)):
        v = v + x[k] * y[k]
    z[0] = v


def compile_sum(fn, target, n, *, change="", workers=8):
    views = [dict(shape=[length], strides=[1], alias_group=i)
             for i, length in enumerate((n, n, 1))]
    if change == "alias":
        views[0]["alias_group"] = 2
    if change == "stride":
        views[1]["strides"] = [2]
    machine = vector_options() if target == "rvv" else dict(
        vector_bits=512, vector_registers=32, calibration="x86")
    machine.update(workers=workers, arguments=views, l1_cache_bytes=49152, l2_cache_bytes=1048576)
    with I.Compiler(configuration={"exits": {target: {"options": machine}}}) as cc:
        src = I.canonical_ir(fn)
        if change == "strict":
            src = src.replace(b"kir.structured", b"kir.structured, kir.strict_numerics")
            assert b"kir.strict_numerics" in src
        plan = cc.compile(src, exit=target, through="cpu@formed", text=True)
        if b"cpu.column_partitions" in plan:
            ir = cc.compile(src, exit=target, through="cpu@vectorized", text=True)
            assert b"cpu.private_columns" in ir
            assert b"vector.reduction" in ir
            assert cc.compile(src, exit=target)
        return plan


@pytest.mark.parametrize("target", ["mojo", "rvv"])
@pytest.mark.parametrize("n", [1048576, 1048583])
def test_partitioned_sum_and_odd_span(target, n):
    for fn in [vector_dot, distance]:
        ir = compile_sum(fn, target, n)
        assert b"cpu.column_partitions = 8" in ir
        assert f"cpu.column_rows = {n}".encode() in ir


@pytest.mark.parametrize("change", ["strict", "alias", "stride", "ordered", "serial", "tiny"])
def test_no_split_without_permission_and_work(change):
    fn = ordered_sum if change == "ordered" else vector_dot
    ir = compile_sum(fn, "mojo", 13 if change == "tiny" else 1048576,
                     change=change, workers=1 if change == "serial" else 8)
    assert b"cpu.column_partitions" not in ir
    if change == "ordered":
        assert b"kir.sequential_state" in ir


def test_checkpoint_without_numeric_policy_keeps_the_direct_owner():
    import re
    views = [dict(shape=[n], strides=[1], alias_group=i)
             for i, n in enumerate([1048576, 1048576, 1])]
    opts = dict(workers=8, vector_bits=512, calibration="x86", arguments=views)
    with I.Compiler(configuration={"exits": {"mojo": {"options": opts}}}) as cc:
        src = cc.compile(I.canonical_ir(vector_dot), exit="mojo", through="cpu@formed", text=True)
        assert b"cpu.column_partitions" in src
        unbound = re.sub(rb' \{cpu\.column_partitions[^}]*\}', b'', src)
        unbound = unbound.replace(b', kir.normalization = "online-eligible"', b'')
        assert b'kir.normalization' not in unbound and b'cpu.grain' not in unbound
        plan = cc.compile(unbound, exit="mojo", after="cpu@panels", through="cpu@formed", text=True)
        assert b"cpu.column_partitions" not in plan


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
def test_root_ordered_scalar_keeps_source_order():
    torch = pytest.importorskip("torch")
    x = torch.tensor([2.**26, 1., -(2.**26), 1.], dtype=torch.float32).repeat(257)
    result = I.jit(ordered_sum, backend="mojo")(x, torch.ones_like(x))
    assert result.item() == 1.


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
def test_distinct_partitions_and_tails_reach_the_single_output():
    torch = pytest.importorskip("torch")
    n = 1048583
    x = torch.zeros(n, dtype=torch.float32)
    x[::32769] = torch.arange(x[::32769].numel()).float() - 12
    x[-7:] = torch.arange(1, 8).float()
    y = torch.ones_like(x)
    for fn, expected in [(vector_dot, (x * y).sum()), (distance, ((x - y)**2).sum())]:
        kernel = I.jit(fn, backend="mojo")
        out = torch.empty(1)
        call = kernel.prepare(x, y, outputs=(out,))
        for fill in (torch.nan, -17.):
            out.fill_(fill)
            call.execute()
            assert out.item() == expected.item()
