import numpy as np
import pytest

import intentdsl as I
from workspace_cases import fresh_workspace


def test_whole_overwrite_and_identity_mesh_are_local_effects():
    root, = I.canonical_ir(fresh_workspace, np.zeros((16, 8), dtype=np.float32))
    assert b'"kir.gather"' not in root
    assert b'"kir.buffer_load"' in root
    assert [s[0] for s in fresh_workspace.steps] == ["allocate", "allocate", "call"]


@I.kernel
def partial(x: I.InOut[I.f32, (4,)], y: I.Out[I.f32, (4,)]):
    x[:2] = I.f32(2)
    y[:] = x[:]


@I.kernel
def reads_rhs(x: I.InOut[I.f32, (4,)], y: I.Out[I.f32, (4,)]):
    x[:] = x[:] + I.f32(1)
    y[:] = x[:]


@I.kernel
def conditional(x: I.InOut[I.f32, (4,)], y: I.Out[I.f32, (4,)]):
    for i in I.ordered(0):
        x[:] = I.f32(2)
    y[:] = x[:]


@pytest.mark.parametrize("op", [partial, reads_rhs, conditional])
def test_partial_conditional_or_recursive_write_requires_initialization(op):
    with pytest.raises(ValueError, match="read before initialization"):
        @I.program
        def invalid():
            x = I.workspace(I.f32, (4,))
            y = I.output(I.f32, (4,))
            op(x, y)
            return y


def test_repeated_slot_is_not_fresh():
    @I.kernel
    def duplicate(x: I.InOut[I.f32, (4,)], z: I.Out[I.f32, (4,)]):
        x[:] = I.f32(2)
        z[:] = x[:]

    with pytest.raises(ValueError, match="read before initialization"):
        @I.program
        def invalid():
            x = I.workspace(I.f32, (4,))
            y = I.output(I.f32, (4,))
            alias = x[:]
            duplicate(x, alias)
            return y


def test_non_cartesian_coordinates_keep_gather_semantics():
    @I.kernel
    def diagonal(x: I.In[I.f32, (8, 8)], y: I.Out[I.f32, (8,)]):
        i = I.indices(I.domain(0, 8))
        y[:] = x[i, i]

    @I.kernel
    def swapped(x: I.In[I.f32, (8, 8)], y: I.Out[I.f32, (8, 8)]):
        i = I.indices(I.domain(0, 8))
        y[:, :] = x[i[None, :], i[:, None]]

    @I.kernel
    def shifted(x: I.In[I.f32, (8, 8)], y: I.Out[I.f32, (7, 8)]):
        i = I.indices(I.domain(1, 8))
        j = I.indices(I.domain(0, 8))
        y[:, :] = x[i[:, None], j[None, :]]

    for case in (diagonal, swapped, shifted):
        assert b'"kir.gather"' in I.canonical_ir(case)


def test_exact_partition_can_initialize_inout():
    from workspace_cases import partitioned_workspace
    x, y = np.ones((12, 7), dtype=np.float32), np.ones((12, 2), dtype=np.float32)
    ir, = I.canonical_ir(partitioned_workspace, x, y)
    assert b'"kir.buffer_load"' in ir
    assert not any(s[0] == "fill" for s in partitioned_workspace.steps)


def test_hole_alias_or_early_read_prevents_definition():
    @I.kernel
    def gap(x: I.InOut[I.f32, (4,)], y: I.Out[I.f32, (4,)]):
        x[:2] = I.f32(0)
        x[3:] = I.f32(1)
        y[:] = x[:]

    @I.kernel
    def premature(x: I.InOut[I.f32, (4,)], y: I.Out[I.f32, (4,)]):
        x[:2] = I.f32(0)
        y[:] = x[:]
        x[2:] = I.f32(1)

    for kernel in (gap, premature):
        with pytest.raises(ValueError, match="read before initialization"):
            @I.program
            def invalid():
                x = I.workspace(I.f32, (4,))
                y = I.output(I.f32, (4,))
                kernel(x, y)
                return y


def test_branch_local_names_need_definitions_on_every_incoming_path():
    @I.kernel
    def local(x: I.In[I.i32, (8,)], y: I.Out[I.i32, (8,)]):
        for i in I.parallel(8):
            acc = x[i]
            if acc < 0:
                temp = -acc
                acc = temp + I.i32(1)
            else:
                if acc > 0:
                    temp = acc + I.i32(1)
                    acc = temp + I.i32(2)
            y[i] = acc

    @I.kernel
    def undefined(x: I.In[I.i32, (8,)], y: I.Out[I.i32, (8,)]):
        for i in I.parallel(8):
            if x[i] < 0:
                temp = -x[i]
            else:
                if x[i] > 0:
                    temp = x[i]
            y[i] = temp

    ir = I.canonical_ir(local)
    assert ir.count(b'"scf.if"') == 2
    with pytest.raises((ValueError, KeyError), match="temp"):
        I.canonical_ir(undefined)


def test_parallel_cover_is_a_full_definition_only_for_a_bijection():
    from workspace_cases import distributed_workspace
    assert [s[0] for s in distributed_workspace.steps] == ["allocate", "allocate", "call", "call"]
    assert len(I.canonical_ir(distributed_workspace, np.ones((2, 5, 7, 13), dtype=np.float32))) == 2

    @I.kernel
    def gap(a: I.InOut[I.f32, (4, 5)]):
        for r in I.parallel(19):
            a[r // 5, r % 5] = I.f32(1.0)

    @I.kernel
    def collide(a: I.InOut[I.f32, (4, 5)]):
        for r in I.parallel(20):
            a[r // 5, r % 4] = I.f32(1.0)

    @I.kernel
    def shadow(a: I.InOut[I.f32, (4, 5)]):
        for r in I.parallel(20):
            c = r % 5
            c = 0
            a[r // 5, c] = I.f32(1.0)

    @I.kernel
    def reads(a: I.InOut[I.f32, (4, 5)]):
        for r in I.parallel(20):
            v = a[r // 5, r % 5]
            a[r // 5, r % 5] = v

    @I.kernel
    def conditional(a: I.InOut[I.f32, (4, 5)]):
        for r in I.parallel(20):
            if r > 0:
                a[r // 5, r % 5] = I.f32(1.0)

    for stage in (gap, collide, shadow, reads, conditional):
        with pytest.raises(ValueError, match="read before initialization"):
            @I.program
            def invalid():
                work = I.workspace(I.f32, (4, 5))
                y = I.output(I.f32, (4, 5))
                stage(work)
                return y
