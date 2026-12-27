"""An index per owner is not a shared payload across member streams."""
import os
import shutil

import pytest
import intentdsl as I
from compiler_profiles import specialize
from examples.indexing.relations import embedding_i32, scalar_table_lookup


@I.kernel
def row_bias(x: I.In[I.f32, ("M", "N")], bias: I.In[I.f32, ("M",)],
             out: I.Out[I.f32, ("M", "N")]):
    for row in I.parallel(x.dim(0)):
        out[row, :] = x[row, :] + bias[row]


@I.kernel
def shared_bias(x: I.In[I.f32, ("M", "N")], bias: I.In[I.f32, ("N",)],
                out: I.Out[I.f32, ("M", "N")]):
    for row in I.parallel(x.dim(0)):
        out[row, :] = x[row, :] + bias[:]


def plan(fn, columns):
    table, ids = (1024, columns), (1024,)
    shapes = ([ids, table, table] if fn is scalar_table_lookup else
              [table, (columns,) if fn is shared_bias else ids, table])
    cc, src = specialize("mojo", fn, shapes)
    opts = dict(workers=8, calibration="x86", vector_bits=512, vector_registers=32,
                l1_cache_bytes=49152, l2_cache_bytes=2097152)
    with cc.derive({"exits": {"mojo": {"options": opts}}}) as c:
        return c.compile(src, exit="mojo", through="cpu@vectorized", text=True).decode()


@pytest.mark.parametrize("fn", [embedding_i32, scalar_table_lookup, row_bias])
@pytest.mark.parametrize("columns", [1021, 1024])
def test_distinct_rows_have_one_owner_and_full_vector_strips(fn, columns):
    ir = plan(fn, columns)
    assert "cpu.owner_batch = 1 " in ir
    assert "vector.transfer_write" in ir and "vector.create_mask" not in ir
    assert ("cpu.scalar_tail" in ir) == bool(columns % 16)


def test_shared_payload_and_short_rows_keep_their_own_schedule():
    assert "cpu.owner_batch = 1 " not in plan(shared_bias, 1024)
    ir = plan(embedding_i32, 47)
    assert "vector.create_mask" in ir and "cpu.scalar_tail" not in ir


@pytest.mark.parametrize("columns", [128, 129, 143, 1021])
def test_whole_rows_with_negative_and_repeated_ids(columns):
    if not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    torch = pytest.importorskip("torch")
    ids = torch.tensor([-31, 0, -1, 30, 2, 2, 19, -2] * 33, dtype=torch.int32)
    table = torch.arange(31 * columns, dtype=torch.float32).reshape(31, columns)
    out = torch.full((len(ids) + 2, columns), -123., dtype=torch.float32)
    I.jit(embedding_i32, backend="mojo")(table, ids, out[1:-1])
    torch.testing.assert_close(out[1:-1], table[ids.long()], rtol=0, atol=0)
    assert (out[[0, -1]] == -123.).all()
