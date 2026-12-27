"""Independent destination rows and ordered repeated updates."""
import os
import shutil

import numpy as np
import pytest

import intentdsl as I
from compiler_profiles import specialize
from examples.indexing.relations import embedding_backward_atomic


def machine(workers):
    return {"exits": {"mojo": {"options": dict(
        workers=workers, calibration="x86", vector_bits=512, vector_registers=32)}}}


@pytest.mark.parametrize("workers,count,rows,width,by_row", [
    (8, 32768, 8192, 1021, True),
    (3, 137, 29, 79, True),
    (4, 101, 3, 97, False),
    (4, 101, 29, 47, False),
    (4, 13, 29, 97, False),
    (1, 137, 29, 79, False),
])
def test_indirect_owners_cover_exactly_one_axis(workers, count, rows, width, by_row):
    cc, ir = specialize("mojo", embedding_backward_atomic,
                        [(count,), (count, width), (rows, width)])
    with cc.derive(machine(workers)) as c:
        body = c.compile(ir, exit="mojo", through="cpu@vectorized", text=True)
        assert f"axes = array<i64: {0 if by_row else 1}>".encode() in body
        assert f"cpu.owners = {rows if by_row else width} :".encode() in body
        if by_row:
            grain = (rows + workers - 1) // workers
            assert f"cpu.worker_grain = {grain} :".encode() in body
        assert body.count(b"vector.transfer_read") == 2
        assert body.count(b"vector.transfer_write") == 1
        assert c.compile(body, after="cpu@vectorized", exit="mojo")


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("hot", [True, False])
def test_negative_ids_tails_and_repeated_keys_match_sequential_adds(hot):
    rng = np.random.default_rng(371)
    m, n, d = 4099, 131, 143
    ids = rng.integers(0, 1 if hot else n, m, dtype=np.int32)
    ids[:9] = [-1, n, -(2 ** 31), 2 ** 31 - 1, 0, n - 1, 0, 0, n - 1]
    gradients = rng.normal(size=(m, d)).astype("f")
    gradients[[4, 6, 7]] = np.array([1.e20, -1.e20, 1.], "f")[:, None]
    table = rng.normal(size=(n, d)).astype("f")
    expected = table.copy()
    for index, value in zip(ids, gradients):
        if 0 <= index < n:
            expected[index] += value
    I.jit(embedding_backward_atomic, backend="mojo", configuration=machine(4))(
        ids, gradients, table)
    np.testing.assert_array_equal(table, expected)
