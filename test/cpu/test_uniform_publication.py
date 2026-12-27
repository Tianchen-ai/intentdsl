"""Host team selection follows the work left after index folds."""
import json
import os
import shutil
import pytest
import intentdsl as I
from examples import row_boolean_reduction


@I.kernel
def fill_rows(shape: I.In[I.f32, ("M", "N")], x: I.Out[I.i32, ("M",)]):
    for i in I.parallel(shape.dim(0)):
        x[i] = I.i32(17)


@I.kernel
def indexed_rows(shape: I.In[I.f32, ("M", "N")], x: I.Out[I.i32, ("M",)]):
    for i in I.parallel(shape.dim(0)):
        x[i] = I.cast(i, I.i32)


def host(fn, *, m=8192, cache=49152, stride=1):
    args = [dict(shape=[m, 4093], strides=[4093, 1], alias_group=0),
            dict(shape=[m], strides=[stride], alias_group=1)]
    opts = dict(vector_bits=512, vector_registers=32, workers=8, calibration="x86",
                arguments=args, l1_cache_bytes=cache)
    with I.Compiler(configuration={"exits": {"mojo": {"options": opts}}}) as c:
        return json.loads(c.compile(I.canonical_ir(fn), exit="mojo"))["host"]


@pytest.mark.parametrize("fn", [fill_rows, row_boolean_reduction])
def test_only_dense_invariant_stores_inside_the_private_cache(fn):
    assert "#pragma omp" not in host(fn)
    assert "#pragma omp" in host(fn, m=65536)
    assert "#pragma omp" in host(fn, cache=16384)
    assert "#pragma omp" in host(fn, stride=3)
    assert "#pragma omp" in host(fn, cache=0)


def test_varying_output_keeps_its_worker_schedule():
    assert "#pragma omp" in host(indexed_rows)


def test_generic_constant_and_folded_boolean_execute():
    if not shutil.which(os.environ.get("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    torch = pytest.importorskip("torch")
    for fn, expected in [(fill_rows, 17), (row_boolean_reduction, 3)]:
        f = I.jit(fn, backend="mojo")
        for m in (8192, 8179):
            result = f(torch.empty(m, 31))
            assert torch.equal(result, torch.full((m,), expected, dtype=torch.int32))
