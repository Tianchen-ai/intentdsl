"""A direct integer sum can use one member strip without serial prefetch."""

import json

import intentdsl as I
import pytest

from compiler_profiles import profile, specialize
from examples.indexing.ops import merge_counts


@I.kernel
def add_in_order(x: I.In[I.i32, ("R", "C")], y: I.Out[I.i32, ("C",)]):
    for col in I.parallel(x.dim(1)):
        carry = I.i32(0)
        for row in I.ordered(x.dim(0)):
            carry = carry + x[row, col]
        y[col] = carry


@pytest.mark.parametrize("target", ["cutile", "triton"])
def test_a_resident_column_reduction_preserves_the_ordered_control(target):
    for fn in (merge_counts, add_in_order):
        cc, ir = specialize(target, fn, [(1024, 256), (256,)])
        with cc.derive(profile(target)) as c:
            package, report = c.compile(ir, exit=target, explain=True)
        src = json.loads(package)["source"]
        assert (".sum(" in src) == (fn is merge_counts)
        if fn is merge_counts:
            candidates = [e["details"]["candidate"] for e in report["events"]
                          if e["action"] == "candidate"]
            assert not any(c.startswith("prefetch") for c in candidates)


@pytest.mark.parametrize("target", ["cutile", "triton"])
def test_integer_column_sum_on_modular_and_irregular_data(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    for rows, cols in ((1024, 256), (509, 83)):
        x = torch.arange(rows*cols, device="cuda", dtype=torch.int32).reshape(rows, cols)
        x = (x * 123457) - 17
        y = torch.empty(cols, device="cuda", dtype=torch.int32)
        I.jit(merge_counts, backend=target)(x, y)
        torch.testing.assert_close(y, x.long().sum(0).int(), atol=0, rtol=0)
