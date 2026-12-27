"""Strided column strips with explicit wraparound and partial input panels."""
import json
import re

import pytest

import intentdsl as I
from compiler_profiles import specialize
from examples import merge_counts


@I.kernel
def sum_events(events: I.In[I.i32, ("T", "D")], totals: I.Out[I.i32, ("D",)]):
    for d in I.parallel(events.dim(1)):
        totals[d] = I.sum(events[:, d], axis=0)


@pytest.mark.parametrize("program", [merge_counts, sum_events])
@pytest.mark.parametrize("rows,cols", [(512, 256), (17, 91), (4097, 33)])
def test_column_tree_reuses_one_private_integer_panel(program, rows, cols):
    cc, ir = specialize("bangc", program, [(rows, cols), (cols,)])
    dsa = cc.compile(ir, exit="bangc", through="dsa@supplied", text=True)
    pkg = json.loads(cc.compile(dsa, exit="bangc", after="dsa@supplied"))
    assert b"column_panel" in dsa and b"column_totals" in dsa
    assert b"column_partials" not in dsa and b"column_cast" not in dsa
    assert pkg["grid"] == [(cols + 31) // 32, 1, 1]
    assert "__bang_add(" in pkg["source"] and "__bang_sumpool" not in pkg["source"]
    if rows == 512:
        assert pkg["source"].count("__bang_add(") == 10
    else:
        assert pkg["source"].count("__bang_write_value(") >= 2


def test_column_tree_rejects_sequential_state_and_poisoning_overflow_flags():
    cc, src = specialize("bangc", merge_counts, [(64, 128), (128,)])
    ir = cc.compile(src, exit="bangc", through="dsa@formed", text=True)
    assert b"arith.addi" in ir
    ordered = re.sub(rb'(scf.yield [^\n]+\n\s*\}) loc', rb'\1 {kir.sequential_state} loc', ir)
    poison = re.sub(rb'(arith.addi %\w+, %\w+) : i32', rb'\1 overflow<nsw> : i32', ir)
    for altered in (ordered, poison):
        assert altered != ir
        try:
            program = cc.compile(altered, exit="bangc", after="dsa@formed",
                                 through="dsa@supplied", text=True)
        except I.CompilationError as e:
            assert "failed to parse" not in str(e)
            continue
        assert b"column_panel" not in program


@pytest.mark.parametrize("rows,cols", [(17, 91), (512, 256), (4097, 33)])
def test_integer_column_tree_on_mlu(rows, cols):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    gen = torch.Generator().manual_seed(413)
    x = torch.randint(-2**31, 2**31, (rows, cols), dtype=torch.int32, generator=gen)
    x[:, :4] = torch.tensor([2**31 - 1, -(2**31), 1, -1], dtype=torch.int32)
    expected = x.long().sum(0).int()
    out = torch.zeros((cols,), dtype=torch.int32, device="mlu")
    I.jit(merge_counts, backend="bangc")(x.to("mlu"), outputs=[out])
    assert torch.equal(out.cpu(), expected)
