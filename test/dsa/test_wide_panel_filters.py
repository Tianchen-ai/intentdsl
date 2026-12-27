"""Recheck channel banks, NRAM ranges and product operands on restart."""
import json
import re

import pytest

import intentdsl as I
from compiler_profiles import specialize
from examples.attention.forward import paged_partials
from examples.attention.online import online_attention_f32
from intentdsl.native import CompilationError


def panel(native=True):
    return specialize("bangc", online_attention_f32, [(8, 128, 32)] * 4 + [None],
                      optimizations={"exits/bangc::panel-matrix-unit": native})


def test_wide_product_packs_each_channel_bank_once():
    cc, source = panel()
    ir = cc.compile(source, exit="bangc", through="dsa@supplied", text=True)
    assert ir.count(b'"dsa.filter_slice"') == 1
    assert b"columns = 128 : i64, depth = 32 : i64, rows = 64 : i64" in ir
    code = json.loads(cc.compile(ir, exit="bangc", after="dsa@supplied"))["source"]
    assert code.count("__MLU_WRAM_SIZE__") == 1
    assert ", 512, NRAM2WRAM, __MLU_WRAM_SIZE__ * 1024 / 16, 15, 512, 1, 512, 15, 8192, 1)" in code
    assert ", 32, 64, 1, 1, 1, 1, 1, 128)" in code
    assert ", 128, 32, 1, 1, 1, 1, 1, 64)" in code
    scalar, source = panel(native=False)
    assert b"__bang_conv(" not in scalar.compile(source, exit="bangc")


@pytest.mark.parametrize("capacity,packed", [(65536, False), (131071, False),
                                             (131072, True), (1048576, True)])
def test_fp16_bank_groups_respect_the_physical_limit(capacity, packed):
    table = (8192, 16, 8, 128)
    shapes = [(16, 32, 128), table, table, (17,), (8192,), (16,), (129,),
              (16, 32, 8), (16, 32, 8, 128), None]
    base, source = specialize("bangc", paged_partials, shapes)
    opts = base.configuration["exits"]["bangc"]["options"]
    opts.update(sram_bytes=4194304, wram_bytes=capacity)
    with base.derive({"exits": {"bangc": {"options": opts}}}) as cc:
        ir = cc.compile(source, exit="bangc", through="dsa@supplied", text=True)
        code = json.loads(cc.compile(ir, exit="bangc", after="dsa@supplied"))["source"]
        assert (b'columns = 512 : i64, depth = 128 : i64, rows = 4' in ir) == packed
        assert (b'columns = 128 : i64, depth = 512 : i64, rows = 4' in ir) == packed
        # The boundary path still has a bank-at-a-time fallback.
        assert b'columns = 64 : i64, depth = 512 : i64, rows = 4' in ir
        assert b"accumulate = true" not in ir
        assert (", 15, 1024, 7, 1024, 15, 16384, 7)" in code) == packed
        if packed:
            bad = ir.replace(b"first = 0 : i64, slice_depth = 128",
                             b"first = 0 : i64, slice_depth = 64", 1)
            assert bad != ir
            with pytest.raises(CompilationError, match="filter"):
                cc.compile(bad, exit="bangc", after="dsa@supplied")


@pytest.mark.parametrize("stage", ["dsa@supplied", "bangc@callable"])
@pytest.mark.parametrize("case", ["missing", "partial", "oversize", "alias",
                                  "origin", "capacity"])
def test_cannot_resume_an_incomplete_or_overlapping_filter(stage, case):
    cc, source = panel()
    ir = cc.compile(source, exit="bangc", through=stage, text=True).decode()
    packing = next(s for s in ir.splitlines() if 'filter_slice"' in s)
    mul = next(s for s in ir.splitlines()
               if '"dsa.panel_contract"' in s or '"bangc_src.wram_conv"' in s)
    if case == "missing":
        changed = ir.replace(packing, "")
    elif case == "partial":
        changed = ir.replace(packing, packing.replace("first = 0", "first = 32"))
    elif case == "oversize":
        changed = ir.replace(packing, packing.replace("columns = 128", "columns = 512"))
    elif case == "alias":
        out, lhs = re.search(r'"\((%\w+), (%\w+),', mul).groups()
        changed = ir.replace(mul, mul.replace(out + ",", lhs + ",", 1))
    elif case == "origin":
        src = re.search(r'"\(%\w+, (%\w+)\)', packing)[1]
        offset = re.search(rf'{src} = "[^"]+"\(%\w+, (%\w+)\)', ir)[1]
        changed = re.sub(rf'{offset} = arith.constant [0-9]+ : i64',
                         offset + " = arith.constant 4 : i64", ir)
    else:
        storage = re.search(r'"\((%\w+),', packing)[1]
        alloc = next(s for s in ir.splitlines() if f"{storage} = " in s)
        changed = ir.replace(alloc, re.sub("elements = [0-9]+", "elements = 4095", alloc))
    assert changed != ir
    with pytest.raises(CompilationError):
        cc.compile(changed, exit="bangc", after=stage)
