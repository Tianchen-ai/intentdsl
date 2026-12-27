"""Construction of the MTP-372 natural exponential's three linear tables."""
import json
import math
import re
import struct

import intentdsl as I
import pytest
from compiler_profiles import specialize
from examples import softmax


def from_bits(bits):
    return struct.unpack("f", struct.pack("I", bits))[0]


def rounded(number):
    return struct.unpack("f", struct.pack("f", number))[0]


def center(i):
    mid = (i + .5) / 2
    bits = struct.unpack("I", struct.pack("f", mid))[0]
    if i == -1:
        # At the negative side of zero, minimizing exp(c)'s error alone
        # loses the 1-ulp bound after the r + r^2 * (...) addition. Among
        # the 64 closest exp values in [-160000,80000) adjacent encodings,
        # choose the center minimizing peak composed error over this cell.
        return from_bits(bits - 38243)
    return min((from_bits(bits + d) for d in range(-512, 513)),
               key=lambda c: abs(1. - rounded(math.exp(c)) / math.exp(c)))


def test_centered_exp_coefficients():
    cc, source = specialize("bangc", softmax, [(512, 4096)] * 2)
    with cc:
        code = json.loads(cc.compile(source, exit="bangc"))["source"]

    def check(table, values):
        bank = code.split(f"float {table}[128] = {{")[1].split("};")[0]
        actual = [float(t.strip()[:-1]) for t in bank.split(",") if t.strip()]
        assert struct.pack("128f", *actual) == struct.pack("128f", *values)

    centers = [center(i) for i in range(-32, 32)]
    check("exp_offsets", [1.] * 64 + [-c for c in centers])
    check("exp_factors", [0.] * 64 + [math.exp(c) for c in centers])

    def remainder(r):
        # Evaluate the removable singularity at zero without cancellation.
        return sum(r ** k / math.factorial(k + 3) for k in range(12))

    slopes, offsets = [], []
    for i in range(-32, 32):
        mid = (i + .5) / 128
        left, right = remainder(i / 128), remainder((i + 1) / 128)
        slope = (right - left) * 128
        slopes.append(slope)
        offsets.append((left + right + 2 * remainder(mid)) / 4 - slope * mid)
    check("exp_residual", slopes + offsets)


@I.kernel
def pair(x: I.In[I.f32, ("M", "N")], y: I.Out[I.f32, ("M", "N")]):
    for i in I.parallel(x.dim(0)):
        v = x[i, :]
        y[i, :] = I.exp(v) + I.exp(-v)


def test_one_private_workspace_per_device_kernel():
    cc, source = specialize("bangc", pair, [(512, 4096)] * 2)
    with cc:
        ir = cc.compile(source, exit="bangc", through="bangc@callable", text=True).decode()
        assert ir.count('"bangc_src.exp_workspace"') == 1
        assert ir.count('"bangc_src.row_exp"') == 2
        code = json.loads(cc.compile(source, exit="bangc"))["source"].split("__mlu_global__")[-1]
        assert code.count("exp_init_cells(") == 1
        assert code.index("exp_init_cells(") < code.index("for (")
        assert code.count("row_exp(") == 2
        # A buffer with the same shape may not alias the data or escape
        # between the calls. Replay must reject a forged output operand.
        decl = next(s for s in ir.splitlines() if '"bangc_src.exp_workspace"' in s)
        ref = decl.split("=")[0].strip()
        line = next(s for s in ir.splitlines() if '"bangc_src.row_exp"' in s)
        bad = re.sub(r'row_exp"\(%\w+,', f'row_exp"({ref},', line)
        bad = bad.replace("memref<?xf32", "memref<16384xf32", 1)
        assert line != bad
        with pytest.raises(I.CompilationError, match="exclusive exponential workspace"):
            cc.compile(ir.replace(line, bad), exit="bangc", after="bangc@callable")
