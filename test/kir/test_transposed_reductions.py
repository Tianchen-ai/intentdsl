"""Contiguous output planes sharing one dynamic, transposed reduction."""
import json

import pytest

import intentdsl as I
from examples.linalg.ops import grouped_weight_gradient
from test_segmented_programs import specialize


def bound():
    x = (3840, 4096)
    cc, _ = specialize("mojo", grouped_weight_gradient, [x, x, (5,), (4, 4096, 4096)])
    target = {"workers": 8, "vector_bits": 512, "vector_registers": 32, "calibration": "x86"}
    ir = I.canonical_ir(grouped_weight_gradient,
                        dimensions=dict(T=3840, K=4096, N=4096, E=4, E1=5))
    return cc.derive({"exits": {"mojo": {"options": target}}}), ir


def test_complete_panels_keep_one_register_product_and_an_ordered_suffix():
    cc, src = bound()
    src = src.replace(b"grouped_weight_gradient", b"leading_sum")
    program = cc.compile(src, exit="mojo", through="cpu@vectorized", text=True)
    assert b"cpu.explicit_owner_group" in program
    assert program.count(b"cpu.register_panel = array<i64: 8, 2, 16>") == 1
    assert b"vector.shuffle" in program
    assert b"arith.remui" in program
    assert program.count(b"memref.alloca()") == 3
    code = json.loads(cc.compile(src, exit="mojo"))["source"]
    assert "unsafe_stack_allocation" in code and "fma(" in code


@pytest.mark.parametrize("change", ["forbid", "broadcast", "alias"])
def test_incompatible_access_or_contraction_does_not_pack(change):
    cc, src = bound()
    if change == "forbid":
        original = cc.compile(src, exit="mojo", through="cpu@buffers", text=True)
        off = original.replace(b'kir.fp_contract = "on"', b'kir.fp_contract = "off"')
        assert off != original
        ir = cc.compile(off, exit="mojo", after="cpu@buffers", through="cpu@vectorized", text=True)
        assert b"vector.fma" not in ir
    else:
        opts = cc.configuration["exits"]["mojo"]["options"]
        if change == "alias":
            opts["arguments"][1]["alias_group"] = 0
        else:
            opts["arguments"][0]["strides"][0] = 0
        other = cc.derive({"exits": {"mojo": {"options": opts}}})
        ir = other.compile(src, exit="mojo", through="cpu@vectorized", text=True)
    assert b"cpu.register_panel" not in ir and b"vector.shuffle" not in ir


def test_exact_tail_empty_and_clipped_intervals_reuse_output():
    torch = pytest.importorskip("torch")
    rng = torch.Generator().manual_seed(4236)
    x = torch.randint(-3, 4, (320, 256), generator=rng).half() / 16
    dy = torch.randint(-4, 5, (320, 256), generator=rng).half() / 8
    cuts = torch.tensor([0, 64, 64, 127, 256, 257, -3, 500], dtype=torch.int32)
    out = torch.empty((len(cuts) - 1, 256, 256), dtype=torch.float16)
    prepared = I.jit(grouped_weight_gradient, backend="mojo").prepare(x, dy, cuts, outputs=(out,))
    for _ in range(2):
        out.fill_(torch.nan)
        prepared.execute()
        expected = torch.stack([(x[l:r].double().T @ dy[l:r].double()).half()
                                for l, r in zip(cuts, cuts[1:])])
        torch.testing.assert_close(out, expected, atol=0., rtol=0.)
        x.neg_()
        cuts.copy_(torch.tensor([-500, 1, 65, 67, 63, 191, 191, 320], dtype=torch.int32))

    # The last live member precedes a poison row. Even zero coefficients
    # must never authorize an unmasked load of the next operand.
    cuts.copy_(torch.tensor([0, 65, 65, 65, 65, 65, 65, 65], dtype=torch.int32))
    x[65:].zero_()
    dy[65:] = torch.nan
    prepared.execute()
    torch.testing.assert_close(out[0], (x[:65].double().T @ dy[:65].double()).half(), atol=0., rtol=0.)
    assert torch.count_nonzero(out[1:]) == 0
