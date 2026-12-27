import json

import pytest

import intentdsl as I
from compiler_profiles import specialize
from domain_cases import crossed_axes, depth_axes, rotate_parts, swap_strips


def panels(compiler, root, target):
    return compiler.compile(root, exit=target, through="block@panels", text=True).decode()


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_complete_copy_cover(target):
    for entry, shape in ((rotate_parts, (8193,)), (swap_strips, (13, 519))):
        compiler, root = specialize(target, entry, [shape] * 2)
        with compiler:
            assert '"kir.join"' in panels(compiler, root, target)
            assert json.loads(compiler.compile(root, exit=target))["grid"][0] > 1


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_copy_cover_requires_exact_domain_and_disjoint_views(target):
    @I.kernel
    def gap(x: I.In[I.f32, (128,)], y: I.InOut[I.f32, (128,)]):
        y[:63] = x[:63]
        y[64:] = x[64:]

    @I.kernel
    def overlap(x: I.In[I.f32, (128,)], y: I.InOut[I.f32, (128,)]):
        y[:65] = x[:65]
        y[64:] = x[:64]

    for entry in (gap, overlap):
        compiler, root = specialize(target, entry, [(128,)] * 2)
        with compiler:
            assert '"kir.join"' not in panels(compiler, root, target)
    for field, value in (("alias_group", 0), ("strides", [0])):
        compiler, root = specialize(target, rotate_parts, [(8193,)] * 2)
        compiler.configuration["exits"][target]["options"]["arguments"][1][field] = value
        with compiler:
            assert '"kir.join"' not in panels(compiler, root, target)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_collapse_only_common_lexicographic_depth(target):
    for entry, right in ((depth_axes, (4, 8, 256)), (crossed_axes, (8, 4, 256))):
        compiler, root = specialize(target, entry, [(128, 4, 8), right, (128, 256)])
        with compiler:
            ir = panels(compiler, root, target)
            assert ('"kir.reshape"' in ir) == (entry is depth_axes)
            if entry is depth_axes:
                code = json.loads(compiler.compile(root, exit=target))["source"]
                assert ("tl.dot(" if target == "triton" else "ct.mma(") in code


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_delinearized_publications_require_all_digits_and_nonoverlapping_storage(target):
    from author_value_cases import (mixed_radix_rows, mixed_radix_outputs,
                                    mixed_radix_horizontal, colliding_radix)

    def run(kernel, dims, change=None):
        compiler, root = specialize(target, kernel, dims)
        if change:
            field, value = change
            compiler.configuration["exits"][target]["options"]["arguments"][1][field] = value
        with compiler:
            ir = compiler.compile(root, exit=target, through="block@formed", text=True)
            return ir, json.loads(compiler.compile(root, exit=target))["grid"][0]

    shape = (2, 5, 7, 19)
    ir, count = run(mixed_radix_rows, [shape] * 2)
    assert count > 1 and b"axes = array<i64: 0, 1, 2, 3>" in ir
    assert b":19 = scf.for" not in ir
    ir, count = run(mixed_radix_outputs, [(7, 5, 19), (7, 5), (7, 5)])
    assert count > 1 and b"axes = array<i64: 0, 1>" in ir
    ir, _ = run(mixed_radix_horizontal, [(7, 5, 19)] * 2)
    assert b"axes = array<i64: 0, 1>" in ir
    _, count = run(colliding_radix, [(7, 5, 19)] * 2)
    assert count == 1
    for change in (("alias_group", 0), ("strides", [0, 133, 19, 1])):
        ir, count = run(mixed_radix_rows, [shape] * 2, change)
        assert count == 1 and b"axes = array<i64: 0, 1, 2, 3>" not in ir


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_repeated_remainders_have_exact_rectangular_coverage(target):
    from author_value_cases import repeated_remainders, incomplete_remainder
    for kernel in (repeated_remainders, incomplete_remainder):
        cc, root = specialize(target, kernel, [(7, 5, 3, 2), (2, 3, 5, 7)])
        with cc:
            ir = cc.compile(root, exit=target, through="block@formed", text=True)
        assert (b"axes = array<i64: 0, 1, 2, 3>" in ir) == (kernel is repeated_remainders)
