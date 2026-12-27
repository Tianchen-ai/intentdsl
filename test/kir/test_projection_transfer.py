"""Bound arguments must preserve both matrix axes and private tensor effects."""
import json
import re

import numpy as np
import pytest

from compiler_profiles import specialize
from examples.linalg.elimination import lu_factor
from examples.linalg.projections import cross_residual, filter_bank, gram_residual, image_features, row_energy
import intentdsl as I


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("rows,depth", [(128, 64), (131, 67), (96, 32)])
def test_symbolic_reduced_products_preserve_the_law(target, rows, depth):
    table = (rows, depth)
    side = (rows, rows)
    for kernel, shapes in (
        (gram_residual, [table, side, (1,)]),
        (cross_residual, [table, table, side, (1,)]),
        (row_energy, [table, (depth, rows), (rows,)]),
    ):
        compiler, root = specialize(target, kernel, shapes)
        with compiler:
            data = json.loads(compiler.compile(root, exit=target))
            small = target == "triton" and kernel is not row_energy and rows % 32 != 0
            size = 16 if small else 32
            blocks = (rows + size - 1) // size
            count = {gram_residual: blocks * (blocks + 1) // 2,
                     cross_residual: blocks**2, row_energy: blocks}[kernel]
            assert data["pre_stage"]["rows"] == size
            assert data["pre_stage"]["grid"] == [count, blocks if kernel is row_energy else 1, 1]
            code = data["source"]
            if target == "cutile":
                assert "ct.mma(" in code and "ct.load(" in code
            else:
                assert "tl.dot(" in code
            strict = root.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
            fallback = json.loads(compiler.compile(strict, exit=target))
            assert "tl.dot(" not in fallback["source"] and "ct.mma(" not in fallback["source"]


@pytest.mark.parametrize("sms,threads,edge,workers,blocks", [
    (132, 1024, 16, 2, 45),
    (16, 1024, 32, 4, 15),
    (16, 64, 32, 2, 15),
])
def test_masked_projection_considers_wave_and_thread_limits(sms, threads, edge, workers, blocks):
    compiler, root = specialize("triton", gram_residual, [(131, 67), (131, 131), (1,)])
    cfg = {"exits": {"triton": {"options": {"sm_count": sms, "max_threads": threads}}}}
    with compiler, compiler.derive(cfg) as cc:
        stage = json.loads(cc.compile(root, exit="triton"))["pre_stage"]
        assert stage["grid"] == [blocks, 1, 1]
        assert stage["rows"] == edge
        assert stage["native"]["num_warps"] == workers


@pytest.mark.parametrize("target", ["triton", "cutile", "mojo", "rvv", "bangc"])
@pytest.mark.parametrize("side", [64, 65])
def test_private_copy_does_not_expand_into_one_carry_per_element(target, side):
    compiler, root = specialize(target, lu_factor, [(side, side)] * 2)
    with compiler:
        source = json.loads(compiler.compile(root, exit=target))["source"]
        assert len(source) < 40_000
        if target in ("mojo", "rvv", "bangc"):
            assert str(side * side) in source


def test_private_storage_checked_against_actual_budget():
    compiler, root = specialize("rvv", lu_factor, [(129, 129)] * 2)
    with compiler, pytest.raises(I.CompilationError, match="private working set"):
        compiler.compile(root, exit="rvv")


@I.kernel
def decimate(x: I.In[I.f32, ("B", "C", "X")], w: I.In[I.f32, ("F", "C", 3)],
             out: I.Out[I.f32, ("B", "F", "Y")]):
    taps = I.unfold(x, (3,), stride=2, dilation=2, padding=2)
    out[:, :, :] = I.einsum("bctk,fck->bft", taps, w, acc=I.f32)


@I.kernel
def dilated_image(x: I.In[I.f32, ("B", "C", "H", "W")],
                  w: I.In[I.f32, ("F", "C", 3, 2)], bias: I.In[I.f32, ("F",)],
                  out: I.Out[I.f32, ("B", "F", "Y", "X")]):
    patches = I.unfold(x, (3, 2), stride=(2, 3), dilation=(3, 1), padding=(3, 2))
    features = I.einsum("bchwij,fcij->bfhw", patches, w, acc=I.f32)
    out[:, :, :, :] = features + bias[None, :, None, None]


SAMPLED = [
    (decimate, [(2, 7, 257), (17, 7, 3), (2, 17, 129)]),
    (dilated_image, [(2, 7, 13, 19), (17, 7, 3, 2), (17,), (2, 17, 7, 8)]),
]


@pytest.mark.parametrize("target", ["triton", "cutile", "mojo", "rvv", "bangc"])
@pytest.mark.parametrize("kernel,shapes", [
    *SAMPLED,
    (filter_bank, [(2, 7, 257), (17, 7, 5), (2, 17, 257)]),
    (image_features, [(2, 7, 13, 19), (17, 7, 3, 3), (17,), (2, 17, 13, 19)]),
])
def test_window_projection_tail(target, kernel, shapes):
    compiler, root = specialize(target, kernel, shapes)
    with compiler:
        package = json.loads(compiler.compile(root, exit=target))
        assert package["source"]
        assert "owner_scratch" not in package
        if target == "bangc":
            ir = compiler.compile(root, exit=target, through="dsa@supplied", text=True)
            assert b'"dsa.plane_transfer"' in ir and b'"dsa.panel_contract"' in ir
            assert "__bang_conv(" in package["source"]
        elif target in ("mojo", "rvv"):
            ir = compiler.compile(root, exit=target, through="cpu@vectorized", text=True)
            assert b"cpu.window_panel" in ir
            assert ("vfmacc" if target == "rvv" else "fma(") in package["source"]


@pytest.mark.parametrize("op,shapes", SAMPLED)
def test_native_sampled_window_edges(native_arrays, op, shapes):
    rng = np.random.default_rng(723)
    inputs = [rng.uniform(-0.5, 0.5, size=shape).astype(np.float32) for shape in shapes[:-1]]
    x, w, *bias = (a.astype(np.float64) for a in inputs)
    if op is decimate:
        padded = np.pad(x, ((0, 0), (0, 0), (2, 2)))
        taps = np.lib.stride_tricks.sliding_window_view(padded, 5, axis=-1)
        ref = np.einsum("bctk,fck->bft", taps[:, :, ::2, ::2], w)
    else:
        # Neither padding is a multiple of the sampling step. Clipping
        # to coordinate zero would silently shift the first valid tap.
        padded = np.pad(x, ((0, 0), (0, 0), (3, 3), (2, 2)))
        patches = np.lib.stride_tricks.sliding_window_view(padded, (7, 2), axis=(-2, -1))
        ref = np.einsum("bchwij,fcij->bfhw", patches[:, :, ::2, ::3, ::3, :], w)
        ref += bias[0][None, :, None, None]
    output = np.full(shapes[-1], np.nan, np.float32)
    result = native_arrays(op, *inputs, outputs=(output,))
    np.testing.assert_allclose(result, ref, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("target", ["mojo", "rvv"])
def test_last_sample_must_be_protected(target):
    compiler, root = specialize(target, *SAMPLED[0])
    with compiler:
        ir = compiler.compile(root, exit=target, through="cpu@tasked", text=True)
        # The unscaled position and tap counts would both fit. At step
        # two the last logical sample is 258, beyond the 257-element input.
        bad = re.sub(rb"arith\.andi (%\w+), %\w+", rb"arith.andi \1, \1", ir, count=1)
        assert bad != ir
        for checkpoint, eligible in [(ir, True), (bad, False)]:
            result = compiler.compile(checkpoint, exit=target, after="cpu@tasked",
                                      through="cpu@vectorized", text=True)
            assert (b"cpu.window_panel" in result) == eligible


@pytest.mark.parametrize("target", ["triton", "cutile", "mojo", "rvv", "bangc"])
def test_symmetric_reuse_is_a_controlled_implementation_choice(target):
    compiler, root = specialize(target, gram_residual, [(131, 67), (131, 131), (1,)])
    option = {"exits": {target: {"options": {"reuse_symmetric_products": False}}}}
    with compiler, compiler.derive(option) as full:
        if target in ("triton", "cutile"):
            def grid(cc):
                return json.loads(cc.compile(root, exit=target))["pre_stage"]["grid"]
            assert grid(compiler) == ([45, 1, 1] if target == "triton" else [15, 1, 1])
            assert grid(full) == ([81, 1, 1] if target == "triton" else [25, 1, 1])
        else:
            phase = "dsa@supplied" if target == "bangc" else "cpu@vectorized"
            panel = b"dsa.panel_contract" if target == "bangc" else b"cpu.reduced_panel"
            for cc in (compiler, full):
                ir = cc.compile(root, exit=target, through=phase, text=True)
                assert panel in ir
                assert (b".symmetric_product" in ir) == (cc is compiler)
                if target == "bangc":
                    assert ir.count(b'"dsa.participant_sum"') == 1
                    assert json.loads(cc.compile(root, exit=target))["rows"][0]["participant_sum"] == 2


@pytest.mark.parametrize("target", ["mojo", "rvv", "bangc"])
@pytest.mark.parametrize("program,shapes", [
    (cross_residual, [(131, 67), (131, 67), (131, 131), (1,)]),
    (cross_residual, [(131, 67), (73, 67), (131, 73), (1,)]),
    (row_energy, [(131, 67), (67, 73), (131,)]),
])
def test_independent_tables_and_row_folds_share_lowering_but_never_triangles(target, program, shapes):
    compiler, root = specialize(target, program, shapes)
    phase = "dsa@supplied" if target == "bangc" else "cpu@vectorized"
    panel = b"dsa.panel_contract" if target == "bangc" else b"cpu.reduced_panel"
    with compiler:
        ir = compiler.compile(root, exit=target, through=phase, text=True)
        assert panel in ir and b".symmetric_product" not in ir
        if target == "bangc":
            assert (b'"dsa.participant_sum"' in ir) == (program is cross_residual)
        strict = root.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
        assert strict != root
        fallback = compiler.compile(strict, exit=target, through=phase, text=True)
        assert panel not in fallback


def test_private_panel_extent_respects_scratch_and_complete_simd_packets():
    compiler, root = specialize("mojo", row_energy, [(32, 32), (32, 23), (32,)])
    with compiler, compiler.derive({"exits": {"mojo": {"options": {
            "private_stack_bytes": 3400}}}}) as tiny:
        ir = tiny.compile(root, exit="mojo", through="cpu@vectorized", text=True)
        # Narrowing three packets cannot leave a one-and-a-half-packet tail.
        assert b"cpu.reduced_panel = array<i64: 8, 8, 32>" in ir


def test_invalid_partial_destination_is_rejected_at_the_target_boundary():
    compiler, root = specialize("bangc", gram_residual, [(128, 64), (128, 128), (1,)])
    with compiler:
        ir = compiler.compile(root, exit="bangc", through="bangc@callable", text=True)
        assert b"exits/bangc::participant-sum" in ir
        mutated = ir.replace(b"participant_sum = 2 : i64", b"participant_sum = 1 : i64")
        assert mutated != ir
        with pytest.raises(I.CompilationError, match="participant.sum|partial.sum"):
            compiler.compile(mutated, exit="bangc", after="bangc@callable")
        lines = ir.splitlines(keepends=True)
        altered = b"".join(line.replace(b"accumulator_type = f32", b"accumulator_type = f16")
                           if b'"bangc_src.publish_partial"' in line else line for line in lines)
        assert altered != ir
        with pytest.raises(I.CompilationError, match="accumulator"):
            compiler.compile(altered, exit="bangc", after="bangc@callable")


@pytest.mark.parametrize("target", ["mojo", "rvv"])
def test_window_schedule_requires_exact_fill_predicate(target):
    shapes = [(2, 7, 13, 19), (17, 7, 3, 3), (17,), (2, 17, 13, 19)]
    compiler, root = specialize(target, image_features, shapes)
    with compiler:
        checkpoint = compiler.compile(root, exit=target, through="cpu@tasked", text=True)

        def lower(text):
            return compiler.compile(text, exit=target, after="cpu@tasked",
                                    through="cpu@vectorized", text=True)

        assert b"cpu.window_panel" in lower(checkpoint)
        # Excluding coordinate zero is a safe gather but a different algorithm.
        changed = checkpoint.replace(b"arith.cmpi sge,", b"arith.cmpi sgt,", 1)
        assert changed != checkpoint
        assert b"cpu.window_panel" not in lower(changed)


@I.kernel
def tap_pair(x: I.In[I.f32, ("B", "C", "T")], w: I.In[I.f32, ("F", "C", 2)],
             out: I.Out[I.f32, ("B", "F", "P")]):
    out[:, :, :] = I.einsum("bctj,fcj->bft", I.unfold(x, (2,)), w, acc=I.f32)


@pytest.mark.parametrize("target", ["mojo", "rvv", "bangc"])
def test_distinct_valid_window_needs_no_padding_or_bias(target):
    compiler, root = specialize(target, tap_pair, [(3, 5, 60), (11, 5, 2), (3, 11, 59)])
    phase = "dsa@supplied" if target == "bangc" else "cpu@vectorized"
    marker = b"dsa.panel_contract" if target == "bangc" else b"cpu.window_panel"
    with compiler:
        assert marker in compiler.compile(root, exit=target, through=phase, text=True)
        assert compiler.compile(root, exit=target)
