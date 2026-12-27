"""Dependence and execution checks for bounded private matrices."""
import json
import re

import numpy as np
import pytest

import intentdsl as I
from compiler_profiles import specialize, target_options
from examples.linalg.elimination import column_pivots, lu_factor


@I.kernel
def row_correction(a: I.In[I.f32, ("N", "K")], out: I.Out[I.f32, ("N", "K")]):
    n, k = a.dim(0), a.dim(1)
    I.require(k >= n)
    work = I.buffer((n, k), I.f32, init=0.0)
    work[:, :] = a[:, :]
    for p in I.ordered(n):
        for i in I.ordered(p + 1, n):
            gain = work[i, p] - work[p, p]
            work[i, p] = gain
            for j in I.ordered(p + 1, k):
                work[i, j] = work[i, j] + gain * work[p, j]
    out[:, :] = work[:, :]


@I.kernel
def shifted(a: I.In[I.f32, ("N", "N")], out: I.Out[I.f32, ("N", "N")]):
    n = a.dim(0)
    work = I.buffer((n, n), I.f32, init=0.0)
    work[:, :] = a[:, :]
    for p in I.ordered(n):
        for i in I.ordered(p + 1, n):
            gain = work[i, p] - work[p, p]
            work[i, p] = gain
            for j in I.ordered(p + 1, n):
                work[i, j] = work[i, j - 1] + gain * work[p, j]
    out[:, :] = work[:, :]


@pytest.mark.parametrize("target", ["mojo", "rvv", "bangc"])
@pytest.mark.parametrize("op,dims", [(lu_factor, (65, 65)), (row_correction, (36, 67)),
                                     (shifted, (65, 65))])
def test_disjoint_suffixes_and_fresh_column_dependencies(target, op, dims):
    cc, root = specialize(target, op, [dims, dims])
    with cc:
        if target == "bangc":
            code = json.loads(cc.compile(root, exit=target))["source"]
            assert "GDRAM2NRAM" in code and "NRAM2GDRAM" in code
            assert ("__bang_mul_scalar(" in code) == (op is not shifted)
            if op is not shifted:
                assert ("__bang_add(" if op is row_correction else "__bang_sub(") in code
        else:
            ir = cc.compile(root, exit=target, through="cpu@vectorized", text=True)
            assert b"cpu.owners = 1 " in ir
            if target == "mojo":
                assert ir.count(b"vector.transfer_write") == (2 if op is shifted else 3)
                assert b"arith.mulf" in ir and b"vector<8xf32>" in ir
            else:
                # The RVV host contract delegates the loop to native LLVM.
                assert b"vector.transfer_write" not in ir and b"cpu.buffer_load" in ir


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("op,dims", [(lu_factor, (65, 65)), (row_correction, (36, 67)),
                                     (shifted, (65, 65))])
def test_private_access_survives_target_dialect_replay(target, op, dims):
    cc, root = specialize(target, op, [dims, dims])
    with cc:
        legal = cc.compile(root, exit=target, through=f"{target}@legal", text=True)
        fragments = cc.compile(legal, exit=target, after=f"{target}@legal",
                               through=f"{target}@fragments", text=True)
    panels = re.findall(rb"arith\.mulf [^\n]+ : tensor<(\d+)x(\d+)xf32>", fragments)
    if op is shifted:
        assert not panels
    else:
        # The first column contains a scalar publication. Size packets
        # for the maximum reachable suffix, with target-dependent rows.
        lanes = 1 << (dims[1] - 2).bit_length()
        assert any(int(r) > 1 and int(c) == lanes for r, c in panels)


@pytest.mark.parametrize("op,dims,registers,group", [
    (lu_factor, (65, 65), 65536, (4, 64)),
    (lu_factor, (65, 65), 2048, (2, 64)),
    (lu_factor, (96, 96), 65536, (2, 128)),
    (row_correction, (36, 67), 65536, (2, 128)),
    (shifted, (65, 65), 65536, None),
])
def test_private_sweep_uses_the_direct_state_limit(op, dims, registers, group):
    cc, root = specialize("cutile", op, [dims, dims])
    options = dict(sm=120, calibration="sm120", registers=registers)
    with cc, cc.derive({"exits": {"cutile": {"options": options}}}) as device:
        ir = device.compile(root, exit="cutile", through="cutile@fragments", text=True)
    panels = re.findall(rb"arith\.mulf [^\n]+ : tensor<(\d+)x(\d+)xf32>", ir)
    assert [(int(r), int(c)) for r, c in panels] == ([group] if group else [])


@pytest.mark.parametrize("target", ["mojo", "rvv", "bangc"])
def test_independent_columns_keep_their_full_owner_domain(target):
    cc, root = specialize(target, column_pivots, [(65, 65), (65,), (65,)])
    with cc:
        if target == "bangc":
            assert json.loads(cc.compile(root, exit=target))["grid"] == [65, 1, 1]
        else:
            ir = cc.compile(root, exit=target, through="cpu@vectorized", text=True)
            assert b"cpu.owners = 65 " in ir and b"iter_args" in ir


@pytest.mark.parametrize("target", ["mojo", "bangc"])
def test_private_publication_requires_a_contiguous_view(target):
    opts = target_options(target)
    opts["arguments"] = [
        dict(shape=[65, 65], strides=[pitch, 1], alias_group=i)
        for i, pitch in enumerate([65, 68])
    ]
    with I.Compiler(configuration={"exits": {target: {"options": opts}}}) as cc:
        root = I.canonical_ir(lu_factor)
        if target == "bangc":
            code = json.loads(cc.compile(root, exit=target))["source"]
            assert "GDRAM2NRAM" in code and "NRAM2GDRAM" not in code
        else:
            ir = cc.compile(root, exit=target, through="cpu@vectorized", text=True)
            assert ir.count(b"vector.transfer_write") == 2
            assert any(b"memref.store" in line and b", %arg1[" in line for line in ir.splitlines())


def test_native_suffix_and_shifted_dependency(native_arrays):
    for op, dims in ((row_correction, (36, 67)), (shifted, (65, 65))):
        x = np.random.default_rng(304).uniform(-0.01, 0.01, size=dims).astype(np.float32)
        ref = x.copy()
        for p in range(len(ref)):
            tail = ref[p+1:]
            tail[:, p] -= ref[p, p]
            for j in range(p+1, ref.shape[1]):
                prior = tail[:, j-1] if op is shifted else tail[:, j]
                tail[:, j] = prior + tail[:, p] * ref[p, j]
        np.testing.assert_allclose(native_arrays(op, x), ref, rtol=2e-5, atol=2e-6)


def test_native_select_preserves_first_winner_and_invalid_comparisons(native_arrays):
    x = np.ones((65, 65), dtype=np.float32)
    x[0, 0], x[1, 0] = np.nan, -np.inf
    x[2, 1], x[3, 1], x[64, 1] = np.nan, -3.0, -3.0
    x[2, 2], x[3, 2] = -0.0, 0.0
    x[62, 63], x[64, 63] = -10.0, -2.0
    values, indices = native_arrays(column_pivots, x)
    winners = np.arange(65, dtype=np.int64)
    winners[[1, 63]] = [3, 64]
    expected = x[winners, np.arange(65)]
    np.testing.assert_array_equal(indices, winners)
    np.testing.assert_array_equal(values, expected)
    np.testing.assert_array_equal(np.signbit(values[2:]), np.signbit(expected[2:]))


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_binary64_state_is_bounded_and_preserves_precision(backend):
    from author_value_cases import binary64_update
    cc, ir = specialize(backend, binary64_update, [(32, 32)] * 2)
    with cc:
        payload = json.loads(cc.compile(ir, exit=backend))
    scratch = payload["owner_scratch"]
    assert scratch["dtype"] == "f64"
    assert 1024 <= scratch["shape"][0] <= 2 * 1024
    assert "float64" in payload["source"]
    # Scalar captures also use one-lane integer collectives. Inspect the
    # typed reduction, not the target spelling shared by those transfers.
    cc, ir = specialize(backend, binary64_update, [(32, 32)] * 2)
    strict = ir.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
    def has_double_sum(root):
        text = cc.compile(root, exit=backend, through=backend + "@callable", text=True)
        return any(b'tile_reduce"' in line and b'algebra = "sum"' in line and b'xf64>' in line
                   for line in text.splitlines())
    with cc:
        assert has_double_sum(ir)
        assert not has_double_sum(strict)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_moving_pointwise_snapshot_needs_only_vector_sources(backend):
    from author_value_cases import moving_rectangle, overlapping_rectangle, shifted_rectangle
    for op, shape in ((moving_rectangle, (95, 67)), (overlapping_rectangle, (19, 29)),
                      (shifted_rectangle, (19, 29))):
        cc, ir = specialize(backend, op, [shape])
        with cc:
            payload = json.loads(cc.compile(ir, exit=backend))
        words, = payload["owner_scratch"]["shape"]
        if op is moving_rectangle:
            assert words <= sum(shape)
        else:
            assert words >= shape[0] * shape[1]


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_private_prefix_reductions_do_not_extract_each_lane(backend):
    from author_value_cases import growing_history
    cc, ir = specialize(backend, growing_history, [(127,)] * 2)
    with cc:
        payload = json.loads(cc.compile(ir, exit=backend))
    assert payload["owner_scratch"]["shape"] == [127]
    assert ("tl.sum(" if backend == "triton" else "ct.sum(") in payload["source"]


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_selected_row_updates_drop_the_unconditional_matrix_sweep(backend):
    from author_value_cases import guarded_row_updates
    cc, ir = specialize(backend, guarded_row_updates, [(97, 71)])
    with cc:
        payload = json.loads(cc.compile(ir, exit=backend))
    assert "range(0,97," not in payload["source"]
    assert "if " in payload["source"]


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_sibling_uses_of_old_row_share_one_physical_cell(backend):
    from author_value_cases import row_feedback
    cc, ir = specialize(backend, row_feedback, [(64, 64)] * 2)
    with cc:
        payload = json.loads(cc.compile(ir, exit=backend))
    # One matrix and its pivot vector. No per-row snapshot or extraction tree.
    assert payload["owner_scratch"]["shape"] == [64 * 65]
    assert "ct.extract(" not in payload["source"] and "tl.gather(" not in payload["source"]


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_double_arrays_avoid_per_cell_loop_arguments(backend):
    from author_value_cases import paired_columns
    cc, ir = specialize(backend, paired_columns, [(64, 64)] * 3)
    with cc:
        payload = json.loads(cc.compile(ir, exit=backend))
    assert payload["owner_scratch"]["dtype"] == "f64"
    assert payload["owner_scratch"]["shape"] == [2 * 64 * 64 + 4 * 64]
    assert "range(0,32,16)" in payload["source"]


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_binary64_dot_preserves_accumulator_and_contract(backend):
    from author_value_cases import narrow_product
    cc, ir = specialize(backend, narrow_product, [(64, 64)] * 3)
    with cc:
        entry = cc.compile(ir, exit=backend, through=backend + "@callable", text=True)
        dot, = (x for x in entry.splitlines() if b'tile_dot"' in x)
        assert dot.count(b"tensor<64x64xf64>") == 3
        strict = ir.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
        assert b'tile_dot"' not in cc.compile(
            strict, exit=backend, through=backend + "@callable", text=True)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_expensive_arm_uses_a_vote_without_bypassing_strict_mode(backend):
    from author_value_cases import selected_series, selected_inverse
    for op, n in ((selected_series, 3), (selected_inverse, 2)):
        cc, ir = specialize(backend, op, [(8192,)] * n)
        strict = ir.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
        with cc:
            def source(root):
                return json.loads(cc.compile(root, exit=backend))["source"]
            assert "if " in source(ir)
            assert "if " not in source(strict)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_explicit_project_and_update_uses_one_column_panel(backend):
    from author_value_cases import column_feedback_direct
    cc, ir = specialize(backend, column_feedback_direct, [(128, 35), (128,)])
    with cc:
        payload = json.loads(cc.compile(ir, exit=backend))
        assert payload["owner_scratch"]["shape"] == [128]
        entry = cc.compile(ir, exit=backend, through=backend + "@callable", text=True)
        assert any(b'tile_reduce"' in line and b'tensor<128x32xf32>' in line
                   for line in entry.splitlines())


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_consumer_of_different_column_must_retain_snapshot(backend):
    @I.kernel
    def shifted(a: I.InOut[I.f32, (128, 35)]):
        for j in I.ordered(34):
            old = a[:, j]
            a[:, j] = old * I.f32(2)
            a[:, j + 1] = old + I.sum(old, axis=0, acc=I.f32)

    cc, ir = specialize(backend, shifted, [(128, 35)])
    with cc:
        payload = json.loads(cc.compile(ir, exit=backend))
        assert payload["owner_scratch"]["shape"] == [128]


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_after_final_mutation_crop_streams_but_live_snapshot_stays(backend):
    from author_value_cases import terminal_crop, captured_crop
    for op, m in ((terminal_crop, 256), (captured_crop, 16)):
        cc, ir = specialize(backend, op, [(m, 13), (m // 2, 13)])
        with cc:
            source = json.loads(cc.compile(ir, exit=backend))["source"]
            assert ("ct.extract(" in source or "tl.gather(" in source) == (op is captured_crop)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_input_bounded_private_matrix_can_stream_rows_to_sums(backend):
    from author_value_cases import growing_matrix_dots
    cc, ir = specialize(backend, growing_matrix_dots, [(192, 192), (16,)])
    with cc:
        payload = json.loads(cc.compile(ir, exit=backend))
        assert payload["owner_scratch"]["shape"][0] >= 192 * 192
        # The active induction domain proves these private offsets. The
        # 192 -> 256 physical padding still requires a lane mask.
        owners = cc.compile(ir, exit=backend, through="block@decided", text=True)
        assert b"arith.select" not in owners
        entry = cc.compile(ir, exit=backend, through=backend + "@callable", text=True)
        assert any(b'tile_read"' in x and b"tensor<32x256xf32>" in x and
                   b"tensor<32x256xi1>" in x for x in entry.splitlines())
        assert any(b'tile_reduce"' in x and b"tensor<32x256xf32>" in x for x in entry.splitlines())


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_shrinking_map_saves_only_the_projection(backend):
    from author_value_cases import shrinking_projection, displaced_projection
    cc, ir = specialize(backend, shrinking_projection, [(160, 65), (160,)])
    with cc:
        payload = json.loads(cc.compile(ir, exit=backend))
        assert payload["owner_scratch"] == {"shape": [65], "dtype": "f32"}
    cc, ir = specialize(backend, displaced_projection, [(160, 65)])
    with cc, pytest.raises(I.CompilationError, match="snapshot requires"):
        cc.compile(ir, exit=backend)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_guarded_row_packet_cannot_cross_coefficient_dependence(backend):
    from author_value_cases import guarded_row_coefficients, dependent_row_coefficients
    for kernel in (guarded_row_coefficients, dependent_row_coefficients):
        cc, ir = specialize(backend, kernel, [(64, 129)] * 2)
        with cc:
            entry = cc.compile(ir, exit=backend, through=backend + "@callable", text=True)
            packets = re.findall(rb"arith\.mulf [^\n]+ : tensor<(\d+)x256xf32>", entry)
            assert packets and (max(map(int, packets)) > 1) == (kernel is guarded_row_coefficients)
            if kernel is guarded_row_coefficients:
                # The selected row is in range, even for a tie in the
                # extremum. Do not serialize the guarded copy, either.
                source = json.loads(cc.compile(ir, exit=backend))["source"]
                assert "range(0,129,1)" not in source


@pytest.mark.parametrize("backend,rows", [("triton", 32), ("cutile", 16)])
def test_masked_update_accounts_for_one_old_cell_per_lane(backend, rows):
    from author_value_cases import masked_tail_product
    cc, ir = specialize(backend, masked_tail_product, [(128, 256)])
    with cc:
        source = cc.compile(ir, exit=backend, through=backend + "@callable", text=True)
        tile = f"tensor<{rows}x256xf32>".encode()
        reads = [s for s in source.splitlines() if b'tile_read"' in s and tile in s]
        assert len(reads) == 1
        assert f"tensor<{rows}x256xi1>".encode() in reads[0]


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_cyclic_coordinates_prove_independence_only_with_the_right_residue(backend):
    from author_value_cases import rotating_lanes
    cc, _ = specialize(backend, rotating_lanes, [(32, 32)] * 2)
    with cc:
        for floor in (True, False):
            # The truncating variant aliases the fixed column at round
            # zero. Inspect legality only, never submit it to a device.
            ir = I.canonical_ir(rotating_lanes, use_floor=floor)
            entry = cc.compile(ir, exit=backend, through=backend + "@callable", text=True)
            assert any(b'tile_reduce"' in s and b"tensor<16x32xf32>" in s
                       for s in entry.splitlines()) == floor


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_column_projection_needs_a_common_inactive_prefix(backend):
    from author_value_cases import masked_column_updates
    cc, _ = specialize(backend, masked_column_updates, [(128, 71)])
    with cc:
        for fixed in (False, True):
            ir = I.canonical_ir(masked_column_updates, fixed=fixed)
            payload = json.loads(cc.compile(ir, exit=backend))
            assert payload["owner_scratch"]["shape"] == [128]
            # A marker targeting column zero keeps the entire range live.
            assert ("range(0,71,32)" in payload["source"]) == fixed


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_indexing_a_singleton_dimension_keeps_the_full_history(backend):
    from author_value_cases import singleton_history
    cc, ir = specialize(backend, singleton_history, [(64, 1)] * 2)
    with cc:
        p = json.loads(cc.compile(ir, exit=backend))
        assert p["owner_scratch"]["dtype"] == "f32"
        owner = cc.compile(ir, exit=backend, through="block@decided", text=True)
        assert b"tensor.insert" not in owner and b"tensor.extract" not in owner
        # The input copy may unpack fixed coordinates. The recurrence
        # itself must reduce the vector without a lane-at-a-time loop.
        _, start, body = p["source"].partition("range(0,5,1)")
        assert start and ".sum(" in body
        assert "ct.extract(" not in body and "tl.gather(" not in body and " in range(" not in body


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_private_rectangles_match_all_slice_axes_before_streaming(backend):
    from author_value_cases import streamed_private_rectangles, displaced_private_rectangles
    cc, ir = specialize(backend, streamed_private_rectangles, [(129, 65)] * 2)
    with cc:
        payload = json.loads(cc.compile(ir, exit=backend))
        assert payload["owner_scratch"]["shape"] == [129 * 65]
    cc, ir = specialize(backend, displaced_private_rectangles, [(129, 65)] * 2)
    with cc, pytest.raises(I.CompilationError, match="private read needs a bounded snapshot"):
        cc.compile(ir, exit=backend)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_clipped_prefix_keeps_reverse_feedback_and_strips_only_the_inner_map(backend):
    from author_value_cases import descending_prefix_feedback
    cc, ir = specialize(backend, descending_prefix_feedback, [(67,)] * 2)
    with cc:
        source = json.loads(cc.compile(ir, exit=backend))["source"]
    _, ordered, body = source.partition("range(0,67,1)")
    assert ordered
    lanes = "tl.arange(0,128)" if backend == "triton" else "ct.arange(128,"
    assert any(lanes in line and line.startswith("            ") for line in body.splitlines())


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_selected_suffix_exchange_separates_snapshot_and_row(backend):
    from author_value_cases import private_suffix_exchange
    cc, ir = specialize(backend, private_suffix_exchange, [(65, 73)] * 2)
    with cc:
        payload = json.loads(cc.compile(ir, exit=backend))
    source = payload["source"]
    assert "range(0,65,1)" in source
    assert not re.search(r"range\(0,73,[14]\)", source)
    assert payload["owner_scratch"]["shape"][0] >= 65 * 73 + 73


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_one_strip_uses_a_dynamic_mask_only_for_nonempty_column_sweeps(backend):
    from author_value_cases import streamed_private_rectangles, empty_column_suffix
    for kernel, can_be_empty in ((streamed_private_rectangles, False), (empty_column_suffix, True)):
        cc, ir = specialize(backend, kernel, [(129, 65)] * 2)
        with cc:
            source = json.loads(cc.compile(ir, exit=backend))["source"]
        # Inspect only the first shrinking rectangle, not its neighbors.
        steps = [line for line in source.splitlines() if line.strip().startswith(("for ", "while "))]
        assert steps[2].startswith("        ") and not steps[2].startswith("            ")
        assert steps[3].startswith("            ") == can_be_empty


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_only_private_work_is_guarded_across_select_overrides(backend):
    from author_value_cases import selected_overrides, selected_ratio_loop
    for kernel, shape, count in ((selected_overrides, 8201, 3), (selected_ratio_loop, 8192, 2)):
        cc, ir = specialize(backend, kernel, [(shape,)] * count)
        with cc:
            result = json.loads(cc.compile(ir, exit=backend))["source"]
            assert result.count("    if ") == 1
            prefix, _, branch = result.partition("    if ")
            assert ".load(" in prefix or ".gather(" in prefix
            assert ".load(" not in branch and ".gather(" not in branch
            if kernel is selected_overrides:
                assert branch.count(".pow(") == 7
                assert "^" in prefix and "|" in prefix
            else:
                assert "range(0,32,1)" in branch
            strict = ir.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
            assert "    if " not in json.loads(cc.compile(strict, exit=backend))["source"]


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_ordered_tail_requires_monotone_terms_and_an_unobserved_carry(backend):
    from author_value_cases import ordered_decay, ordered_residual, visible_decay_state, late_growth
    for kernel, trips, guard in ((ordered_decay, 48, True), (ordered_residual, 40, True),
                                 (visible_decay_state, 48, False), (late_growth, 48, False)):
        cc, ir = specialize(backend, kernel, [(4103,)] * 2)
        with cc:
            def source(root):
                return json.loads(cc.compile(root, exit=backend))["source"]
            s = source(ir)
            assert (f"range(16,{trips},1)" in s) == guard
            assert (f"range(0,{trips},1)" in s) != guard
            if guard:
                strict = ir.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
                assert f"range(0,{trips},1)" in source(strict)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_reused_wide_projection_uses_wide_addressable_storage(backend):
    from author_value_cases import wide_projected_update
    cc, ir = specialize(backend, wide_projected_update, [(51, 37), (51,), (51, 37)])
    with cc:
        payload = json.loads(cc.compile(ir, exit=backend))
        assert payload["owner_scratch"] == {"dtype": "f64", "shape": [2 * 51 * 37 + 37]}
        formed = cc.compile(ir, exit=backend, through="block@decided", text=True)
    assert any(b"private_write" in row and b"memref<37xf64>" in row
               for row in formed.splitlines())
