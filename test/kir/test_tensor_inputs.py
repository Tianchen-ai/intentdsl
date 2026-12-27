"""Contracts at the interface between views, scalar values and collective axes."""
import json
import ast
import pytest
import intentdsl as I
from compiler_profiles import specialize


from author_value_cases import (
    lower_suffix, last_suffix,
    augmented_update,
    narrowing_patch, dependent_patch,
    tall_gram_residual,
    row_spread, updated_spread,
    long_window,
    split_depth, split_within, split_crossing, residual_product,
    projected_scale, partial_scale,
    winner_indices, complete_rows, padded_rows,
    column_residuals,
    periodic_projection,
    grouped_residual,
    row_contrast,
    patch_energy,
    shared_slope, swapped_minor,
    row_selection,
    varying_projections,
    private_project_rounds, private_before_update,
    moving_patches, projected_read, scalar_pair, join_values, kept, grouped, grouped_positions,
    guarded_read, gated_projection, neighborhood_product, collapsed_axes, mixed_product,
    row_endpoints, translated_rows, collapsed_maximum, singleton_product,
    row_mean, rank_average, positions, descending, row_update, named_contraction, column_update,
    private_columns, copy_then_update,
    shifted_join, special_literals, real_remainder, projected_update,
    trailing_singletons, packed_publication, repeated_fill,
    global_energy, vector_sum, collapsed_winners, column_winners,
    first_peak, first_trough, distinct_suffix, private_panel, suffix_snapshot, cropped_summary,
    partial_product, gram_activation, squeezed_dot,
    centered_rows, scaled_regions, nested_energies, independent_columns,
    transformed_windows, state_product, staged_slice,
    exclusive_filter, inclusive_filter, regrouped_center,
    nested_extrema,
    windowed_vectors, plane_updates,
    scatter_valid, dense_filter, row_residual,
    joined_state, indexed_panel, reflect_intervals, overlapping_intervals, pivot_snapshot,
    overlapping_columns, sequential_columns,
    rank_updates, masked_rank_updates, previous_row,
    private_row_steps, private_column_dependence,
    moving_square,
    centered_volume, paired_cells,
    private_column_pair, private_tail,
    narrowed_rows,
    segmented_counts, row_totals,
    short_projection,
    shared_column_sum, shared_projection,
    gram_residual, cross_residual, energy_per_row,
    bank_distance,
    repeated_predicate, lower_projection,
    shallow_scores,
    patch_bank,
    trailing_update,
    sliced_trailing_update, shifted_private_copy,
    long_centered_map,
    scalar_deviation, vector_deviation, wide_total, wide_deviation, wide_guarded_sum,
    guarded_shift,
    local_spread,
    paired_projection, repeated_projection,
    shrinking_extreme,
    grouped_residuals,
    column_feedback,
    guarded_residuals,
    short_basis,
    running_correlation,
)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_overlapping_neighborhood_reuses_summary(target):
    compiler, root = specialize(target, local_spread, [(4, 32, 32, 32), (4, 1, 16, 16)])
    with compiler:
        package = json.loads(compiler.compile(root, exit=target))
        strict = root.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
        assert "pre_stage" not in json.loads(compiler.compile(strict, exit=target))
    assert package["pre_stage"]["workspace"]["shape"] == [4, 1024]
    assert package["pre_stage"]["grid"] == [32, 4, 1]
    assert package["source"].count(".sum(") == 2
    if target == "cutile":
        first = package["source"].split("def kernel(")[0]
        assert first.count("ct.load(") == 1
        assert "ct.store(" in first and "ct.gather(" not in first


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_resident_product_lifts_depth_only_summary(target):
    compiler, root = specialize(target, running_correlation, [(32, 32)] * 2)
    with compiler:
        program = json.loads(compiler.compile(root, exit=target))
        strict = root.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
        original = json.loads(compiler.compile(strict, exit=target))
    native = "tl.dot(" if target == "triton" else "ct.mma("
    assert program["source"].count(native) == 1
    assert native not in original["source"]
    assert program["source"].count(".sum(") == 2
    assert "range(0,4,1)" in program["source"]


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_short_multiaxis_projection_pads_only_the_free_axes(target):
    compiler, root = specialize(target, short_basis,
                                [(65539, 3, 8), (6, 3, 8), (6,), (6, 65539)])
    with compiler:
        program = json.loads(compiler.compile(root, exit=target))
        strict = root.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
        fallback = json.loads(compiler.compile(strict, exit=target))
    assert program["grid"] == [257, 1, 1]
    if target == "cutile":
        trip = "ct.static_iter((" + "".join(f"{i}," for i in range(24)) + "))"
    else:
        trip = "range(0,24,1)"
    assert trip in program["source"]
    assert trip not in fallback["source"]


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_only_an_identity_arm_elides_the_store(target):
    from author_value_cases import conditional_row_update
    from compiler_profiles import target_options
    opts = target_options(target)
    opts["arguments"] = [dict(shape=[128, 128], strides=[128, 1], alias_group=0)]
    with I.Compiler(configuration={"exits": {target: {"options": opts}}}) as compiler:
        for keep in (True, False):
            root = I.canonical_ir(conditional_row_update, preserve=keep)
            program = json.loads(compiler.compile(root, exit=target))
            assert ("range(0,128,1)" not in program["source"]) == keep
            assert program["owner_scratch"]["shape"] == [128]


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_register_budget_for_disjoint_feedback(target):
    from author_value_cases import rank_feedback

    c, root = specialize(target, rank_feedback, [(192, 256), (7,)])
    with c:
        p = json.loads(c.compile(root, exit=target))
    assert p["owner_scratch"]["shape"] == [448]
    assert "range(0,192,32)" in p["source"] and "range(0,7,1)" in p["source"]
    if target == "cutile":
        assert p["rows"][0]["native"]["num_worker_warps"] == 8
    else:
        assert p["rows"][0]["native"]["num_warps"] == 16


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_uniform_prefix_bound_and_overlapping_sources(target):
    from author_value_cases import changing_prefix, private_prefix, streamed_update
    square, column = (128, 128), (128,)
    for kernel, dims, count in (
        (changing_prefix, [square, column], 128),
        (private_prefix, [square, column, column], 128),
        (streamed_update, [(128, 64), column], 192),
    ):
        compiler, root = specialize(target, kernel, dims)
        with compiler:
            program = json.loads(compiler.compile(root, exit=target))
        # Store only the reduction result, the live vector, or the two
        # old slices. No case needs a duplicate of the entire matrix.
        assert program["owner_scratch"]["shape"] == [count]
        if kernel is not streamed_update:
            assert ".sum(" in program["source"]
        if kernel is changing_prefix:
            assert "range(0,128,32)" in program["source"]


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_guarded_sweeps_drop_only_immutable_snapshots(target):
    compiler, root = specialize(target, guarded_residuals, [(64, 64)])
    with compiler:
        program = json.loads(compiler.compile(root, exit=target))
    assert "owner_scratch" not in program
    assert program["grid"] == [1, 1, 1]
    assert program["source"].count(".sum(") >= 3


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_column_projection_shares_a_single_matrix_panel(target):
    compiler, root = specialize(target, column_feedback, [(128, 35)])
    with compiler:
        program = json.loads(compiler.compile(root, exit=target))
        strict = root.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
        fallback = json.loads(compiler.compile(strict, exit=target))
    assert "owner_scratch" not in program
    source = program["source"]
    assert source.count(".load(") + source.count(".gather(") == 1
    assert "range(0,7,1)" in source and "range(0,35,32)" in source
    assert "range(0,35,32)" not in fallback["source"]


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_channel_parameters_do_not_replicate_shared_statistics(target):
    dims = (3, 24, 8192)
    compiler, root = specialize(target, grouped_residuals, [dims, (24,), dims])
    with compiler:
        program = json.loads(compiler.compile(root, exit=target))
        strict = root.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
        assert "pre_stage" not in json.loads(compiler.compile(strict, exit=target))
    phase = program["pre_stage"]
    parts, groups, _ = phase["grid"]
    assert groups == 9 and parts > 1
    assert phase["workspace"]["shape"] == [18, parts]
    assert program["grid"] == [9, parts, 1]


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_project_disjoint_columns_with_all_rounds_checked(target):
    for definition, packed in ((paired_projection, True), (repeated_projection, False)):
        compiler, root = specialize(target, definition, [(32, 32)] * 2)
        with compiler:
            code = json.loads(compiler.compile(root, exit=target))["source"]
        assert "range(0,7,1)" in code
        assert ("range(0,16,1)" not in code) == packed
        if packed:
            # A full source-to-private copy streams in packed physical
            # order. The publication still uses logical coordinates.
            assert "range(0,1024," in code
            assert code.count("range(0,32,1)") == 1


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("kernel,phases,dtype,adds", [
    (scalar_deviation, 2, "f32", 4),
    (guarded_shift, 3, "i64", 2),
    (vector_deviation, 2, "f32", 4),
    (wide_total, 1, "i64", 2),
    (wide_deviation, 2, "i64", 4),
    (wide_guarded_sum, 2, "i64", 2),
])
def test_scalar_sink_merges_complete_dependent_sums(target, kernel, phases, dtype, adds):
    from compiler_profiles import target_options
    x = dict(shape=[262144 if kernel is vector_deviation else 134021], strides=[1], alias_group=0)
    y = dict(shape=[], strides=[], alias_group=1, batch_rank=0)
    def bind(out):
        options = dict(target_options(target), arguments=[x, out])
        return I.Compiler(configuration={"exits": {target: {"options": options}}})
    with bind(y) as compiler:
        root = compiler.compile(I.canonical_ir(kernel), exit=target,
                                through="kir@canonical", text=True)
    with bind(dict(shape=[1], strides=[1], alias_group=1, batch_view=y)) as compiler:
        program = json.loads(compiler.compile(root, exit=target, after="kir@canonical"))
        strict = root.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
        assert "kir.strict_numerics" in strict.decode()
        assert "pre_stage" not in json.loads(compiler.compile(strict, exit=target, after="kir@canonical"))
    stage = program["pre_stage"]
    parts, rows, _ = stage["grid"]
    assert rows == 1 and parts > 1
    if target == "cutile":
        code = program["source"]
        if kernel is vector_deviation:
            assert code.count("ct.load(") == 4 and code.count("ct.store(") == 3
            assert "ct.gather(" not in code and "ct.scatter(" not in code
        else:
            assert "ct.gather(" in code
    if phases == 1:
        assert stage["entry"] == "column_partials" and "entries" not in stage
    else:
        assert len(stage["entries"]) == phases
    assert stage["workspace"] == {"shape": [phases, parts], "dtype": dtype}
    assert program["grid"] == [1, 1, 1]
    assert program["source"].count(".sum(") == adds
    if kernel in (wide_total, wide_deviation, wide_guarded_sum):
        assert "float64" in program["source"]


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_merged_rows_feed_dependent_reductions(target):
    compiler, root = specialize(target, long_centered_map, [(3, 7, 83, 67)] * 2)
    with compiler:
        program = json.loads(compiler.compile(root, exit=target))
        strict = root.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
        assert "pre_stage" not in json.loads(compiler.compile(strict, exit=target))
    stage = program["pre_stage"]
    parts, rows, _ = stage["grid"]
    assert rows == 3 and parts > 1
    assert stage["workspace"]["shape"] == [2 * rows, parts]
    assert program["grid"] == [rows, parts, 1]
    assert stage["entries"] == ["column_partials", "column_partials_1"]
    assert program["source"].count(".sum(") == 5


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_panel_offsets_cover_both_axes(target):
    compiler, root = specialize(target, paired_projection, [(32, 32)] * 2)
    edge = target + "@callable"
    with compiler:
        stage = compiler.compile(root, exit=target, through=edge, text=True)
        table = b"projection = array<i64: -2>"
        assert table in stage
        # Treating the table as a row axis would broadcast it a second time.
        invalid = stage.replace(table, b"projection = array<i64: 0>", 1)
        with pytest.raises(I.CompilationError, match="coordinate projection"):
            compiler.compile(invalid, exit=target, after=edge)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_scalar_publication_uses_bounded_dynamic_snapshots(target):
    from author_value_cases import shrinking_square
    from compiler_profiles import target_options
    opts = target_options(target)
    opts["arguments"] = [dict(shape=[32, 32], strides=[32, 1], alias_group=0),
                         dict(shape=[1], strides=[1], alias_group=1,
                              batch_view=dict(shape=[], strides=[], alias_group=1, batch_rank=0))]
    original = I.canonical_ir(shrinking_square)
    raw = dict(opts, arguments=[opts["arguments"][0], opts["arguments"][1]["batch_view"]])
    with I.Compiler(configuration={"exits": {target: {"options": raw}}}) as c:
        root = c.compile(original, exit=target, through="kir@canonical", text=True)
    with I.Compiler(configuration={"exits": {target: {"options": opts}}}) as c:
        program = json.loads(c.compile(root, exit=target, after="kir@canonical"))
    assert program["owner_scratch"]["shape"] == [2048]
    assert len(program["source"]) < 40000


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_dynamic_winner_uses_one_live_fragment(target):
    compiler, root = specialize(target, shrinking_extreme, [(129,), (129,)])
    with compiler:
        result = json.loads(compiler.compile(root, exit=target))
    assert "range(0,129,1)" in result["source"]
    assert ".sum(" in result["source"] and ".max(" in result["source"]
    assert result["owner_scratch"]["shape"] == [2 * 129]


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_same_private_domain_streams_but_shifted_copy_keeps_snapshot(target):
    dims = (96, 97)
    compiler, root = specialize(target, sliced_trailing_update, [dims, dims])
    with compiler:
        data = json.loads(compiler.compile(root, exit=target))
    assert data["owner_scratch"]["shape"] == [96 * 97]
    compiler, root = specialize(target, shifted_private_copy, [(32, 64)] * 2)
    with compiler:
        shifted = json.loads(compiler.compile(root, exit=target))
    assert shifted["owner_scratch"]["shape"][0] > 32 * 64


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_affine_trailing_sweep_requires_independent_rows(target):
    @I.kernel
    def carry_row(x: I.In[I.f32, (96, 97)], y: I.Out[I.f32, (96, 97)]):
        work = I.buffer((96, 97), I.f32, init=0.0)
        work[:, :] = x[:, :]
        for p in I.ordered(96):
            for i in I.ordered(p + 1, 96):
                w = work[i, p] * I.f32(0.125)
                work[i, p] = w
                for j in I.ordered(p + 1, 97):
                    work[i, j] = work[i, j] - w * work[i - 1, j]
        y[:, :] = work[:, :]

    def source(kernel):
        compiler, root = specialize(target, kernel, [(96, 97)] * 2)
        with compiler:
            return json.loads(compiler.compile(root, exit=target))["source"]

    independent, dependent = source(trailing_update), source(carry_row)
    if target == "triton":
        assert ",96,32)" in independent and ",96,32)" not in dependent
    else:
        assert "ct.arange(8," in independent and "ct.arange(8," not in dependent


def test_full_depth_pipeline_with_narrow_output_bank():
    from author_value_cases import projected_features
    shape = (16, 32, 32, 32)
    compiler, root = specialize("triton", projected_features, [shape, (32, 32, 3, 3), (32,), shape])
    with compiler:
        p = json.loads(compiler.compile(root, exit="triton"))
    assert p["grid"] == [128, 1, 1]
    assert "range(0,288,16)" in p["source"]
    assert "input_precision='ieee'" in p["source"] or 'input_precision="ieee"' in p["source"]


def test_full_simt_projection_scales_output_and_depth_together():
    from author_value_cases import projected_square

    compiler, root = specialize("cutile", projected_square,
                                [(1024, 512), (512, 1024), (1024, 1024)])
    with compiler:
        program = json.loads(compiler.compile(root, exit="cutile"))
    assert program["grid"] == [256, 1, 1]
    assert "range(0,512,8)" in program["source"] and "ct.mma(" in program["source"]
    assert program["rows"][0]["native"]["num_worker_warps"] == 4


def test_dense_depth_digits_form_a_matrix_view():
    shapes = [(3, 16, 11, 18), (64, 16, 3, 3), (3, 64, 9, 16)]
    compiler, root = specialize("cutile", patch_bank, shapes)
    with compiler:
        package = json.loads(compiler.compile(root, exit="cutile"))
    assert package["native_views"]["1"] == [64, 144]
    assert "ct.load(" in package["source"] and "ct.mma(" in package["source"]


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_parallel_depth_preserves_epilogue(target):
    compiler, root = specialize(target, shallow_scores,
                                [(32, 2048), (512, 2048), (512,), (32, 512)])
    with compiler:
        package = json.loads(compiler.compile(root, exit=target))
        pre = package["pre_stage"]
        groups, parts, _ = pre["grid"]
        assert groups == package["grid"][0] and parts > 1
        assert pre["workspace"]["shape"] == [parts, 32 * 512]
        assert package["source"].index(".sum(") < package["source"].index(".abs(")
        strict = root.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
        assert "pre_stage" not in json.loads(compiler.compile(strict, exit=target))


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("definition,shapes,grid", [
    (gram_residual, [(128, 64), (128, 128), (1,)], [10, 1, 1]),
    (cross_residual, [(128, 64), (128, 64), (128, 128), (1,)], [16, 1, 1]),
    (energy_per_row, [(128, 64), (64, 256), (128,)], [4, 8, 1]),
])
def test_product_epilogue_fold(target, definition, shapes, grid):
    compiler, root = specialize(target, definition, shapes)
    with compiler:
        package = json.loads(compiler.compile(root, exit=target))
        assert package["pre_stage"]["grid"] == grid
        assert ("tl.dot(" if target == "triton" else "ct.mma(") in package["source"]
        strict = root.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
        ordinary = json.loads(compiler.compile(strict, exit=target))
        assert ("tl.dot(" if target == "triton" else "ct.mma(") not in ordinary["source"]


@I.kernel
def linear_position(rows: I.In[I.i64, (8192,)], cols: I.In[I.i64, (8192,)],
                    positions: I.Out[I.i64, (8192,)]):
    positions[:] = rows[:] * I.i64(4294967297) + cols[:] - I.i64(1)


def test_extremum_arity_disambiguates_broadcast_and_reduction():
    @I.kernel
    def clip_rows(x: I.In[I.f32, (8, 16)], y: I.Out[I.f32, (8,)]):
        clipped = I.min(I.max(x[:, :], I.f32(0.0)), I.f32(1.0))
        y[:] = I.max(clipped, axis=1)

    ir = I.canonical_ir(clip_rows).decode()
    assert "maximum" in ir and "minimum" in ir and "kir.reduce" in ir

    @I.kernel
    def ambiguous(x: I.In[I.i32, (8,)], y: I.Out[I.i32, (8,)]):
        y[:] = I.min(x[:], 0)

    with pytest.raises(ValueError, match="axis="):
        I.canonical_ir(ambiguous)


def test_reshape_preserves_volume():
    @I.kernel
    def shorter(x: I.In[I.f32, (8,)], y: I.Out[I.f32, (2,)]):
        y[:] = I.reshape(x[:], (2,))

    @I.kernel
    def longer(x: I.In[I.f32, (4, 4)], y: I.Out[I.f32, (32,)]):
        y[:] = I.reshape(x[:, :], (32,))

    for definition in (shorter, longer):
        with pytest.raises(ValueError, match="reshape must preserve the element count"):
            I.canonical_ir(definition)


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("kernel", [exclusive_filter, inclusive_filter])
def test_stable_filter_scan(target, kernel):
    compiler, root = specialize(target, kernel, [(33799,), (33799,), (3511,)])
    with compiler:
        program = json.loads(compiler.compile(root, exit=target))
    assert program["grid"] == [1, 1, 1]
    assert program["source"].count(".cumsum(") == 1


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("program", [dense_filter, repeated_predicate])
def test_distributed_filter_carry(target, program):
    compiler, root = specialize(target, program, [(131072,), (131072,), (65536,)])
    with compiler:
        program = json.loads(compiler.compile(root, exit=target))
    _, strips, _ = program["grid"]
    assert strips >= 4
    if target == "cutile":
        # The carry is scalar, but each point retains the scan and its
        # predicated indexed publication. Charge both to the worker.
        assert 131072 // strips * 12 <= 65536 // 2
    partials = program["pre_stage"]
    assert partials["grid"] == [strips, 1, 1]
    assert partials["workspace"] == {"shape": [1, strips], "dtype": "i32"}
    assert program["source"].count(".cumsum(") == 1


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_wide_independent_row_reductions_have_a_large_team_option(target):
    @I.kernel
    def panel_error(a: I.In[I.f32, (256, 256)], b: I.InOut[I.f32, (256, 256)]):
        for k in I.ordered(256):
            for j in I.parallel(256):
                if j > k:
                    b[j, k] = a[j, k] - I.sum(b[j, :] * b[k, :], axis=0)

    c, root = specialize(target, panel_error, [(256, 256)] * 2)
    with c:
        rows = json.loads(c.compile(root, exit=target))["rows"]
    if target == "cutile":
        assert [r["native"]["num_worker_warps"] for r in rows] == [8, 4]
    else:
        assert rows[0]["native"]["num_warps"] == 16
        assert {r["native"]["num_warps"] for r in rows} >= {4, 8, 16}


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_guarded_projection_syntax(target):
    compiler, root = specialize(target, lower_projection, [(32, 32)] * 2)
    with compiler:
        program = json.loads(compiler.compile(root, exit=target))
    ast.parse(program["source"])


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_filter_requires_matching_ranks(target):
    @I.kernel
    def reverse(x: I.In[I.f32, (23,)], keep: I.In[I.bool, (23,)],
                out: I.Out[I.f32, (17,)]):
        valid = keep[:]
        k = I.cumsum(I.cast(valid, I.i32), axis=0, inclusive=False, reverse=True)
        I.scatter_unique(out, I.cast(k, I.index), x[:], valid=valid)

    @I.kernel
    def subset(x: I.In[I.f32, (23,)], keep: I.In[I.bool, (23,)],
               out: I.Out[I.f32, (17,)]):
        valid = keep[:]
        k = I.cumsum(I.cast(valid, I.i32), axis=0, inclusive=False)
        I.scatter_unique(out, I.cast(k, I.index), x[:], valid=valid & (x[:] > 0.0))

    for kernel in (reverse, subset):
        compiler, root = specialize(target, kernel, [(23,), (23,), (17,)])
        with compiler:
            block = compiler.compile(root, exit=target, through="block@formed", text=True)
        assert b"kir.disjoint_write" not in block


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_partial_broadcast_fold_after_reshape(target):
    compiler, root = specialize(target, regrouped_center, [(4, 6, 5, 67)] * 2)
    with compiler:
        program = json.loads(compiler.compile(root, exit=target))
    assert program["grid"][0] <= 4 * 6
    assert ".sum(" in program["source"]


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_nested_extrema_keep_outer_publication(target):
    compiler, root = specialize(target, nested_extrema, [(37, 71), (37, 71), (1,)])
    with compiler:
        ir = compiler.compile(root, exit=target, through="block@decided", text=True)
        assert ir.count(b"block.ordinal_key") >= 2
        package = json.loads(compiler.compile(root, exit=target))
        assert package["source"].count(".max(") >= 2
        strict = root.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
        strict = compiler.compile(strict, exit=target, through="block@decided", text=True)
        assert b"block.ordinal_key" not in strict


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_projected_windows_and_plane_updates(target):
    compiler, ir = specialize(target, windowed_vectors, [(5, 13), (5, 9)])
    assert b"kir.tensor_gather" in ir
    with compiler:
        assert compiler.compile(ir, exit=target)
    compiler, ir = specialize(target, plane_updates, [(23, 65), (23, 2, 65)])
    with compiler:
        block = compiler.compile(ir, exit=target, through="block@formed", text=True)
        assert b"axes = array<i64: 0, 2>" in block
        assert compiler.compile(ir, exit=target)


def test_value_reductions_infer_only_an_unambiguous_domain():
    @I.kernel
    def global_norm(x: I.In[I.f32, (4, 3)], y: I.Out[I.f32, ()]):
        y[()] = I.sum(I.abs(x[:, :]))

    @I.kernel
    def global_peak(x: I.In[I.f32, (4, 3, 2)], y: I.Out[I.f32, ()]):
        y[()] = I.max(x[:, :, :])

    assert I.canonical_ir(global_norm).count(b'"kir.reduce"') == 2
    assert I.canonical_ir(global_peak).count(b'"kir.reduce"') == 3

    @I.kernel
    def unresolved(x: I.In[I.f32, (4, 3)], y: I.Out[I.f32, ()]):
        y[()] = I.abs(I.sum(x[:, :]))

    @I.kernel
    def ambiguous(x: I.In[I.f32, (4, 3)], y: I.Out[I.f32, (4,)]):
        y[:] = I.sum(x[:, :])

    @I.kernel
    def missing_domain(x: I.In[I.f32, (17,)], y: I.Out[I.f32, (17,)]):
        y[:] = I.cumsum(x[:])

    for kernel in (ambiguous, unresolved, missing_domain):
        with pytest.raises(ValueError, match="requires an explicit axis"):
            I.canonical_ir(kernel)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_independent_scatter_uses_the_ticket_domain(target):
    compiler, ir = specialize(target, scatter_valid, [(805,)] * 3 + [(321,)])
    with compiler:
        block = compiler.compile(ir, exit=target, through="block@formed", text=True)
        assert b"kir.disjoint_write" in block and b"scf.for" not in block
        data = json.loads(compiler.compile(ir, exit=target))
        width = data["rows"][0]["rows"]
        assert data["grid"][0] == (805 + width - 1) // width
        assert ("tl.store(" if target == "triton" else "ct.scatter(") in data["source"]


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_bounded_aggregate_workspace(target):
    compiler, root = specialize(target, joined_state, [(65, 512), (65,), (65,)])
    with compiler:
        data = json.loads(compiler.compile(root, exit=target))
    assert data["owner_scratch"] == {"shape": [65 * 513], "dtype": "f32"}
    assert data["grid"] == [1, 1, 1]


def test_snapshot_read_then_write_and_next_iteration_are_ordered():
    compiler, root = specialize("triton", suffix_snapshot, [(129,), (130,)])
    with compiler:
        source = json.loads(compiler.compile(root, exit="triton"))["source"]
    before, after = source.split("tl.store(v0+", 1)
    assert before.rfind("tl.debug_barrier()") > before.index("tl.load(")
    assert "tl.debug_barrier()" in after
    compiler, root = specialize("triton", exclusive_filter, [(33799,), (33799,), (3511,)])
    with compiler:
        pure = json.loads(compiler.compile(root, exit="triton"))["source"]
    assert "tl.debug_barrier()" not in pure


def test_multiple_consumers_of_short_accumulation():
    from compiler_profiles import target_options

    @I.kernel
    def residual(x: I.In[I.f32, (32, 2048)], y: I.Out[I.f32, (32, 2048)]):
        values = x[:, :]
        base = I.sum(values, axis=1, keepdims=True, acc=I.f32)
        diff = values - base
        energy = I.sum(diff * diff, axis=1, keepdims=True, acc=I.f32)
        y[:, :] = diff * I.rsqrt(energy + I.f32(1.0))

    opts = target_options("triton")
    opts["arguments"] = [dict(shape=[32, 2048], strides=[2048, 1], alias_group=i)
                         for i in range(2)]
    choice = {"levels/execution/block::ordered-owners": {"candidate": "tokens-1024"}}
    cfg = {"exits": {"triton": {"options": opts}}, "nodes": {"block": {"decisions": choice}}}
    with I.Compiler(configuration=cfg) as compiler:
        data = json.loads(compiler.compile(I.canonical_ir(residual), exit="triton"))
    # One local expansion for the shared sum. The final sum still has
    # one user and requires neither specialization nor another launch.
    assert data["source"].count("tl.static_range(") == 1
    assert data["source"].count("tl.sum(") == 2
    assert "pre_stage" not in data


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("kernel, shapes", [
    (shared_column_sum, [(11, 128, 128), (11, 128, 128), (11, 128)]),
    (shared_projection, [(15, 128), (256, 128), (15, 256)]),
])
def test_stage_repeated_row_producers(target, kernel, shapes):
    compiler, root = specialize(target, kernel, shapes)
    with compiler:
        data = json.loads(compiler.compile(root, exit=target))
        stage = data["pre_stage"]
        m, n = shapes[-1]
        assert stage["workspace"] == {"shape": [m, n], "dtype": "f32"}
        assert stage["grid"] == [n // stage["width"], m, 1]
        assert stage["rows"] == 128 and data["grid"] == [m, 1, 1]
        first, final = data["source"].split("def kernel(")
        assert first.count(".sum(") == 1
        assert " in range(" not in final
        strict = root.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
        assert "pre_stage" not in json.loads(compiler.compile(strict, exit=target))


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_compact_reduction_projection(target):
    compiler, root = specialize(target, short_projection, [(512, 9)])
    with compiler:
        data = json.loads(compiler.compile(root, exit=target))
    # The complete column sum feeds the update directly. The short
    # columns used to require nine intermediate words.
    assert "owner_scratch" not in data
    assert data["source"].count(".load(") + data["source"].count(".gather(") == 1
    assert "range(0,9,16)" in data["source"]
    assert data["source"].count(".sum(") == 1


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_reshaped_integer_collectives(target):
    compiler, root = specialize(target, segmented_counts, [(262144,)] * 2)
    with compiler:
        src = json.loads(compiler.compile(root, exit=target))["source"]
        assert src.count(".cumsum(") == 1 and " in range(" not in src
        for key in [b"inclusive", b"reverse"]:
            changed = root.replace(key + b" = " + (b"true" if key == b"inclusive" else b"false"),
                                   key + b" = " + (b"false" if key == b"inclusive" else b"true"))
            assert changed != root
            assert ".cumsum(" not in json.loads(compiler.compile(changed, exit=target))["source"]
    compiler, root = specialize(target, row_totals, [(262144,), (8192,)])
    with compiler:
        assert ".sum(" in json.loads(compiler.compile(root, exit=target))["source"]


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_strip_after_guard_narrowing(target):
    compiler, root = specialize(target, narrowed_rows, [(67,), (71,)])
    with compiler:
        optimized = json.loads(compiler.compile(root, exit=target))
        assert ".sum(" in optimized["source"]
        strict = root.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
        assert ".sum(" not in json.loads(compiler.compile(strict, exit=target))["source"]


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("program,shape", [(private_column_pair, (67, 13)),
                                            (private_tail, (33, 65))])
def test_addressable_private_snapshots(target, program, shape):
    compiler, root = specialize(target, program, [shape] * 2)
    with compiler:
        data = json.loads(compiler.compile(root, exit=target))
    assert data["grid"] == [1, 1, 1]
    words = data["owner_scratch"]["shape"][0]
    if program is private_tail:
        # Both source rows are consumed elementwise on identical slices.
        assert words == shape[0] * shape[1]
    else:
        # The second assignment still needs the first column's old value.
        assert words > shape[0] * shape[1]
    assert len(data["source"]) < 50000


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_rectangular_sums_and_publication(target):
    compiler, root = specialize(target, centered_volume, [(7, 5, 9, 37)] * 2)
    with compiler:
        code = json.loads(compiler.compile(root, exit=target))["source"]
        assert "1665" in code and code.count(".sum(") == 2
        strict = root.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
        ordered = json.loads(compiler.compile(strict, exit=target))["source"]
        assert ".sum(" not in ordered
    compiler, root = specialize(target, paired_cells, [(11, 3, 32, 32)] * 2 + [(11,)])
    with compiler:
        code = json.loads(compiler.compile(root, exit=target))["source"]
        assert "768" in code and code.count(".sum(") == 1


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_bounded_matrix_snapshot(target):
    compiler, root = specialize(target, moving_square, [(19, 11), (11,)])
    with compiler:
        data = json.loads(compiler.compile(root, exit=target))
    assert data["owner_scratch"] == {"shape": [209], "dtype": "f32"}
    assert len(data["source"]) < 30000


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_dynamic_private_slices(target):
    counts = []
    for kernel in (private_row_steps, private_column_dependence):
        compiler, root = specialize(target, kernel, [(33, 65)] * 2)
        with compiler:
            data = json.loads(compiler.compile(root, exit=target))
        assert data["owner_scratch"]["shape"] == [33 * 65]
        wide = "tl.arange(0,128)" if target == "triton" else "ct.arange(128,"
        counts.append(data["source"].count(wide))
    # Both have the same full copy in and out. The updating sweep can
    # use an extra strip only if columns have no mutual dependence.
    assert counts[0] == counts[1] + 1


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_snapshot_precision_and_lifetime(target):
    compiler, root = specialize(target, pivot_snapshot, [(65, 8), (8,)])
    with compiler:
        data = json.loads(compiler.compile(root, exit=target))
    assert data["owner_scratch"] == {"shape": [65], "dtype": "f64"}
    assert data["grid"] == [1, 1, 1]
    assert len(data["abi"]) == 2


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_rectangular_updates(target):
    for kernel, columns in ((rank_updates, 128), (masked_rank_updates, 20)):
        compiler, root = specialize(target, kernel, [(96, columns), (3, 96)])
        with compiler:
            src = json.loads(compiler.compile(root, exit=target))["source"]
        # The 3 ordered steps survive. Inner columns and rows are issued
        # in groups, even when the first participating index changes.
        assert "range(0,3,1)" in src
        assert f"range(0,{columns},1)" not in src and "range(0,96,1)" not in src
    compiler, root = specialize(target, previous_row, [(96, 128)])
    with compiler:
        src = json.loads(compiler.compile(root, exit=target))["source"]
    assert "range(0,96,1)" in src


def test_sweep_worker_team_is_checked_from_the_live_panel():
    key = b"ct_src.carry_workers = 8"
    compiler, root = specialize("cutile", rank_updates, [(96, 128), (3, 96)])
    with compiler:
        stage = compiler.compile(root, exit="cutile", through="cutile@callable", text=True)
        assert key in stage
        data = json.loads(compiler.compile(root, exit="cutile"))
        assert [(r["native"]["occupancy"], r["native"]["num_worker_warps"])
                for r in data["rows"]] == [(1, 8)]
        with pytest.raises(I.CompilationError, match="carry worker count"):
            compiler.compile(stage.replace(key, b"ct_src.carry_workers = 4"),
                             exit="cutile", after="cutile@callable")
    compiler, root = specialize("cutile", masked_rank_updates, [(96, 20), (3, 96)])
    with compiler:
        stage = compiler.compile(root, exit="cutile", through="cutile@callable", text=True)
    assert key not in stage


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_coincident_column_stores(target):
    wide = "tl.arange(0,128)" if target == "triton" else "ct.arange(128,"
    for kernel in (overlapping_columns, sequential_columns):
        compiler, root = specialize(target, kernel, [(65, 7)])
        with compiler:
            source = json.loads(compiler.compile(root, exit=target))["source"]
        assert (wide in source) == (kernel is overlapping_columns)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_proven_disjoint_slices(target):
    for kernel in (reflect_intervals, overlapping_intervals):
        compiler, root = specialize(target, kernel, [(33, 33)])
        with compiler:
            source = json.loads(compiler.compile(root, exit=target))["source"]
        wide = ("tl.arange(0,64)" if target == "triton" else "ct.arange(64,")
        assert (wide in source) == (kernel is reflect_intervals)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_mutable_panel_terminal_snapshot(target):
    compiler, root = specialize(target, indexed_panel, [(32, 16)] * 2)
    with compiler:
        program = json.loads(compiler.compile(root, exit=target))
    assert program["owner_scratch"] == {"shape": [512], "dtype": "f32"}
    assert program["grid"] == [1, 1, 1]
    assert len(program["abi"]) == 2


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_independent_row_terms(target):
    compiler, root = specialize(target, row_residual, [(128, 64), (128,), (1,), (128, 64)])
    with compiler:
        program = json.loads(compiler.compile(root, exit=target))
        pre = program["pre_stage"]
        assert pre["grid"] == [128, 1, 1]
        assert pre["workspace"] == {"shape": [1, 128], "dtype": "f32"}
        producer, final = program["source"].split("def kernel(")
        assert ".max(" in producer and ".sum(" in producer and ".sum(" in final
        assert " in range(" not in final
        strict = root.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
        assert "pre_stage" not in json.loads(compiler.compile(strict, exit=target))


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_equal_domains_do_not_imply_equal_producers(target):
    @I.kernel
    def distinct(x: I.In[I.f32, (11, 128, 128)], z: I.In[I.f32, (11, 128, 128)],
                 out: I.Out[I.f32, (11, 128)]):
        a = I.sum(x[:, :, :], axis=2)
        b = I.sum(z[:, :, :], axis=2)
        out[:, :] = a - I.mean(b, axis=1, keepdims=True)
    compiler, root = specialize(target, distinct, [(11, 128, 128)] * 2 + [(11, 128)])
    with compiler:
        assert "pre_stage" not in json.loads(compiler.compile(root, exit=target))


def test_scalar_views_are_memrefs():
    src = I.canonical_ir(scalar_pair, dimensions={"N": 11}).decode()
    assert "memref<f32, strided<[], offset: ?>>" in src and "memref<i64," in src
    assert 'layout = ""' in src


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("kernel,shapes", [
    (moving_patches, [(2, 3, 15), (2, 3, 7, 3)]),
    (projected_read, [(11, 8), (5, 8), (5, 8)]),
    (guarded_read, [(17,), (19,)]),
    (row_endpoints, [(17, 1027), (17,), (17,)]),
    (translated_rows, [(32, 1024), (32, 1024)]),
    (row_mean, [(7, 129), (7,)]),
    (rank_average, [(3, 5, 4), (1, 5, 1)]),
    (positions, [(19, 65), (19,)]),
    (descending, [(19, 65), (19,)]),
    (row_update, [(96, 96), (96,)]),
    (column_update, [(5, 8), (5, 8)]),
    (shifted_join, [(1025,), (1025,)]),
    (special_literals, [(37,), (37,)]),
    (real_remainder, [(13,), (13,), (13,)]),
    (trailing_singletons, [(2, 3, 7, 13), (2, 3, 1, 1)]),
    (packed_publication, [(3, 9), (3, 9), (3, 2, 9)]),
    (join_values, [(11, 2), (11, 5), (11, 7)]),
    (kept, [(3, 5, 4), (1, 5, 1)]),
    (grouped, [(8192,), (16,), (16,)]),
    (linear_position, [(8192,), (8192,), (8192,)]),
])
def test_gpu_lowering(target, kernel, shapes):
    compiler, root = specialize(target, kernel, shapes)
    with compiler:
        assert compiler.compile(root, exit=target)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_stable_extrema_schedule(target):
    compiler, root = specialize(target, grouped_positions, [(193, 8201), (193,), (193,)])
    with compiler:
        _, report = compiler.compile(root, exit=target, explain=True)
    owners = next(d for d in report["alternatives"] if d["family"].endswith("::ordered-owners"))
    # There are enough independent outputs for a full wave on this machine.
    assert owners["ranked"][0]["independent_blocks"] >= 132


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("kernel,shape", [
    (column_winners, (513, 128)), (collapsed_winners, (32768,)),
])
def test_preserve_stable_selection_collective(target, kernel, shape):
    compiler, root = specialize(target, kernel, [shape, (128,), (128,)])
    with compiler:
        package, report = compiler.compile(root, exit=target, explain=True)
    source = json.loads(package)["source"]
    if target == "cutile" and kernel is collapsed_winners:
        assert source.count("ct.reduce((") == 1
        assert "pick_earlier_max" in source and ".sum(" not in source
    else:
        assert "pick_earlier_max" not in source
        assert ("tl.min(" if target == "triton" else "ct.min(") in source
        assert ("tl.max(" if target == "triton" else "ct.max(") in source
    assert not any(d["structure"].startswith("prefetch") for d in report["decisions"])


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("kernel,shapes", [
    (neighborhood_product, [(2, 5, 8, 16), (32, 5, 3, 3), (32,), (2, 32, 8, 16)]),
    (singleton_product, [(1, 3, 16, 32), (32, 3, 3, 3), (1, 32, 16, 32)]),
    (partial_product, [(1, 3, 9, 11), (65, 3, 3, 3), (65,), (1, 65, 9, 11)]),
    (gram_activation, [(128, 128), (128, 128)]),
    (named_contraction, [(2, 5, 8, 16), (32, 5, 3, 3), (2, 32, 8, 16)]),
    (gated_projection, [(128, 384), (384, 256), (256,), (128, 256)]),
    (collapsed_axes, [(32, 4, 3, 8), (3, 8, 128), (32, 4, 128)]),
    (mixed_product, [(128, 256), (256, 256), (128, 256), (128, 256)]),
])
def test_projected_product(target, kernel, shapes):
    compiler, root = specialize(target, kernel, shapes)
    with compiler:
        package = json.loads(compiler.compile(root, exit=target))
        assert ("tl.dot(" if target == "triton" else "ct.mma(") in package["source"]
        if target == "cutile" and kernel in (named_contraction, singleton_product):
            # Both the mixed-radix kernel coordinates and the power-of-two
            # spatial digits fit bounded integer products.
            assert ">>" in package["source"] and "//" not in package["source"]
        strict = root.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
        decided = compiler.compile(strict, exit=target, through="block@decided", text=True)
        assert b"block.projected_product" not in decided


def test_reduced_product_prepares_requested_operand_only():
    cc, root = specialize("triton", bank_distance, [(256, 320), (288, 320), (1,)])
    with cc:
        program = json.loads(cc.compile(root, exit="triton"))
        strict = root.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
        assert "pre_stage" not in json.loads(cc.compile(strict, exit="triton"))
    stage = program["pre_stage"]
    assert stage["packed_operand"] == 1
    assert stage["workspace"]["shape"] == [321, 288]
    assert stage["grid"] == [72, 1, 1]
    assert len(stage["entries"]) == 2
    assert program["source"].count("tl.dot(") == 1


def test_ieee_pipeline_is_bounded_by_both_operands():
    from compiler_profiles import target_options

    @I.kernel
    def scaled(a: I.In[I.f32, (512, 512)], w: I.In[I.f32, (512, 512)],
               v: I.In[I.f32, (512,)], y: I.Out[I.f32, (512, 512)]):
        y[:, :] = I.matmul(a[:, :], w[:, :], acc=I.f32) * v[None, :]

    matrix = dict(shape=[512, 512], strides=[512, 1])
    args = [dict(item, alias_group=i) for i, item in
            enumerate([matrix, matrix, dict(shape=[512], strides=[1]), matrix])]
    for capacity, count in [(232448, 4), (16384, 2)]:
        opts = dict(target_options("triton"), arguments=args, dynamic_shared_per_block=capacity)
        with I.Compiler(configuration={"exits": {"triton": {"options": opts}}}) as compiler:
            package = json.loads(compiler.compile(I.canonical_ir(scaled), exit="triton"))
        assert "input_precision='ieee'" in package["source"]
        assert {r["native"]["num_stages"] for r in package["rows"]} == {count}


def test_narrow_epilogue_pipeline_respects_shared_storage():
    from compiler_profiles import target_options

    @I.kernel
    def scaled(x: I.In[I.f16, (1024, 1024)], w: I.In[I.f16, (1024, 1024)],
               gain: I.In[I.f16, (1024, 1024)], y: I.Out[I.f16, (1024, 1024)]):
        z = I.matmul(x, w, acc=I.f32)
        y[:, :] = I.cast(z * I.cast(gain[:, :], I.f32), I.f16)

    for available, depth, stages in [(232448, 64, 5), (49152, 32, 2)]:
        options = dict(target_options("triton"), dynamic_shared_per_block=available,
                       arguments=[dict(shape=[1024, 1024], strides=[1024, 1], alias_group=i)
                                  for i in range(4)])
        with I.Compiler(configuration={"exits": {"triton": {"options": options}}}) as compiler:
            package = json.loads(compiler.compile(I.canonical_ir(scaled), exit="triton"))
        assert f"range(0,1024,{depth})" in package["source"]
        assert all(r["native"]["num_stages"] == stages for r in package["rows"])


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_nonlocal_publication_cannot_consume_the_old_row_in_place(target):
    @I.kernel
    def crossed(a: I.InOut[I.f32, (96, 96)], v: I.In[I.f32, (96,)]):
        value = I.contract(a[:, :], v[:], axes=((1,), (0,)), acc=I.f32)
        for i in I.parallel(96):
            a[i, 0] = value[95 - i]
    compiler, root = specialize(target, crossed, [(96, 96), (96,)])
    with compiler, pytest.raises(I.CompilationError, match="InOut read crosses output owner"):
        compiler.compile(root, exit=target)


def test_column_updates_share_their_logical_values():
    compiler, root = specialize("triton", column_update, [(5, 8), (5, 8)])
    with compiler:
        formed = compiler.compile(root, exit="triton", through="block@formed", text=True)
        # The old column can be selected independently for each logical
        # row. No conditional component for every destination register.
        assert formed.count(b"scf.if ") < 5
        assert formed.count(b"arith.select ") < 400


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("kernel,shapes", [
    (private_columns, [(13, 7), (13, 7)]),
    (copy_then_update, [(8, 17)]),
    (projected_update, [(97, 64), (97,)]),
    (repeated_fill, [(7,), (97,)]),
])
def test_indexed_register_state(target, kernel, shapes):
    compiler, root = specialize(target, kernel, shapes)
    with compiler:
        formed = compiler.compile(root, exit=target, through="block@formed", text=True)
        assert b"tensor.insert" in formed and b"tensor.extract" in formed
        package = json.loads(compiler.compile(root, exit=target))
        assert len(package["source"]) < 30000
        assert package["grid"] == [1, 1, 1]


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_snapshot_cannot_cross_an_intervening_mutation(target):
    @I.kernel
    def conflict(a: I.InOut[I.f32, (97, 64)], v: I.In[I.f32, (97,)]):
        old = a[:, :]
        a[:, 0] = I.f32(0)
        p = I.einsum("i,ij->j", v, old)
        a[:, :] = old - v[:, None] * p[None, :]
    compiler, root = specialize(target, conflict, [(97, 64), (97,)])
    with compiler, pytest.raises(I.CompilationError, match="snapshot requires a bound"):
        compiler.compile(root, exit=target)


def test_nonidentity_coordinates_do_not_become_a_slice():
    @I.kernel
    def shifted(x: I.In[I.f32, (13, 7)], out: I.Out[I.f32, (13,)]):
        state = I.buffer((13, 7), I.f32, init=0.0)
        state[:, :] = x[:, :]
        ids = I.indices(I.domain(-1, 12))
        out[:] = state[ids, 0]
    with pytest.raises(ValueError, match="tensor coordinates"):
        I.canonical_ir(shifted)


@pytest.mark.parametrize("plane,message", [(0, "each plane once"), (2, "in-bounds")])
def test_invalid_plane_partition(plane, message):
    @I.kernel
    def overlap(x: I.In[I.f32, (3, 9)], z: I.Out[I.f32, (3, 2, 9)]):
        z[:, 0, :] = x[:, :]
        z[:, plane, :] = x[:, :] + I.f32(1.0)
    compiler, root = specialize("triton", overlap, [(3, 9), (3, 2, 9)])
    with compiler, pytest.raises(I.CompilationError, match=message):
        compiler.compile(root, exit="triton")


def test_host_cast_cannot_read_runtime_data():
    @I.kernel
    def cast(x: I.In[I.f32, (8,)], z: I.Out[I.f32, (8,)]):
        z[:] = I.f32(float(x[0])) + x[:]
    with pytest.raises(ValueError, match="use I.cast"):
        I.canonical_ir(cast)


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("kernel,shapes", [
    (first_peak, [(1 << 20,), (1,), (1,)]),
    (first_trough, [(1 << 17,), (1,)]),
])
def test_split_selection_positions(target, kernel, shapes):
    compiler, root = specialize(target, kernel, shapes)
    with compiler:
        data = json.loads(compiler.compile(root, exit=target))
        first = data["pre_stage"]
        parts = shapes[0][0] // first["rows"]
        assert first["workspace"] == {"shape": [parts, 1], "dtype": "i32"}
        assert parts > 1 and first["grid"] == [1, parts, 1]
        strict = root.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
        assert "pre_stage" not in json.loads(compiler.compile(strict, exit=target))


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_flat_partial_reduction_retains_the_scalar_epilogue(target):
    n = 1 << 20
    compiler, root = specialize(target, global_energy, [(n,), (n,), (1,)])
    with compiler:
        data = json.loads(compiler.compile(root, exit=target))
        first = data["pre_stage"]
        assert first["grid"] == [1, n // first["rows"], 1]
        assert first["workspace"] == {"shape": [first["grid"][1], 1], "dtype": "f32"}
        assert first["grid"][1] > 1 and data["grid"] == [1, 1, 1]
        pre, finish = data["source"].split("def kernel(")
        sqrt = "tl.sqrt_rn(" if target == "triton" else "ct.sqrt("
        assert sqrt not in pre and sqrt in finish
        assert ".sum(" in pre and ".sum(" in finish
        strict = root.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
        assert "pre_stage" not in json.loads(compiler.compile(strict, exit=target))


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("n,split", [(2048, False), (1048576, True), (1048569, False)])
def test_flat_partial_reduction_capacity_and_tails(target, n, split):
    compiler, root = specialize(target, vector_sum, [(n,), (1,)])
    with compiler:
        data = json.loads(compiler.compile(root, exit=target))
        assert ("pre_stage" in data) == split


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_vector_partials_need_separate_storage(target):
    from compiler_profiles import target_options
    for group in (-1, 1):
        opts = target_options(target)
        opts["arguments"] = [
            dict(shape=[1 << 20], strides=[1], alias_group=group),
            dict(shape=[1], strides=[1], alias_group=1),
        ]
        with I.Compiler(configuration={"exits": {target: {"options": opts}}}) as compiler:
            data = json.loads(compiler.compile(I.canonical_ir(vector_sum), exit=target))
            assert "pre_stage" not in data


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("width,blocks", [(256, 35), (512, 20), (1024, 12), (2048, 6)])
def test_projected_grid_rounds_both_axes(target, width, blocks):
    from compiler_profiles import target_options
    import math
    shapes = [(1, 3, 9, 11), (65, 3, 3, 3), (65,), (1, 65, 9, 11)]
    opts = target_options(target)
    opts["arguments"] = [
        dict(shape=list(s), strides=[math.prod(s[i+1:]) for i in range(len(s))], alias_group=j)
        for j, s in enumerate(shapes)
    ]
    config = {"exits": {target: {"options": opts}},
              "nodes": {"block": {"decisions": {"levels/execution/block::ordered-owners": {
                  "candidate": f"owners-{width}"}}}}}
    with I.Compiler(configuration=config) as cc:
        package = json.loads(cc.compile(I.canonical_ir(partial_product), exit=target))
        assert package["grid"] == [blocks, 1, 1]
        assert ("tl.dot(" if target == "triton" else "ct.mma(") in package["source"]


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_vector_contraction_retains_the_horizontal_collective(target):
    compiler, root = specialize(target, squeezed_dot, [(256, 1024), (1024,), (256,)])
    with compiler:
        package = json.loads(compiler.compile(root, exit=target))
        assert ("tl.sum(" if target == "triton" else "ct.sum(") in package["source"]
        strict = root.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
        formed = compiler.compile(strict, exit=target, through="block@formed", text=True)
        assert b"block.lane_sum" not in formed


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("kernel,shapes", [
    (centered_rows, [(23, 1024)] * 2),
    (scaled_regions, [(7, 4, 37)] * 2),
    (nested_energies, [(5, 64, 48), (5, 64)]),
])
def test_hoist_broadcast_fold_over_published_suffix(target, kernel, shapes):
    compiler, root = specialize(target, kernel, shapes)
    with compiler:
        lowered = compiler.compile(root, exit=target, text=True, through="block@decided")
        assert b"axes = array<i64: 0>" in lowered
        assert compiler.compile(root, exit=target)
        strict = root.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
        original = compiler.compile(strict, exit=target, text=True, through="block@decided")
        assert b"axes = array<i64: 0>" not in original


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_columns_with_distinct_inputs_are_not_shared(target):
    compiler, root = specialize(target, independent_columns, [(8, 128)] * 2)
    with compiler:
        lowered = compiler.compile(root, exit=target, text=True, through="block@decided")
        assert b"axes = array<i64: 0, 1>" in lowered


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_private_projection_precedes_its_self_map(target):
    for kernel in (private_project_rounds, private_before_update):
        compiler, root = specialize(target, kernel, [(33, 13)] * 2)
        with compiler:
            formed = compiler.compile(root, exit=target, text=True, through="block@formed")
            assert b"tensor<429xf32>" not in formed
            assert b"memref<429xf32>" in formed
            assert compiler.compile(root, exit=target)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_broadcast_uses_the_live_reduction_length(target):
    compiler, root = specialize(target, varying_projections, [(23, 17)] * 2 + [(18,)])
    with compiler:
        formed = compiler.compile(root, exit=target, text=True, through="block@formed")
        assert b"memref<17xf32>" in formed
        assert formed.count(b"arith.mulf") == 2
        assert compiler.compile(root, exit=target)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_selected_positions_have_disjoint_columns(target):
    compiler, root = specialize(target, row_selection, [(33, 67)] * 2)
    with compiler:
        package = json.loads(compiler.compile(root, exit=target))
        source = package["source"]
        assert "range(0,67,1)" not in source
        lanes = "tl.arange(0,128)" if target == "triton" else "ct.arange(128,"
        assert source.count(lanes) >= 2


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_complete_minor_rows_use_one_aligned_packet(target):
    shape = (5, 7, 96, 128)
    compiler, root = specialize(target, shared_slope, [shape, (7,), shape])
    with compiler:
        package = json.loads(compiler.compile(root, exit=target))
    width = package["rows"][0]["rows"]
    assert 512 < width <= 2048 and (96 * 128) % width == 0
    assert package["grid"][0] * width == 5 * 7 * 96 * 128
    if target == "cutile":
        source = package["source"]
        assert "ct.store(" in source and "ct.load(" in source
        assert "ct.scatter(" not in source
    compiler, root = specialize(target, swapped_minor, [(5, 7, 128, 96), shape])
    with compiler:
        package = json.loads(compiler.compile(root, exit=target))
    assert package["rows"][0]["rows"] <= 512


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_short_grid_prices_the_full_member_domain(target):
    c, root = specialize(target, patch_energy, [(12, 5, 16, 32)] * 2 + [(12,)])
    with c:
        ir = c.compile(root, exit=target, through="block@decided", text=True)
        assert b"block.row_projection = 640 " in ir
        p = json.loads(c.compile(root, exit=target))
    assert p["grid"][0] >= 6


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_price_short_row_loop_dependencies(target):
    c, root = specialize(target, row_contrast, [(3072, 128)] + [(3072,)] * 3)
    with c:
        ir = c.compile(root, exit=target, through="block@decided", text=True)
        p = json.loads(c.compile(root, exit=target))
    assert b"span = 128 " in ir
    if target == "triton":
        assert p["rows"][0]["native"]["num_warps"] == 1


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_centered_group_uses_complete_packets(target):
    shape = (3, 8, 128, 128)
    c, root = specialize(target, grouped_residual, [shape, (8,), shape])
    with c:
        program = json.loads(c.compile(root, exit=target))
    assert len(program["pre_stage"]["entries"]) == 2
    assert program["source"].count(".sum(") == 5
    if target == "cutile":
        assert "ct.gather(" not in program["source"]
        assert program["source"].count("ct.store(") == 3


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_promote_only_a_complete_stationary_exchange(target):
    for kernel in (periodic_projection, paired_projection, repeated_projection):
        c, root = specialize(target, kernel, [(32, 32)] * 2)
        with c:
            program = json.loads(c.compile(root, exit=target))
        code = program["source"]
        promoted = kernel is periodic_projection and target == "triton"
        assert ("tl.gather(" in code) == promoted
        if promoted:
            assert " in range(0,16,1)" in code
            body = code.split(" in range(0,16,1):", 1)[1].split("tl.gather(", 1)[0]
            assert "tl.load(" not in body and "tl.store(" not in body


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_reuse_snapshot_only_inside_its_iteration(target):
    c, root = specialize(target, column_residuals, [(128, 64)])
    with c:
        p = json.loads(c.compile(root, exit=target))
    code = p["source"]
    assert p["grid"] == [1, 1, 1]
    assert code.count(".load(") + code.count(".gather(") == 2
    if target == "cutile":
        assert "ct.bid(" not in code
        c, root = specialize(target, gated_projection,
                             [(128, 384), (384, 256), (256,), (128, 256)])
        with c:
            multiple = json.loads(c.compile(root, exit=target))
        assert multiple["grid"][0] > 1 and "ct.bid(" in multiple["source"]


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_full_rows_need_no_sentinel_merge_or_indexed_tile(target):
    for kernel, args in ((winner_indices, [(1024, 1024), (1024,)]),
                         (complete_rows, [(1048576,), (1024,)]),
                         (padded_rows, [(1047552,), (1024,)])):
        c, root = specialize(target, kernel, args)
        with c:
            source = json.loads(c.compile(root, exit=target))["source"]
        if kernel is winner_indices:
            assert ".sum(" not in source
            if target == "cutile":
                assert "ct.reduce((" in source and "pick_earlier_max" in source
        if target == "cutile":
            if kernel is padded_rows:
                assert "ct.gather(" in source
            else:
                assert "ct.load(" in source and "ct.gather(" not in source


def test_one_horizontal_packet_has_no_next_transfer():
    from compiler_profiles import target_options
    args = [dict(shape=[n], strides=[1], alias_group=i)
            for i, n in enumerate((1048576, 1024))]
    options = dict(target_options("cutile"), arguments=args, allow_tma=True, index_bits=32)
    with I.Compiler(configuration={"exits": {"cutile": {"options": options}}}) as c:
        code = json.loads(c.compile(I.canonical_ir(complete_rows), exit="cutile"))["source"]
    assert "ct.load(" in code and "allow_tma=True" not in code


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_capture_full_coefficient_strip_before_the_panel_loop(target):
    for n, kernel in ((128, projected_scale), (127, partial_scale)):
        c, root = specialize(target, kernel, [(n, 256), (n, 1)])
        with c:
            program = json.loads(c.compile(root, exit=target))
        source = program["source"]
        if target == "cutile":
            assert ("ct.extract(" in source) == (n == 128)
            if n == 128:
                assert source.count("ct.extract(") == 1
                assert source.index("ct.transpose(") < source.index("ct.extract(")


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_rectangular_transfers_of_factored_panels(target):
    for kernel, a, b in ((split_depth, 4, 16), (split_within, 2, 64), (split_crossing, 2, 48)):
        c, root = specialize(target, kernel, [(256, a, b), (a, b, 128), (256, 128)])
        with c:
            code = json.loads(c.compile(root, exit=target))["source"]
        if target == "cutile":
            assert "ct.mma(" in code and "ct.store(" in code
            if kernel is split_crossing:
                assert code.count("ct.gather(") == 2
            else:
                assert code.count("ct.load(") == 2 and "ct.gather(" not in code
        else:
            assert "tl.dot(" in code
    c, root = specialize(target, residual_product, [(256, 1024), (1024, 512)] + [(256, 512)] * 2)
    with c:
        code = json.loads(c.compile(root, exit=target))["source"]
    if target == "cutile":
        assert code.count("ct.load(") == 3 and "ct.gather(" not in code


def test_mixed_radix_product_can_require_a_wider_intermediate():
    from compiler_profiles import profile
    import re
    compiler, root = specialize("cutile", long_window,
                                [(1, 3, 704, 768), (6, 3, 3, 3), (1, 6, 702, 766)])
    with compiler.derive(profile("cutile")) as c:
        code = json.loads(c.compile(root, exit="cutile"))["source"]
        # The spatial digit uses a wide product. Linear offsets, including
        # the lanes in the last partial row, still have 32-bit bounds.
        assert re.search(r"ct\.uint64\)\s*>>", code)
        offsets = [line for line in code.splitlines() if " = (ct.astype" in line and ")*" in line]
        assert offsets and all("ct.int64" not in line for line in offsets)
    with compiler.derive({"exits": {"cutile": {"options": {"index_bits": 64}}}}) as c:
        stage = c.compile(root, exit="cutile", through="cutile@callable", text=True)
        assert b"index_bits = 32" not in stage


def test_share_input_only_across_read_only_rows():
    from compiler_profiles import profile
    shape = (64, 1024)
    for kernel, dest in ((row_spread, shape), (updated_spread, (64,))):
        compiler, root = specialize("cutile", kernel, [shape, dest])
        with compiler.derive(profile("cutile")) as c:
            code = json.loads(c.compile(root, exit="cutile"))["source"]
        assert code.count("ct.load(") == (1 if kernel is row_spread else 2)
        assert "allow_tma=True" not in code
        if kernel is updated_spread:
            assert code.index("ct.load(") < code.index("ct.scatter(") < code.rindex("ct.load(")
            assert "ct.extract(ct.extract(" in code
        compiler, root = specialize("triton", kernel, [shape, dest])
        with compiler:
            data = json.loads(compiler.compile(root, exit="triton"))
        source = data["source"]
        assert data["grid"][0] > 1
        if kernel is updated_spread:
            publication = source.index("tl.store(v0+")
            readback = source.rindex("tl.load(v0+")
            assert "tl.debug_barrier()" in source[publication:readback]
        else:
            assert "tl.debug_barrier()" not in source


def test_producer_residency_tracks_the_long_contraction_grid():
    from compiler_profiles import profile
    c, root = specialize("cutile", tall_gram_residual, [(1024, 256), (1024, 1024), (1,)])
    for units, expected in ((132, 4), (176, 3), (256, 2)):
        conf = profile("cutile")
        conf["exits"]["cutile"]["options"]["sm_count"] = units
        with c.derive(conf) as cc:
            p = json.loads(cc.compile(root, exit="cutile"))
        pre = p["pre_stage"]
        assert pre["grid"] == [528, 1, 1] and p["grid"] == [1, 1, 1]
        assert pre["native"]["occupancy"] == expected
        if expected > 2:
            assert pre["native"]["num_worker_warps"] == 4


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_bound_private_sweeps_only_when_rows_are_independent(target):
    for kernel, n in ((narrowing_patch, 25), (dependent_patch, 26)):
        c, root = specialize(target, kernel, [(n, 25)] * 2)
        with c:
            code = json.loads(c.compile(root, exit=target))["source"]
        assert ("(32,32)" in code) == (kernel is narrowing_patch)
        if kernel is narrowing_patch:
            assert "mask=" in code


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_suffix_width_excludes_the_first_column(target):
    compiler, root = specialize(target, augmented_update, [(161, 257)] * 2)
    with compiler:
        result = json.loads(compiler.compile(root, exit=target))
    assert "(16,256)" in result["source"]
    assert "(16,512)" not in result["source"]


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_ordered_suffix_select_needs_strict_improvement_and_a_free_candidate(target):
    @I.kernel
    def dependent(x: I.In[I.f32, (65, 65)], value: I.Out[I.f32, (65,)],
                  index: I.Out[I.i64, (65,)]):
        for k in I.ordered(65):
            best = x[k, k]
            pos = k
            for i in I.ordered(k + 1, 65):
                v = x[i, k] + best
                better = v < best
                best = I.select(better, v, best)
                pos = I.select(better, i, pos)
            value[k] = best
            index[k] = I.cast(pos, I.i64)

    for entry in (lower_suffix, last_suffix, dependent):
        compiler, root = specialize(target, entry, [(65, 65), (65,), (65,)])
        with compiler:
            source = json.loads(compiler.compile(root, exit=target))["source"]
        # A strict first winner can use the minimum live index. Last-wins
        # ties and candidates which depend on the carry must stay ordered.
        assert (".min(" in source) == (entry is lower_suffix)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_snapshot_the_summary_of_a_cropped_view(target):
    compiler, root = specialize(target, cropped_summary, [(80, 5), (64,), (3, 5)])
    with compiler:
        formed = compiler.compile(root, exit=target, text=True, through="block@formed")
        assert b"tensor<320xf32>" not in formed
        assert compiler.compile(root, exit=target)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_bounded_slice_snapshot_has_a_compact_loop(target):
    compiler, root = specialize(target, suffix_snapshot, [(129,), (130,)])
    with compiler:
        formed = compiler.compile(root, exit=target, text=True, through="block@formed")
        assert b"tensor<129xf32>" in formed
        assert formed.count(b"memref.load") == 1
        assert compiler.compile(root, exit=target)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_output_suffix_projection(target):
    shapes = [(66, 37), (66, 3, 5)] * 2
    compiler, root = specialize(target, distinct_suffix, shapes)
    with compiler:
        assert compiler.compile(root, exit=target)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_explicit_private_storage_keeps_the_original_signature(target):
    compiler, root = specialize(target, staged_slice, [(65, 65), (2, 65)])
    with compiler:
        data = json.loads(compiler.compile(root, exit=target))
    assert len(data["abi"]) == 2 and data["grid"] == [1, 1, 1]
    assert data["owner_scratch"] == {"shape": [65 * 65], "dtype": "f32"}
    assert "pre_stage" not in data
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    artifact = SimpleNamespace(data=data, accepts=lambda shape: True)
    device = torch.device("cpu")
    x, y = torch.randn(65, 65), torch.empty(2, 65)
    values = (x, y)
    if target == "triton":
        pytest.importorskip("triton")
        from intentdsl.runtime.triton.launch.call import Prepared
        def bind():
            return Prepared(artifact, values, (y,), device, 1, 1).flat
    else:
        pytest.importorskip("cuda.tile")
        from intentdsl.runtime.cutile.launch.call import Call
        def bind():
            call = Call(artifact, values, (y,), device, (1, 1))
            return call.args(data["rows"][0], call.values)[:-2]
    first, second = bind(), bind()
    assert first[0] is x and first[1] is y and len(first) == 3
    assert first[-1].shape == (4225,) and first[-1].dtype == torch.float32
    assert first[-1].data_ptr() != second[-1].data_ptr()


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_compact_private_storage_respects_device_capacity(target):
    from compiler_profiles import target_options
    opts = target_options(target)
    opts["arguments"] = [dict(shape=[9], strides=[1], alias_group=i) for i in range(2)]
    with I.Compiler(configuration={"exits": {target: {"options": opts}}}) as compiler:
        root = I.canonical_ir(private_panel, size=256)
        data = json.loads(compiler.compile(root, exit=target))
        assert "8192" in data["source"]
        # A large dynamically indexed state has one backing allocation.
        # It must not build an 8192-way select network for each scalar.
        assert data["owner_scratch"] == {"dtype": "f32", "shape": [8192]}
        assert "ct.extract(" not in data["source"] and "tl.sum(" not in data["source"]
        small = I.canonical_ir(private_panel, size=16)
        compact = json.loads(compiler.compile(small, exit=target))
        assert "owner_scratch" not in compact
        assert ("tl.gather(" if target == "triton" else "ct.extract(") in compact["source"]
        large = I.canonical_ir(private_panel, size=65536)
        with pytest.raises(I.CompilationError, match="exceeds the target capacity"):
            compiler.compile(large, exit=target)


def test_named_axes_are_an_explicit_batched_contraction():
    @I.kernel
    def batched(x: I.In[I.f32, (3, 2, 7)], y: I.In[I.f32, (5, 7, 3)],
                z: I.Out[I.f32, (3, 2, 5)]):
        z[:, :, :] = I.einsum("bmk, nkb -> bmn", x, y)
    @I.kernel
    def explicit(x: I.In[I.f32, (3, 2, 7)], y: I.In[I.f32, (5, 7, 3)],
                 z: I.Out[I.f32, (3, 2, 5)]):
        z[:, :, :] = I.contract(x, y, batch=((0,), (2,)), axes=((2,), (1,)))
    def operation(definition):
        ir = I.canonical_ir(definition).decode()
        return next(line.split(" loc(")[0] for line in ir.splitlines() if "kir.tensor_contract" in line)
    assert operation(batched) == operation(explicit)


@pytest.mark.parametrize("equation,message", [
    ("ij,jk", "explicit"),
    ("ij,jj->i", "distinct"),
    ("ij,jk->i", "shared"),
    ("ij,kl->ijkl", "contraction label"),
    ("ij,jk->ip", "cannot create"),
    ("ijk,jk->i", "one label"),
    ("ij,ik->jk", "conflicting extents"),
])
def test_invalid_named_axes(equation, message):
    @I.kernel
    def invalid(x: I.In[I.f32, (2, 3)], y: I.In[I.f32, (3, 4)], z: I.Out[I.f32, (2, 4)]):
        z[:, :] = I.einsum(equation, x, y)
    with pytest.raises(ValueError, match=message):
        I.canonical_ir(invalid)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_project_windows_from_an_ssa_value(target):
    compiler, root = specialize(target, transformed_windows, [(7, 29), (7, 15)])
    assert b'"kir.tensor_gather"' in root
    with compiler:
        result = compiler.compile(root, exit=target)
        assert result
        # A pure tensor access cannot be reinterpreted as a view read.
        invalid = root.replace(b'"kir.tensor_gather"', b'"kir.gather"')
        with pytest.raises(I.CompilationError, match="memref"):
            compiler.compile(invalid, exit=target)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_terminal_contraction_uses_the_last_local_state(target):
    compiler, root = specialize(target, state_product, [(8, 8)] * 3)
    with compiler:
        assert compiler.compile(root, exit=target)


def test_only_signed_scalar_subscripts_coerce_to_index():
    @I.kernel
    def pick(x: I.In[I.f32, (8,)], i: I.In[I.i32, (1,)], y: I.Out[I.f32, (1,)]):
        y[0] = x[i[0]]

    @I.kernel
    def invalid(x: I.In[I.f32, (8,)], i: I.In[I.f32, (1,)], y: I.Out[I.f32, (1,)]):
        y[0] = x[i[0]]

    assert b'opcode = "cast"' in I.canonical_ir(pick)
    with pytest.raises(ValueError, match="view coordinates require index"):
        I.canonical_ir(invalid)


def test_invalid_axes_and_coordinates():
    @I.kernel
    def bad_window(x: I.In[I.f32, (4, 4)], y: I.Out[I.f32, (4, 4)]):
        y[:, :] = I.unfold(x, (1, 1), axes=(0, -2))
    @I.kernel
    def bad_axes(x: I.In[I.f32, (4, 4)], y: I.Out[I.f32, (4,)]):
        y[:] = I.sum(x, axis=(1, -1))
    @I.kernel
    def bad_fold(x: I.In[I.f32, (4, 4)], y: I.Out[I.f32, (4,)]):
        y[:] = I.cumsum(x, axis=(1, 0))
    @I.kernel
    def bad_index(ix: I.In[I.i32, (8,)], y: I.Out[I.f32, (4,)]):
        y[I.cast(ix, I.index)] = I.f32(1.0)
    @I.kernel
    def stale_read(x: I.InOut[I.f32, (8,)], y: I.Out[I.f32, (8,)]):
        before = x[:]
        x[:] = x[:] * I.f32(2.0)
        pos = I.indices(I.domain(0, 8))
        y[:] = I.gather(before, (pos,), pos < 8, I.f32(0.0))
    @I.kernel
    def mismatched(a: I.In[I.f32, (4, 4)], out: I.Out[I.f32, (4,)]):
        out[:] = I.contract(a, a, axes=((0, 1), (0,)))
    @I.kernel
    def integer_mean(a: I.In[I.i32, (4, 4)], out: I.Out[I.i32, (4,)]):
        out[:] = I.mean(a, axis=1)
    @I.kernel
    def overlapping(a: I.In[I.f32, (4, 4)], out: I.Out[I.f32, (4,)]):
        out[:] = I.contract(a, a, axes=((0,), (-1,)), batch=((0,), (0,)))
    for kernel, match in [(bad_window, "distinct"), (bad_axes, "distinct"),
                           (mismatched, "equal number"), (overlapping, "distinct"),
                           (integer_mean, "floating"),
                           (stale_read, "requires an input view"),
                           (bad_fold, "named value reduction"), (bad_index, "tensor coordinates")]:
        with pytest.raises(ValueError, match=match):
            I.canonical_ir(kernel)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_projected_ordinal_extremum(target):
    compiler, root = specialize(target, collapsed_maximum, [(17459,), (17,)])
    with compiler:
        source = json.loads(compiler.compile(root, exit=target))["source"]
        assert ("tl.max(" if target == "triton" else "ct.max(") in source
        strict = root.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
        block = compiler.compile(strict, exit=target, through="block@decided", text=True)
        assert b"block.ordinal_key" not in block


def test_advanced_indexing_of_full_reads_preserves_view_lifetime():
    from author_value_cases import named_input_gather

    @I.kernel
    def live(x: I.InOut[I.f32, (8,)], y: I.Out[I.f32, (8,)]):
        old = x[:]
        ids = I.indices(I.domain(0, 8))
        y[:] = old[7 - ids]

    @I.kernel
    def stale(x: I.InOut[I.f32, (8,)], y: I.Out[I.f32, (8,)]):
        old = x[:]
        ids = I.indices(I.domain(0, 8))
        x[:] = x[:] * I.f32(2.0)
        y[:] = old[7 - ids]

    @I.kernel
    def partial(x: I.In[I.f32, (9,)], y: I.Out[I.f32, (8,)]):
        old = x[1:]
        ids = I.indices(I.domain(0, 8))
        y[:] = old[7 - ids]

    for op in (named_input_gather, live):
        assert b'"kir.gather"' in I.canonical_ir(op)
    for op in (stale, partial):
        with pytest.raises(ValueError, match="tensor coordinates"):
            I.canonical_ir(op)


def test_indexed_gather_preserves_mask_and_view_lifetime():
    from author_value_cases import projected_view_gather
    root = I.canonical_ir(projected_view_gather)
    assert root.count(b'"kir.gather"') == 2
    assert b'"kir.tensor_gather"' not in root

    @I.kernel
    def stale(x: I.InOut[I.f32, (3, 7)], y: I.Out[I.f32, (7,)]):
        row = x[2, :]
        x[:] = x[:] * I.f32(2.0)
        pos = I.indices(I.domain(0, 7))
        y[:] = I.gather(row, pos, pos >= 0, I.f32(-1))

    @I.kernel
    def cropped(x: I.In[I.f32, (3, 7)], y: I.Out[I.f32, (7,)]):
        pos = I.indices(I.domain(0, 7))
        y[:] = I.gather(x[2, 1:], pos, pos < 6, I.f32(-1))

    for d in (stale, cropped):
        with pytest.raises(ValueError, match="requires an input view"):
            I.canonical_ir(d)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_recombine_only_the_matching_mixed_radix_channel_for_scale(target):
    from author_value_cases import factored_scale, permuted_scale
    shape = (3, 24, 8192)
    for definition in (factored_scale, permuted_scale):
        cc, ir = specialize(target, definition, [shape, (24,), shape])
        with cc:
            payload = json.loads(cc.compile(ir, exit=target))
        assert ("pre_stage" in payload) == (definition is factored_scale)
        if definition is factored_scale:
            assert payload["grid"][0] == 3 * 3 and payload["grid"][1] > 1
