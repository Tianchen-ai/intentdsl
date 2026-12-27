"""Device validation of public authoring constructs, with no timing or tuning."""
import pytest
import intentdsl as I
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
    moving_patches, projected_read, shifted_rows, scalar_pair, join_values, kept, grouped,
    grouped_positions, guarded_read, gated_projection, neighborhood_product,
    collapsed_axes, mixed_product, extremum_payload, row_endpoints, translated_rows,
    collapsed_maximum, singleton_product, row_mean, rank_average, positions,
    descending, row_update, named_contraction, column_update,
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
    scalar_deviation, vector_deviation,
    guarded_shift,
    local_spread,
    paired_projection, repeated_projection,
    shrinking_extreme,
    grouped_residuals,
    column_feedback,
    guarded_residuals,
    short_basis,
    running_correlation,
    row_min_order,
    select_entry,
)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_signed_coordinates_preserve_negative_positions(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.arange(512, device="cuda").float().reshape(16, 32)
    col = torch.arange(-8, 8, device="cuda")
    expected = x[torch.arange(16, device="cuda"), col]
    expected[1] = 0
    y = I.jit(select_entry, backend=target, tuning=False)(x, col)
    assert torch.equal(y, expected)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_stable_row_winner_bits(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.randn((1024, 1024), device="cuda")
    x[0, :] = 0.
    x[0, 0] = -0.
    x[1, :] = float("inf")
    x[2, 13] = x[2, 900] = float("-inf")
    bits = x.view(torch.int32)
    bits[3, 15], bits[3, 800] = 0x7FC00013, -0x003FFFFF
    bits[4, 17], bits[4, 200] = -0x003FFFEE, 0x7FC00015
    actual, position = I.jit(row_min_order, backend=target, tuning=False)(x)
    expected = x.min(dim=1).indices
    assert torch.equal(expected, position)
    assert torch.equal(actual.view(torch.int32), bits.gather(1, expected[:, None])[:, 0])


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_product_of_updated_tables(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    run = I.jit(running_correlation, backend=target, tuning=False)
    for scale in (0., .5):
        x = torch.randn(32, 32, device="cuda") * scale
        a, b = x.cpu(), torch.eye(32)
        for r in range(4):
            for k in range(16):
                p, q = (k + r) % 16, 16 + k
                u, v = a[:, p].clone(), a[:, q].clone()
                lhs, rhs = b[:, p].clone(), b[:, q].clone()
                s = (u * v).sum() / 32
                a[:, p], a[:, q] = u - s * v, v + .25 * u
                b[:, p], b[:, q] = lhs + s * rhs, rhs - s * lhs
        expected = (a * (a.square().sum(0) + .5).rsqrt()) @ b.T
        torch.testing.assert_close(run(x).cpu(), expected, rtol=1.e-5, atol=2.e-6)


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("preserve", [False, True])
def test_column_identity_arm_and_old_anchor(target, preserve):
    from author_value_cases import conditional_row_update
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    a = torch.randn(128, 128, device="cuda") / 32.
    expected = a.cpu()
    for j in range(8):
        anchor = expected[j].clone()
        expected[j, j] += .25
        expected[j + 1:, j] = (expected[j + 1:] * anchor).sum(1)
        if not preserve:
            expected[:j + 1, j] += .25
    I.jit(conditional_row_update, backend=target, tuning=False)(a, preserve=preserve)
    torch.testing.assert_close(a.cpu(), expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_dynamic_rectangle_retains_old_values(target):
    from author_value_cases import shrinking_square
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    a = torch.randint(-8, 9, (32, 32), device="cuda").float()
    expected = sum(a[k:, k].sum() * (0.5 ** k) for k in range(9))
    out = I.jit(shrinking_square, backend=target, tuning=False)(a)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_disjoint_feedback_uses_the_old_vectors(target):
    from author_value_cases import rank_feedback
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    call = I.jit(rank_feedback, backend=target, tuning=False)
    for _ in range(3):
        a = torch.randn(192, 256, device="cuda") / 8.
        scale = torch.randn(7, device="cuda") / 8.
        want = a.clone()
        for step in range(7):
            want -= want[:, step, None] * scale[step] * want[None, step, :]
        call(a, scale)
        torch.testing.assert_close(a, want, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_dynamic_prefix_and_snapshots(target):
    from author_value_cases import changing_prefix, private_prefix, streamed_update

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    a = torch.randn(128, 128, device="cuda") / 32.
    b = torch.randn(128, device="cuda") / 16.
    old, v = a.cpu(), b.cpu()
    I.jit(changing_prefix, backend=target, tuning=False)(a, b)
    for j in range(17):
        old[:, j] = (old[:, :j] * v[:j]).sum(1)
    torch.testing.assert_close(a.cpu(), old)
    expected = torch.zeros_like(v)
    for i in range(128):
        expected[i] = v[i] - (old[i, :i] * expected[:i]).sum()
    y = I.jit(private_prefix, backend=target, tuning=False)(a, b)
    torch.testing.assert_close(y.cpu(), expected)

    x = torch.randn(128, 64, device="cuda") / 16.
    previous = x.cpu()
    for j in range(3):
        v += previous[:, j]
        previous -= previous[:, j, None] * previous[None, j, :]
    I.jit(streamed_update, backend=target, tuning=False)(x, b)
    torch.testing.assert_close(x.cpu(), previous)
    torch.testing.assert_close(b.cpu(), v)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_projected_neighborhood_epilogue(target):
    from author_value_cases import projected_features

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.randn(16, 32, 32, 32, device="cuda") / 16
    w = torch.randn(32, 32, 3, 3, device="cuda") / 16
    b = torch.randn(32, device="cuda") / 16
    y = I.jit(projected_features, backend=target, tuning=False)(x, w, b)
    expected = torch.nn.functional.conv2d(x.double(), w.double(), b.double(), padding=1)
    torch.testing.assert_close(y, expected.float(), atol=2e-6, rtol=3e-6)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_projected_simt_epilogue(target):
    from author_value_cases import projected_square

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.randn(1024, 512, device="cuda") / 32
    w = torch.randn(512, 1024, device="cuda") / 32
    out = I.jit(projected_square, backend=target, tuning=False)(x, w)
    ref = (x.double() @ w.double()).abs().float() + 0.25
    torch.testing.assert_close(out, ref, rtol=3e-6, atol=1e-6)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_narrow_basis_double_tail(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    x, w, b = (torch.randn(*shape, device="cuda") for shape in
               ((65539, 3, 8), (6, 3, 8), (6,)))
    expected = (w[:, None] * x[None, :]).sum((2, 3)) + b[:, None]
    y = I.jit(short_basis, backend=target, tuning=False)(x, w, b)
    torch.testing.assert_close(y, expected, rtol=1.e-5, atol=3.e-6)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_bidirectional_guarded_sweeps(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.randn(64, 64, device="cuda") * .0625
    a = x.cpu()
    for j in range(64):
        a[j, j] = .5 + a[j].square().sum()
        a[j+1:, j] = (a[j+1:] @ a[j]) * .125
        a[:j, j] = (a[:j] @ a[j]) * .25
    I.jit(guarded_residuals, backend=target, tuning=False)(x)
    torch.testing.assert_close(x.cpu(), a, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_column_projection_updates_tail(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    run = I.jit(column_feedback, backend=target, tuning=False)
    for _ in range(2):
        x = torch.randn(128, 35, device="cuda")
        expected = x.clone()
        for step in range(7):
            expected -= expected.square().sum(0) * expected * .001
        run(x)
        torch.testing.assert_close(x, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_grouped_publication_uses_exact_channel(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.randn((3, 24, 8192), device="cuda")
    scale = torch.arange(24, device="cuda").float() / 16
    x += scale[None, :, None]
    g = x.view(3, 3, -1)
    d = g - g.mean(2, keepdim=True)
    expected = (d + d.abs().mean(2, keepdim=True)).view_as(x) * scale[None, :, None]
    actual = I.jit(grouped_residuals, backend=target, tuning=False)(x, scale)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=3e-6)


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("kernel,period", [(paired_projection, 16), (repeated_projection, 15)])
def test_independent_private_columns(target, kernel, period):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.randn(32, 32, device="cuda")
    a = x.cpu()
    for r in range(7):
        for i in range(16):
            p, q = (i + r) % period, 16 + (i + 2 * r) % 16
            u, v = a[:, p].clone(), a[:, q].clone()
            a[:, p] = u - (u * v).sum() / 64 * v
            a[:, q] = v + 0.25 * u
    y = I.jit(kernel, backend=target, tuning=False)(x)
    torch.testing.assert_close(y.cpu(), a, rtol=1e-5, atol=2e-6)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_uneven_preparation_and_fold_tiles(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    run = I.jit(bank_distance, backend=target, tuning=False)
    for _ in range(2):
        x, w = (torch.randn(n, 320, device="cuda") for n in (256, 288))
        expected = (x.cpu() @ w.cpu().T).abs().sum()
        y = run(x, w)
        torch.testing.assert_close(y.cpu()[0], expected, rtol=3.e-6, atol=.001)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_overlapping_neighborhood_keeps_padding(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.randn((4, 32, 32, 32), device="cuda")
    spread = x.square().sum(1, keepdim=True) - x.sum(1, keepdim=True).square() / 32
    expected = torch.nn.functional.avg_pool2d(spread, 3, 2, 1, divisor_override=1)
    y = I.jit(local_spread, backend=target, tuning=False)(x)
    torch.testing.assert_close(y, expected, rtol=2.e-5, atol=2.e-6)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_heterogeneous_summary_carrier(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    run = I.jit(guarded_shift, backend=target, tuning=False)
    x = torch.randint(-3, 2, (134021,), device="cuda").float()
    x[-1] = -23.
    assert torch.equal(run(x), (x - x.min()).sum())
    x[:] = -1.
    x[-1] = float("-inf")
    assert torch.isneginf(run(x))
    x.fill_(float("inf"))
    assert torch.isposinf(run(x))
    # Keep the first NaN payload across an unaligned multi-block tail.
    x.fill_(0.)
    bits = x.view(torch.int32)
    bits[5001], bits[-1] = 0x7fc00003, 0x7fc12001
    assert run(x).view(torch.int32).item() == 0x7fc00003


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_scalar_sink_dependent_sums(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    run = I.jit(scalar_deviation, backend=target, tuning=False)
    complete = I.jit(vector_deviation, backend=target, tuning=False)
    x = torch.randn(262144, device="cuda") * 4 + 6.
    torch.testing.assert_close(complete(x), x.var(correction=0))
    for scale in (0., 3.):
        data = torch.randn(134021, device="cuda") * scale + 17.5
        data[-1] += 101.
        expected = (data - data.mean()).abs().mean()
        torch.testing.assert_close(run(data), expected, rtol=2e-5, atol=4e-6)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_staged_row_expressions(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    run = I.jit(long_centered_map, backend=target, tuning=False)
    axes = (1, 2, 3)
    for _ in range(2):
        x = torch.randn((3, 7, 83, 67), device="cuda")
        delta = x - x.mean(axes, keepdim=True)
        expected = delta / (delta.abs().mean(axes, keepdim=True) + .125)
        torch.testing.assert_close(run(x), expected, rtol=1e-5, atol=2e-6)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_dynamic_trailing_rows(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.randn((96, 97), device="cuda") * .125
    expected = x.clone()
    for pivot in range(96):
        rows = expected[pivot + 1:, :]
        rows[:, pivot] *= .125
        rows[:, pivot + 1:] -= rows[:, pivot, None] * expected[pivot, pivot + 1:]
    for entry in (trailing_update, sliced_trailing_update):
        actual = I.jit(entry, backend=target, tuning=False)(x)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    x = torch.randn((32, 64), device="cuda")
    y = x.clone()
    for _ in range(2):
        y[:, 1:] = y[:, :-1] + 1.
    torch.testing.assert_close(I.jit(shifted_private_copy, backend=target, tuning=False)(x), y)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_patch_bank_addresses(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.randint(-3, 4, (3, 16, 11, 18), device="cuda").float()
    w = torch.randint(-3, 4, (64, 16, 3, 3), device="cuda").float()
    run = I.jit(patch_bank, backend=target, tuning=False)
    for source, weight in [(x, w), (x.transpose(-1, -2).contiguous().transpose(-1, -2),
                                    w.transpose(-1, -2))]:
        actual = run(source, weight)
        torch.testing.assert_close(actual, torch.nn.functional.conv2d(source, weight),
                                   rtol=0, atol=0)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_long_depth_short_output(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.randint(-3, 4, (32, 2048), device="cuda").float()
    bank = torch.randint(-3, 4, (512, 2048), device="cuda").float()
    bias = torch.arange(512, device="cuda").float() - 237
    output = I.jit(shallow_scores, backend=target, tuning=False)(x, bank, bias)
    torch.testing.assert_close(output, (x @ bank.T + bias).abs(), rtol=0, atol=0)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_product_epilogue_fold(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    # Exactly representable arithmetic. An asymmetric residual distinguishes
    # mirrored products from a duplicated half of the final result.
    def data(*shape):
        return torch.randint(-2, 3, shape, device="cuda").float()
    x, w = data(128, 64), data(128, 64)
    b = torch.tril(data(128, 128) + 23)
    v = data(64, 256)
    for kernel, args, expected in [
        (gram_residual, (x, b), (x @ x.T - b).abs().sum().reshape(1)),
        (cross_residual, (x, w, b), (x @ w.T - b).abs().sum().reshape(1)),
        (energy_per_row, (x, v), (x @ v).square().sum(1)),
    ]:
        torch.testing.assert_close(I.jit(kernel, backend=target, tuning=False)(*args),
                                   expected, rtol=0, atol=0)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_compact_reduction_projection(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.randint(-4, 5, (512, 9), device="cuda").float()
    expected = x.clone()
    for _ in range(3):
        expected = expected - expected.mean(0) + 1
    I.jit(short_projection, backend=target, tuning=False)(x)
    torch.testing.assert_close(x, expected, rtol=0, atol=0)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_reshaped_integer_collectives(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.randint(0, 2, (262144,), device="cuda", dtype=torch.bool)
    x[:16] = True
    x[16:32] = False
    result = I.jit(segmented_counts, backend=target, tuning=False)(x)
    expected = x.reshape(-1, 16).cumsum(1, dtype=torch.int32).flatten()
    torch.testing.assert_close(result, expected)
    a = torch.randint(-(2**30), 2**30, (262144,), device="cuda", dtype=torch.int32)
    totals = I.jit(row_totals, backend=target, tuning=False)(a)
    torch.testing.assert_close(totals, a.reshape(-1, 32).sum(1, dtype=torch.int32))


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_strip_after_guard_narrowing(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.arange(-33, 34, dtype=torch.float32, device="cuda")
    x[13] = torch.nan
    expected = torch.stack([x[i:].sum() for i in range(71)])
    values = I.jit(narrowed_rows, backend=target, tuning=False)(x)
    torch.testing.assert_close(values, expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_addressable_private_snapshots(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    for program, shape in ((private_column_pair, (67, 13)), (private_tail, (33, 65))):
        run = I.jit(program, backend=target, tuning=False)
        for offset in (-1, 3):
            x = torch.arange(shape[0] * shape[1], dtype=torch.float32).reshape(shape) + offset
            device = x.cuda()
            if program is private_column_pair:
                for k in range(6):
                    for j in range(k + 1, 13):
                        x[:, k], x[:, j] = x[:, j] + 1, -x[:, k]
            else:
                for k in range(32):
                    x[k + 1:, k + 1:] -= x[k, k + 1:]
            torch.testing.assert_close(run(device).cpu(), x, rtol=0, atol=0)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_rectangular_sums_and_publication(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.randn(7, 5, 9, 37, device="cuda")
    x[1, 4, -1, -1] = torch.nan
    centered = x - x.mean((1, 2, 3), keepdim=True)
    expected = centered * torch.rsqrt(centered.square().sum((1, 2, 3), keepdim=True) + 1)
    volume = I.jit(centered_volume, backend=target, tuning=False)(x)
    torch.testing.assert_close(volume, expected, equal_nan=True)
    a, b = torch.randint(-3, 4, (2, 11, 3, 32, 32), device="cuda").float()
    u, v = (t.reshape(11, 3, 16, 2, 16, 2).sum((3, 5)) for t in (a, b))
    pairs = I.jit(paired_cells, backend=target, tuning=False)(a, b)
    torch.testing.assert_close(pairs, (u * v).sum((1, 2, 3)), rtol=0, atol=0)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_bounded_matrix_snapshot(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.arange(209, dtype=torch.float32).reshape(19, 11)
    device = x.cuda()
    sums = []
    for k in range(11):
        sums.append(x[k:, k:].sum())
        x[k:, k:] += 1
    y = I.jit(moving_square, backend=target, tuning=False)(device)
    torch.testing.assert_close(device.cpu(), x, rtol=0, atol=0)
    torch.testing.assert_close(y[-1].cpu(), torch.stack(sums), rtol=0, atol=0)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_dynamic_private_slices(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.randint(-5, 6, (33, 65)).float()
    expected = x.clone()
    for i in range(1, 33):
        expected[i, i:] += expected[i - 1, i:]
    actual = I.jit(private_row_steps, backend=target, tuning=False)(x.cuda())
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    expected = x.clone()
    for i in range(33):
        expected[i, i:] = x[i, i:].cumsum(0)
    actual = I.jit(private_column_dependence, backend=target, tuning=False)(x.cuda())
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_snapshot_precision_and_lifetime(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    run = I.jit(pivot_snapshot, backend=target, tuning=False)
    for n in (0, 1, 2):
        x = torch.arange(520, device="cuda", dtype=torch.float64).reshape(65, 8)
        x += 1 + (n + 1) * 2.0 ** -29
        projected = (x * x.diag()).sum(0)
        result = run(x)
        torch.testing.assert_close(result[-1], projected, rtol=1e-13, atol=1e-13)
        torch.testing.assert_close(x.diag(), torch.full_like(projected, -17))


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_private_projection_and_snapshot_lifetime(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.sin(torch.arange(429, dtype=torch.float32, device="cuda")).reshape(33, 13)
    expected = x.clone()
    other = x.clone()
    for k in range(4):
        v = expected[:, k].clone()
        v[k] += 0.75
        expected -= 0.01 * v[:, None] * (v[:, None] * expected).sum(0)
        old = other.clone()
        other[k, 3] = -47.0
        other += 0.1 * old
    for kernel, ref in ((private_project_rounds, expected), (private_before_update, other)):
        run = I.jit(kernel, backend=target, tuning=False)
        torch.testing.assert_close(run(x), ref, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_varying_projections_including_empty_tail(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    run = I.jit(varying_projections, backend=target, tuning=False)
    x = torch.cos(torch.arange(391, device="cuda", dtype=torch.float32)).reshape(23, 17)
    expected = x.clone()
    totals = []
    for k in range(18):
        window = expected[k:, k:]
        dots = (window * window).sum(0)
        window -= 0.005 * dots[None, :]
        totals.append((dots + 1).sum())
    got, counts = run(x)
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(counts, torch.stack(totals), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_row_selection_overlaps_and_ties(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    run = I.jit(row_selection, backend=target, tuning=False)
    for shift in (0, 7, 32):
        x = torch.arange(33 * 67).reshape(33, 67).remainder(23).float()
        x[:, :33] = torch.eye(33).roll(shift, 0)
        if shift == 0:
            x[:, 66] = -float("inf")
        if shift == 7:
            x[0, 66] = x[10, 66] = float("nan")
        ref = x.clone()
        for joined in (False, True):
            for k in range(33):
                j = 66 if joined else k
                p = k + int(ref[k:, j].argmax())
                ref[k], ref[p] = ref[p].clone(), ref[k].clone()
        torch.testing.assert_close(run(x.cuda()).cpu(), ref, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_complete_and_transposed_minor_rows(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.randn((5, 7, 96, 128), device="cuda", dtype=torch.float16)
    s = torch.arange(7, device="cuda", dtype=torch.float32) - 2.5
    plain = I.jit(shared_slope, backend=target, tuning=False)
    swap = I.jit(swapped_minor, backend=target, tuning=False)
    torch.testing.assert_close(plain(x, s), (x.float() * s[None, :, None, None]).half(),
                               rtol=0, atol=0)
    torch.testing.assert_close(swap(x.transpose(2, 3).contiguous()), x, rtol=0, atol=0)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_packed_member_trees_with_ragged_last_strip(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    run = I.jit(patch_energy, backend=target, tuning=False)
    x = torch.randn((12, 5, 16, 32), device="cuda")
    y = torch.randn_like(x)
    avg = torch.nn.functional.avg_pool2d
    diff = avg(x, 2) - avg(y, 2)
    torch.testing.assert_close(run(x, y), (diff * diff).sum((1, 2, 3)), rtol=5e-6, atol=1e-6)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_row_contrast_with_clipped_tags(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    run = I.jit(row_contrast, backend=target, tuning=False)
    x = torch.randn((3072, 128), device="cuda")
    tags = torch.arange(3072, device=x.device) % 192 - 32
    values, flags = run(x, tags)
    energy = ((x - x.amax(1, keepdim=True)) ** 2).sum(1)
    sampled = x.gather(1, tags.clamp(0, 127)[:, None]).flatten()
    torch.testing.assert_close(values, energy + sampled, rtol=5e-6, atol=1e-6)
    torch.testing.assert_close(flags, (tags >= 0).float(), rtol=0, atol=0)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_centered_group_complete_packets(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    run = I.jit(grouped_residual, backend=target, tuning=False)
    x = torch.randn(3, 8, 128, 128, device="cuda")
    w = torch.randn(8, device="cuda")
    for shift in (0., 16.):
        y = x + shift
        d = y.reshape(3, 2, -1).double()
        d -= d.mean(2, keepdim=True)
        ref = (d * (d.square().mean(2, keepdim=True) + 0.01).rsqrt()).reshape_as(y)
        torch.testing.assert_close(run(y, w), (ref * w[None, :, None, None]).float(),
                                   rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_periodic_exchange_returns_to_logical_coordinates(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.randn(32, 32, device="cuda") * 0.25
    ref = x.clone()
    k = torch.arange(16, device=x.device)
    for r in range(16):
        p = (k + r) % 16
        q = 16 + (k + 2 * r) % 16
        a, b = ref[:, p], ref[:, q]
        d = (a * b).sum(0) * 0.01
        ref[:, p], ref[:, q] = a - b * d, b + a * 0.125
    actual = I.jit(periodic_projection, backend=target, tuning=False)(x)
    torch.testing.assert_close(actual, ref, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_loop_local_reuse_observes_next_column(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.randn(128, 64, device="cuda")
    ref = x.clone()
    for k in range(6):
        col = ref[:, k].clone()
        u = col * (col.square().sum() + 0.25).rsqrt()
        ref -= u[:, None] * (u[:, None] * ref).sum(0)
    I.jit(column_residuals, backend=target, tuning=False)(x)
    torch.testing.assert_close(x, ref, rtol=2e-5, atol=3e-6)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_winner_indices_and_flat_rows(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.randn((1024, 1024), device="cuda")
    for kernel, rows in ((complete_rows, x), (padded_rows, x[:, :-1].contiguous())):
        result = I.jit(kernel, backend=target, tuning=False)(rows.flatten())
        torch.testing.assert_close(result, rows.exp().mean(dim=1))
    x[0, :] = 0.
    x[0, 0] = -0.
    x[1, :] = float("-inf")
    x[2, 27] = x[2, 902] = float("inf")
    x[3, 21] = x[3, 997] = float("nan")
    result = I.jit(winner_indices, backend=target, tuning=False)(x)
    assert torch.equal(result, x.argmax(dim=1))
    half = torch.randn(128, 256, device="cuda", dtype=torch.float16)
    bits = half.view(torch.int16)
    bits[0, 19] = 0x7e35
    bits[0, 47] = -300
    half[1, :] = 0.
    half[1, 0] = -0.
    half[2, :] = float("-inf")
    half[3, :] = -1.
    bits[3, 9] = 0
    bits[3, 100] = 1
    values, positions = I.jit(collapsed_winners, backend=target, tuning=False)(half.flatten())
    expected = half.float().argmax(1)
    assert torch.equal(positions, expected)
    assert torch.equal(values.view(torch.int16), bits.gather(1, expected[:, None])[:, 0])


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_captured_vectors_keep_the_values_before_an_in_place_update(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    for n, kernel in ((128, projected_scale), (127, partial_scale)):
        a = torch.randn((n, 256), device="cuda") * .5
        b = torch.randn((n, 1), device="cuda")
        expected, rhs = a.clone(), b.clone()
        for k in range(5):
            u = expected[k].clone()
            weight = expected[:, k].clone() * .125
            weight[:k+1] = 0.
            expected[k, k] += 1.
            expected -= weight[:, None] * u[None, :]
            rhs[:, 0] += weight * rhs[k, 0]
        I.jit(kernel, backend=target, tuning=False)(a, b)
        torch.testing.assert_close(a, expected)
        torch.testing.assert_close(b, rhs)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_factored_coordinates_and_residual_tile(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    def samples(*sizes):
        return torch.randint(-4, 4, sizes, device="cuda").half() * .125
    for kernel, a, b in ((split_depth, 4, 16), (split_within, 2, 64), (split_crossing, 2, 48)):
        x = samples(256, a, b)
        w = samples(a, b, 128)
        result = I.jit(kernel, backend=target, tuning=False)(x, w)
        expected = x.flatten(1) @ w.flatten(0, 1)
        torch.testing.assert_close(result, expected, atol=0, rtol=0)
    x, w, bias = samples(256, 1024), samples(1024, 512), samples(256, 512)
    result = I.jit(residual_product, backend=target, tuning=False)(x, w, bias)
    expected = (x.float() @ w.float() + bias.float()).half()
    torch.testing.assert_close(result, expected, atol=0, rtol=0)


def test_window_coordinates_across_a_partial_row():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    pytest.importorskip("cuda.tile")
    x = torch.randint(-3, 4, (1, 3, 704, 768), device="cuda").float() / 8
    w = torch.randint(-3, 4, (6, 3, 3, 3), device="cuda").float() / 8
    expected = torch.nn.functional.conv2d(x, w)
    y = I.jit(long_window, backend="cutile", tuning=False)(x, w)
    torch.testing.assert_close(y, expected, atol=0, rtol=0)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_row_summaries_across_a_write(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.arange(64, device="cuda").float()[:, None] / 32
    x = x + torch.randn((64, 1024), device="cuda")
    centered = x - x.mean(1, keepdim=True)
    spread = centered.abs().mean(1)
    full = I.jit(row_spread, backend=target, tuning=False)(x)
    torch.testing.assert_close(full, centered + spread[:, None])
    run = I.jit(updated_spread, backend=target, tuning=False)
    for _ in range(6):
        data = x.clone()
        _, value = run(data)
        torch.testing.assert_close(data, centered.abs())
        torch.testing.assert_close(value, spread)


def test_resident_gram_partial_with_distinct_side_values():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    pytest.importorskip("cuda.tile")
    x = torch.zeros((1024, 256), device="cuda")
    x[:, ::16] = torch.randint(-1, 2, (1024, 16), device="cuda").float()
    side = torch.tril(torch.ones((1024, 1024), device="cuda")) * 2
    actual = I.jit(tall_gram_residual, backend="cutile", tuning=False)(x, side)
    expected = (x @ x.T - side).abs().sum().reshape(1)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_shrinking_private_rectangles_and_dependent_rows(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    data = torch.randn((25, 25), device="cuda")
    expected = data.clone()
    for k in range(26):
        tile = expected[k:, k:]
        tile -= tile.sum(0, keepdim=True) * .03125
    out = I.jit(narrowing_patch, backend=target, tuning=False)(data)
    torch.testing.assert_close(out, expected, rtol=3e-6, atol=2e-6)
    seed = torch.arange(650, device="cuda").float().reshape(26, 25)
    steps = torch.arange(26, device="cuda").float()[:, None]
    actual = I.jit(dependent_patch, backend=target, tuning=False)(seed)
    torch.testing.assert_close(actual, seed[0:1] + 2 * steps, atol=0, rtol=0)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_augmented_suffix_with_partial_final_group(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.randn((161, 257), device="cuda") * .125
    expected = x.clone()
    for p in range(161):
        rows = expected[p + 1:, :]
        rows[:, p] *= .25
        rows[:, p + 1:] += rows[:, p, None] * expected[p, p + 1:]
    actual = I.jit(augmented_update, backend=target, tuning=False)(x)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_ordered_suffix_select_nan_ties_and_empty_tail(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.full((65, 65), 3.)
    x[0, 0] = float("nan")
    x[2:, 1] = float("nan")
    x[3:, 2] = float("nan")
    x[20, 2] = x[61, 2] = -4.
    x[4, 3], x[9, 3] = -0., 0.
    x[4, 4], x[38, 4] = 0., -0.
    x[6, 5], x[7, 5] = float("inf"), -float("inf")
    x[64, 64] = -0.
    for entry in (lower_suffix, last_suffix):
        y, pos = I.jit(entry, backend=target, tuning=False)(x.cuda())
        expected = []
        for k in range(65):
            best = k
            for i in range(k + 1, 65):
                a, b = x[i, k].item(), x[best, k].item()
                if a < b or (entry is last_suffix and a == b):
                    best = i
            expected.append(best)
        indices = torch.tensor(expected)
        assert torch.equal(pos.cpu(), indices)
        want = x[indices, torch.arange(65)]
        assert torch.equal(y.cpu().view(torch.int32), want.view(torch.int32))


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_rectangular_updates(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    v = ((torch.arange(3 * 96).view(3, 96) % 7) - 3).float() / 32
    for kernel, columns in ((rank_updates, 128), (masked_rank_updates, 20)):
        x = torch.arange(96 * columns, dtype=torch.float32).view(96, columns) % 17
        device = x.cuda()
        I.jit(kernel, backend=target, tuning=False)(device, v.cuda())
        for k, row in enumerate(v):
            lo = k if kernel is masked_rank_updates else 0
            x = x - row[:, None] * (row[lo:, None] * x[lo:]).sum(0)[None, :]
        torch.testing.assert_close(device.cpu(), x, rtol=1e-5, atol=2e-5)
    x = torch.arange(96 * 128, dtype=torch.float32).view(96, 128) % 17
    device = x.cuda()
    I.jit(previous_row, backend=target, tuning=False)(device)
    for _ in range(2):
        for i in range(96):
            x[i] = x[i - 1] + 1
    torch.testing.assert_close(device.cpu(), x, rtol=0, atol=0)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_coincident_column_stores(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    for kernel in (overlapping_columns, sequential_columns):
        expected = torch.arange(65 * 7, dtype=torch.float32).reshape(65, 7)
        device = expected.cuda()
        for left in range(7):
            for right in range(7):
                a = expected[:, left].clone()
                expected[:, left] = expected[:, right] + 2
                if kernel is sequential_columns:
                    a = expected[:, left].clone()
                expected[:, right] = a - 3
        I.jit(kernel, backend=target, tuning=False)(device)
        torch.testing.assert_close(device.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_proven_disjoint_slices(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    for kernel in (reflect_intervals, overlapping_intervals):
        x = torch.arange(33 * 33, dtype=torch.float32).reshape(33, 33)
        x = x + x.T
        device = x.cuda()
        for p in range(5):
            for q in range(p + 1, 9):
                for i in range(33):
                    if kernel is overlapping_intervals:
                        x[i, q] = x[p, i] + 1
                    elif i not in (p, q):
                        a, b = x[p, i].item(), x[q, i].item()
                        x[p, i] = x[i, p] = b
                        x[q, i] = x[i, q] = a
        I.jit(kernel, backend=target, tuning=False)(device)
        torch.testing.assert_close(device.cpu(), x, rtol=0, atol=0)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_mutable_panel_terminal_snapshot(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    run = I.jit(indexed_panel, backend=target, tuning=False)
    for _ in range(3):
        x = torch.randint(-4, 5, (32, 16), device="cuda").float()
        expected = x.clone()
        for i in range(1, 32):
            expected[i] -= expected[i - 1]
        torch.testing.assert_close(run(x), expected, rtol=0, atol=0)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_independent_row_terms(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.randint(-4, 5, (128, 64), device="cuda").float()
    ix = torch.arange(128, device="cuda") % 65 - 1
    x[0, 0] = float("nan")
    loss, shifted = I.jit(row_residual, backend=target, tuning=False)(x, ix)
    expected = x - x.amax(1, keepdim=True)
    valid = ix >= 0
    picked = x[valid, ix[valid]]
    torch.testing.assert_close(loss[0], (expected[valid].square().sum(1) + picked).sum())
    torch.testing.assert_close(shifted, expected, equal_nan=True)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_stage_repeated_row_producers(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    x, z = torch.randint(-4, 5, (2, 11, 128, 128), device="cuda").float()
    energy = (x - z).square().sum(2)
    y = I.jit(shared_column_sum, backend=target, tuning=False)(x, z)
    torch.testing.assert_close(y, energy - energy.mean(1, keepdim=True))
    a = torch.randint(-2, 3, (15, 128), device="cuda").float()
    w = torch.randint(-2, 3, (256, 128), device="cuda").float()
    a[5, 7] = torch.nan
    dot = a @ w.T
    y = I.jit(shared_projection, backend=target, tuning=False)(a, w)
    torch.testing.assert_close(y, dot - dot.amax(1, keepdim=True), equal_nan=True)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_ordered_mutable_views(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    suffix = I.jit(suffix_snapshot, backend=target, tuning=False)
    full = I.jit(joined_state, backend=target, tuning=False)
    staged = I.jit(staged_slice, backend=target, tuning=False)
    expected = torch.full((130,), 127., device="cuda")
    expected[0], expected[-1] = 129., 0.
    for _ in range(12):
        source = torch.ones(129, device="cuda")
        changed, actual = suffix(source)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(changed[-1], expected.new_tensor(129.))
        x = torch.randn(65, 512, device="cuda")
        b = torch.randn(65, device="cuda")
        combined = full(x, b)
        reference = torch.cat((x[:, ::8].diagonal() + b[:64], b[64:]))
        torch.testing.assert_close(combined, reference)
        data = torch.randn(65, 65, device="cuda")
        before = data.clone()
        copy = staged(data)
        torch.testing.assert_close(copy, torch.cat((before[:2, 63:64], before[:2, :64] * 2), 1))
        torch.testing.assert_close(data, before)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_independent_scatter_uses_the_ticket_domain(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    values = torch.arange(805, device="cuda", dtype=torch.float32)
    mask = torch.zeros(805, device="cuda", dtype=torch.bool)
    mask[164::2] = True
    keys = torch.full((805,), -7, device="cuda", dtype=torch.int64)
    keys[1::2] = 10000
    keys[mask] = torch.arange(320, -1, -1, device="cuda")
    out = I.jit(scatter_valid, backend=target, tuning=False)(values, keys, mask)
    torch.testing.assert_close(out, (values[mask] + 2).flip(0))


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_projected_windows_and_plane_updates(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.arange(5 * 13, device="cuda", dtype=torch.float32).reshape(5, 13)
    crop = x[:, 2:11]
    padded = torch.nn.functional.pad(crop, (1, 1))
    expected = padded.unfold(1, 3, 1).sum(2) + crop.mean(1, keepdim=True)
    actual = I.jit(windowed_vectors, backend=target, tuning=False)(x)
    torch.testing.assert_close(actual, expected)
    a = torch.randn(23, 65, device="cuda")
    out = I.jit(plane_updates, backend=target, tuning=False)(a)
    torch.testing.assert_close(out, torch.stack((-a, a + 2), dim=1))


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_nested_extrema(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    run = I.jit(nested_extrema, backend=target, tuning=False)
    x = torch.randint(-8, 8, (37, 71), dtype=torch.float32, device="cuda")
    for special in (False, True):
        if special:
            x[3, -1] = torch.nan
            x[4, 0] = -torch.inf
        shifted, total = run(x)
        torch.testing.assert_close(shifted, x - x.amax(1, keepdim=True), equal_nan=True)
        torch.testing.assert_close(total, x.amin(1).sum().reshape(1), equal_nan=True)


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("program", [dense_filter, repeated_predicate])
def test_distributed_filter_carry(target, program):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.arange(131072, device="cuda", dtype=torch.float32)
    run = I.jit(program, backend=target, tuning=False)
    for mask in ((x < 32761) | (x >= 98297), x.long() % 4 < 2):
        torch.testing.assert_close(run(x, mask), x[mask] + 1, rtol=0, atol=0)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_guarded_projection(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.randint(-3, 4, (32, 32), device="cuda").float()
    y = torch.full_like(x, 17)
    expected = torch.tril(x - x @ x.T, diagonal=-1) + torch.triu(y)
    I.jit(lower_projection, backend=target, tuning=False)(x, y)
    torch.testing.assert_close(y, expected, rtol=0, atol=0)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_masked_prefix_and_group_broadcast(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.arange(33799, device="cuda", dtype=torch.float32)
    keep = x < 3510
    keep[-1] = True
    # Full unselected strips between the first group and the last lane.
    for kernel, expected in ((exclusive_filter, -x), (inclusive_filter, x.square())):
        actual = I.jit(kernel, backend=target, tuning=False)(x, keep)
        torch.testing.assert_close(actual, expected[keep], rtol=0, atol=0)
    a = torch.randn(4, 6, 5, 67, device="cuda")
    groups = a.reshape(4, 3, 2, 5, 67)
    expected = (groups - groups.mean(dim=(2, 3, 4), keepdim=True)).reshape_as(a)
    y = I.jit(regrouped_center, backend=target, tuning=False)(a)
    torch.testing.assert_close(y, expected)


@I.kernel
def special(x: I.In[I.f32, ("N",)], y: I.Out[I.f32, ("N",)],
            c: I.Out[I.f32, ("N",)], b: I.Out[I.f32, ("N",)], g: I.Out[I.f32, ("N",)]):
    y[:] = I.erf(x)
    c[:] = I.erfc(x)
    b[:] = I.i0(x)
    g[:] = I.lgamma(x)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_live_slice_keeps_extent_across_writes(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    f = I.jit(shrinking_extreme, backend=target, tuning=False)
    for special in (False, True):
        # Zeros in the allocation padding would win over every live element.
        x = -(torch.arange(129) % 19).float() - 3
        x[-1] = -1.
        if special:
            x[77:79] = float("nan")
        actual = f(x.cuda())
        expected = []
        for k in range(129):
            expected.append(int(x[k:].argmax()))
            x[-1] = -2. - k
        torch.testing.assert_close(actual.cpu(), torch.tensor(expected))


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_device_semantics(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    torch.manual_seed(19)
    def run(op,*xs,**kw):
        return I.jit(op,backend=target,tuning=False)(*xs,**kw)
    x = torch.randn((2,3,15),device="cuda")
    expected = torch.nn.functional.pad(x,(1,1)).unfold(-1,5,2)[...,::2]
    torch.testing.assert_close(run(moving_patches,x), expected)
    signal = torch.randn(7, 29, device="cuda")
    transformed = torch.cos(signal + 0.25)
    windows = torch.nn.functional.pad(transformed, (1, 1)).unfold(-1, 3, 2)
    torch.testing.assert_close(run(transformed_windows, signal), windows.sum(-1))
    matrix, vec = torch.randn(2, 8, 8, device="cuda")
    expected_product = (matrix.double() + 2 * torch.eye(8, device="cuda")) @ vec.double()
    torch.testing.assert_close(run(state_product, matrix, vec), expected_product.float())
    x = torch.randn((11,8), device="cuda")
    idx = torch.randint(-11,11,(5,8),device="cuda")
    torch.testing.assert_close(run(projected_read,x,idx),x[idx,torch.arange(8,device="cuda")])
    entries = torch.arange(17, device="cuda")
    torch.testing.assert_close(run(guarded_read, entries),
                               torch.nn.functional.pad(entries, (0, 2), value=-1))
    torch.testing.assert_close(run(join_values,x[:,:2],x[:,3:]),torch.cat([x[:,:2],x[:,3:]],dim=1))
    a = torch.randn((3,5,4),device="cuda")
    torch.testing.assert_close(run(kept,a),a.sum((0,2),keepdim=True))
    torch.testing.assert_close(run(rank_average, a), a.mean((0, 2), keepdim=True))
    left = torch.randn(66, 37, device="cuda")
    right = torch.randn(66, 3, 5, device="cuda")
    square, negative = run(distinct_suffix, left, right)
    torch.testing.assert_close(square, left.square())
    torch.testing.assert_close(negative, -right)
    values = torch.randn(9, device="cuda")
    torch.testing.assert_close(run(private_panel, values, size=256), values.flip(0))
    bits = torch.tensor([0, -(1 << 31), 1, -1, 0x7fc01107, 0x7f800000,
                         -0x800000, 8931, 0x3f800000], dtype=torch.int32, device="cuda")
    loaded = run(private_panel, bits.view(torch.float32), size=256)
    torch.testing.assert_close(loaded.view(torch.int32), bits.flip(0), rtol=0, atol=0)
    private_copy = I.jit(staged_slice, backend=target, tuning=False)
    for _ in range(2):
        data = torch.randn(65, 65, device="cuda")
        saved = data.clone()
        expected_copy = torch.cat([data[:2, 63:64], data[:2, :64] * 2], dim=1)
        torch.testing.assert_close(private_copy(data), expected_copy)
        torch.testing.assert_close(data, saved)
    source = torch.ones(129, device="cuda")
    changed, suffixes = run(suffix_snapshot, source)
    expected = torch.full((130,), 127., device="cuda")
    expected[0], expected[-1] = 129., 0.
    torch.testing.assert_close(suffixes, expected)
    assert changed[-1].item() == 129.
    mat = torch.randint(-4, 5, (80, 5), device="cuda").float()
    weights = torch.randint(-2, 3, (64,), device="cuda").float()
    expected_mat = mat.clone()
    for index in range(3):
        expected_mat[index] = (weights[:, None] * expected_mat[:64]).sum(0)
    changed, summaries = run(cropped_summary, mat, weights)
    torch.testing.assert_close(changed, expected_mat)
    torch.testing.assert_close(summaries, expected_mat[:3])
    h = torch.randn(7, 129, dtype=torch.float16, device="cuda")
    torch.testing.assert_close(run(row_mean, h), h.float().mean(-1))
    vals = torch.randn(19, 65, device="cuda")
    vals[1, (4, 7)] = float("nan")
    vals[2, (5, 17)] = -100.0
    torch.testing.assert_close(run(positions, vals), vals.argmin(-1))
    columns = torch.randn(513, 128, device="cuda")
    columns[(4, 512), 0] = float("nan")
    columns[(5, 512), 1] = -100.0
    columns[512, 2] = -100.0
    columns[:, 3] = 0.
    columns[0, 3] = -0.
    val, pos = run(column_winners, columns)
    v, i = columns.min(0)
    torch.testing.assert_close(val, v, equal_nan=True)
    torch.testing.assert_close(pos, i)
    assert torch.signbit(val[3])
    rows = torch.randn(128, 256, device="cuda", dtype=torch.float16)
    rows[0, (63, 255)] = float("nan")
    rows[1, (127, 250)] = 100.0
    rows[2, :] = -float("inf")
    val, pos = run(collapsed_winners, rows.flatten())
    v, i = rows.max(1)
    torch.testing.assert_close(val, v, equal_nan=True)
    torch.testing.assert_close(pos, i)
    total = torch.zeros(19, device="cuda")
    seq = torch.randn(19, 65, device="cuda")
    for i in range(64, -1, -3):
        total = total * 0.5 + seq[:, i]
    torch.testing.assert_close(run(descending, seq), total)
    matrix = torch.randn(96, 96, device="cuda")
    vector = torch.randn(96, device="cuda")
    expected = matrix.clone()
    expected[:, 1] = (matrix.double() @ vector.double()).float()
    run(row_update, matrix, vector)
    torch.testing.assert_close(matrix, expected, rtol=2e-5, atol=1e-5)
    x = torch.randn(5, 8, device="cuda")
    expected = x.clone()
    for j in range(x.shape[1]):
        column = expected[:, j].clone()
        expected[:, j] = column - column.square().sum() * expected[:, 0]
    torch.testing.assert_close(run(column_update, x), expected, atol=2e-5, rtol=2e-5)
    x = torch.randn(13, 7, device="cuda")
    expected = x.clone()
    for j in range(x.shape[1]):
        expected[:, j] = expected[:, j] + expected[:, 0]
    torch.testing.assert_close(run(private_columns, x), expected)
    x = torch.randn(1025, device="cuda")
    torch.testing.assert_close(run(shifted_join, x), x.roll(-512))
    x = torch.randn(37, device="cuda")
    torch.testing.assert_close(run(special_literals, x),
                               torch.where(x > 0, float("inf"), float("nan")), equal_nan=True)
    inf = float("inf")
    a = torch.tensor([7., -7., 7., -7., -0., -6., 6., 1., inf, 5., -7., float("nan"), 1.e18],
                     device="cuda")
    b = torch.tensor([3., 3., -3., -3., 2., 2., -2., 0., 1., inf, -inf, 5., 7.],
                     device="cuda")
    rem = run(real_remainder, a, b)
    torch.testing.assert_close(rem, torch.fmod(a, b), rtol=0, atol=0, equal_nan=True)
    assert torch.signbit(rem[4:6]).all()
    x = torch.randn(8, 17, device="cuda")
    expected = x.flip(0) + 2
    run(copy_then_update, x)
    torch.testing.assert_close(x, expected)
    x = torch.randn(97, 64, device="cuda")
    v = torch.randn(97, device="cuda") * 0.1
    expected = x - v[:, None] * (v.double() @ x.double()).float()[None, :] + x[0, 0]
    run(projected_update, x, v)
    torch.testing.assert_close(x, expected, rtol=2e-5, atol=1e-5)
    x = torch.randn(2, 3, 7, 13, device="cuda")
    torch.testing.assert_close(run(trailing_singletons, x),
                               x.sum((2, 3), keepdim=True), rtol=2e-5, atol=1e-5)
    x, y = torch.randn(2, 3, 9, device="cuda")
    pairs = torch.stack(((x + y) / 8, x * y), dim=1)
    torch.testing.assert_close(run(packed_publication, x, y), pairs)
    x = torch.randn(7, device="cuda")
    expected = torch.full((97,), 1.5, device="cuda")
    expected[:7] += x
    torch.testing.assert_close(run(repeated_fill, x), expected)
    x = torch.randn((32,128),device="cuda")
    c = torch.randn((),device="cuda")
    torch.testing.assert_close(run(shifted_rows,x,c),(x-c).sum(1),atol=2e-5,rtol=2e-5)
    vec = torch.tensor([0.,2.,3.,3.,-4.,float('nan'),float('nan')],device="cuda")
    val, ind = torch.empty((),device="cuda"), torch.empty((),device="cuda",dtype=torch.long)
    pair = I.jit(scalar_pair,backend=target,tuning=False)
    for args in ({'outputs': (val,ind)}, {}):
        result = pair(vec,**args)
        assert all(v.ndim == 0 for v in result)
        torch.testing.assert_close(result,tuple(vec.max(0)),equal_nan=True)
        if args:
            assert result[0] is val and result[1] is ind
    vec = torch.randn(8192, device="cuda")
    v, i = run(grouped,vec)
    values, indices = vec.reshape(16,-1).min(1)
    torch.testing.assert_close(v,values)
    torch.testing.assert_close(i,indices+512*torch.arange(16,device="cuda"))

    # Equal values and NaNs on either side of a strip boundary must
    # publish the first value (including the sign bit) and its position.
    rows = torch.randn((193, 8201), device="cuda")
    rows[0, :] = -float("inf")
    rows[1, (4095, 8192, 8200)] = float("nan")
    rows[2, (1, 4096, 8199)] = float("inf")
    rows[3, :] = -1.0
    rows[3, 17] = -0.0
    rows[3, -1] = 0.0
    rows[-1, -1] = 100.0
    values, indices = run(grouped_positions, rows)
    expected, expected_positions = rows.max(dim=1)
    torch.testing.assert_close(values, expected, equal_nan=True, atol=0, rtol=0)
    torch.testing.assert_close(indices, expected_positions)
    assert torch.signbit(values[3]).item()
    ids = torch.arange(513, device="cuda", dtype=torch.int64) + 2**35
    x = torch.zeros(513, device="cuda", dtype=torch.float16)
    x[-1] = 10.0
    assert run(extremum_payload, x, ids).item() == -1
    x[111:113] = float("nan")
    assert run(extremum_payload, x, ids).item() == 2**35 + 111


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_propagating_extrema(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    torch.manual_seed(215)
    a = torch.randn(17, 1027, device="cuda")
    bits = a.view(torch.int32)
    bits[0, 25] = 0x7FC12345
    bits[0, 1026] = 0x7FC67890
    bits[1, 1026] = -0x003FFFFE
    a[2, :] = 0.0
    a[2, 1] = -0.0
    a[3, :] = -float("inf")
    a[4, :] = float("inf")
    a[5, -1] = -float("inf")
    a[6, -1] = float("inf")
    lo, hi = I.jit(row_endpoints, backend=target, tuning=False)(a)
    for actual, expected in ((lo, a.amin(1)), (hi, a.amax(1))):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)
        assert actual.view(torch.int32)[0].item() == 0x7FC12345
        assert actual.view(torch.int32)[1].item() == -0x003FFFFE
    assert torch.signbit(lo[2]).item() and not torch.signbit(hi[2]).item()
    folded = I.jit(collapsed_maximum, backend=target, tuning=False)(a.flatten())
    torch.testing.assert_close(folded.view(torch.int32), hi.view(torch.int32))
    x = torch.randn(32, 1024, device="cuda")
    x[0, 711] = float("nan")
    x[1, 22] = float("inf")
    x[-1, :] = -float("inf")
    y = I.jit(translated_rows, backend=target, tuning=False)(x)
    torch.testing.assert_close(y, x.softmax(1), equal_nan=True)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_panel_projections(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    torch.manual_seed(357)
    def tensor(*shape):
        return torch.randn(*shape, device="cuda")

    x, w, b = tensor(2, 5, 8, 16), tensor(32, 5, 3, 3), tensor(32)
    expected = torch.nn.functional.conv2d(x.double(), w.double(), b.double(), padding=1)
    actual = I.jit(neighborhood_product, backend=target, tuning=False)(x, w, b)
    torch.testing.assert_close(actual, expected.float(), rtol=2e-5, atol=1e-5)
    actual = I.jit(named_contraction, backend=target, tuning=False)(x, w)
    torch.testing.assert_close(actual, (expected - b.double()[None, :, None, None]).float(),
                               rtol=2e-5, atol=1e-5)
    x, w, b = tensor(1, 3, 9, 11), tensor(65, 3, 3, 3), tensor(65)
    expected = torch.nn.functional.conv2d(x.double(), w.double(), b.double(), padding=1)
    actual = I.jit(partial_product, backend=target, tuning=False)(x, w, b)
    torch.testing.assert_close(actual, expected.float(), rtol=2e-5, atol=1e-5)
    x = tensor(128, 128) * 0.125
    result = I.jit(gram_activation, backend=target, tuning=False)(x)
    torch.testing.assert_close(result, (x.double() @ x.double().T).erf().float(),
                               atol=1e-5, rtol=2e-5)
    x, v = tensor(256, 1024) * 0.05, tensor(1024)
    result = I.jit(squeezed_dot, backend=target, tuning=False)(x, v)
    torch.testing.assert_close(result, (x.double() @ v.double()).sigmoid().float(),
                               atol=1e-5, rtol=2e-5)
    x, w = tensor(1, 3, 16, 32), tensor(32, 3, 3, 3)
    expected = torch.nn.functional.conv2d(x.double(), w.double(), padding=1).relu()
    actual = I.jit(singleton_product, backend=target, tuning=False)(x, w)
    torch.testing.assert_close(actual, expected.float(), rtol=2e-5, atol=1e-5)
    x, w, b = tensor(128, 384) * 0.125, tensor(384, 256) * 0.125, tensor(256)
    values = x.double() @ w.double() + b.double()
    expected = torch.where(values > 0.125, values, 0.0)
    actual = I.jit(gated_projection, backend=target, tuning=False)(x, w, b)
    torch.testing.assert_close(actual, expected.float(), rtol=2e-5, atol=1e-5)
    a, b = tensor(32, 4, 3, 8), tensor(3, 8, 128)
    product = a.double().reshape(128, 24) @ b.double().reshape(24, 128)
    expected = (1 + product.abs()).rsqrt().reshape(32, 4, 128)
    actual = I.jit(collapsed_axes, backend=target, tuning=False)(a, b)
    torch.testing.assert_close(actual, expected.float(), rtol=2e-5, atol=1e-5)
    a, b, r = tensor(128, 256).half(), tensor(256, 256).half(), tensor(128, 256).half()
    expected = (a.double() @ b.double() + r.double()).half()
    actual = I.jit(mixed_product, backend=target, tuning=False)(a, b, r)
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=2e-5)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_staged_selection_preserves_original_bits_and_index(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    maximum = I.jit(first_peak, backend=target, tuning=False)
    x = torch.full((1 << 20,), -torch.inf, device="cuda")
    for pair in ((-0., 0.), (torch.inf, torch.inf), (float("nan"), float("nan"))):
        x[8191], x[990000] = pair
        if pair[0] != pair[0]:
            x.view(torch.int32)[8191] = 0x7fc0abcd
        value, pos = maximum(x)
        assert pos.item() == 8191
        assert value.view(torch.int32).item() == x.view(torch.int32)[8191].item()
    minimum = I.jit(first_trough, backend=target, tuning=False)
    y = torch.ones(1 << 17, dtype=torch.float16, device="cuda")
    assert minimum(y).item() == 0
    y[-1] = -1
    assert minimum(y).item() == y.numel() - 1
    y[1234] = y[-1] = float("nan")
    assert minimum(y).item() == 1234


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_share_only_invariant_summaries(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    torch.manual_seed(111)
    a = torch.randn(23, 1024, device="cuda")
    b = torch.randn(7, 4, 37, device="cuda")
    c = torch.randn(5, 64, 48, device="cuda")
    d = torch.randn(8, 128, device="cuda")
    z = a - a.mean(1, keepdim=True)
    n = c.square().sum(2).sqrt()
    for op, arg, ref in (
        (centered_rows, a, z * (z.square().mean(1, keepdim=True) + 1.e-4).rsqrt()),
        (scaled_regions, b, b / (1 + b.square().sum((1, 2), keepdim=True))),
        (nested_energies, c, n - n.mean(1, keepdim=True)),
        (independent_columns, d, d.sum(0, keepdim=True) - d),
    ):
        torch.testing.assert_close(I.jit(op, backend=target, tuning=False)(arg),
                                   ref, atol=2.e-5, rtol=2.e-5)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_flat_reductions(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    torch.manual_seed(327)
    n = 1 << 20
    a, b = torch.randn(2, n, device="cuda")
    rms = I.jit(global_energy, backend=target, tuning=False)(a, b)
    torch.testing.assert_close(rms, (a - b).double().square().mean().sqrt().float().view(1))
    total = I.jit(vector_sum, backend=target, tuning=False)
    x = torch.arange(n, device="cuda", dtype=torch.int32).remainder(13).float()
    for v in (x, x[:-7], x[:2048]):
        torch.testing.assert_close(total(v), v.sum().view(1), rtol=0, atol=0)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_special_math(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    edge = torch.tensor([float("-inf"),float("inf"),float("nan"),-0.,0.,1.,-1.,
                         0.84375,1.25,4.,8.,1e-12,90.],device="cuda")
    x = torch.cat((torch.linspace(-10.5,10.5,65535,device="cuda"),edge))
    out = I.jit(special,backend=target,tuning=False)(x)
    for actual, reference in zip(out,(torch.erf,torch.erfc,torch.special.i0,torch.lgamma)):
        expected = reference(x.double()).float()
        if reference is torch.special.i0:
            # The dominant asymptotic term exp(|x|)/sqrt(2*pi*|x|)
            # diverges. Evaluating that quotient at infinity gives inf/inf
            # in the reference library, so check the analytic limit directly.
            expected[torch.isinf(x)] = float("inf")
        torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6,equal_nan=True)
    assert torch.signbit(out[0][-10]).item()
    if target == "cutile":
        # Do not let a generic absolute tolerance hide complete loss of
        # a positive, representable erfc tail.
        tail = (x >= 8) & (x <= 10.5)
        reference = torch.erfc(x[tail].double()).float()
        ulps = (out[1][tail].view(torch.int32) - reference.view(torch.int32)).abs()
        assert ulps.max() <= 6
        assert (out[1][tail][reference > 0] > 0).all()


@I.kernel
def lane_functions(x: I.In[I.f32, ("N",)], y: I.Out[I.f32, ("N",)],
                   b: I.Out[I.f32, ("N",)]):
    y[:] = I.erf(x)
    b[:] = I.i0(x)


def test_special_math_mixed_intervals():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    pytest.importorskip("cuda.tile")
    # Exercise the branch boundaries, saturation, mixed tiles and partial tails.
    h = torch.arange(1 << 16, device="cuda", dtype=torch.int32).short()
    edges = torch.tensor([1., 4., 8., 90., 91., 92., 1.e-37], device="cuda")
    around = torch.cat((edges, edges.nextafter(edges - 1), edges.nextafter(edges + 1)))
    x = torch.cat((around, -around, h.view(torch.float16).float()))
    y, b = I.jit(lane_functions, backend="cutile", tuning=False)(x)
    finite = torch.isfinite(x)
    erf = torch.erf(x.double()).float()
    ulps = (y.view(torch.int32).long() - erf.view(torch.int32).long()).abs()
    assert ulps[finite].max() <= 2
    torch.testing.assert_close(y[~finite], erf[~finite], equal_nan=True)
    i0 = torch.special.i0(x.double()).float()
    i0[x.abs() > 100.] = float("inf")
    torch.testing.assert_close(b, i0, rtol=6e-7, atol=0, equal_nan=True)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_binary64_sign_and_private_update(backend):
    from author_value_cases import binary64_sign, binary64_update
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.tensor([0., -0., 1., -1., 5e-324, -5e-324, float("inf"), -float("inf"),
                      0., 0., 1., -1., 1e100, 1e-100, -1e-100, -1e100],
                     dtype=torch.float64, device="cuda")
    x.view(torch.int64)[8:10] = 0x7ff8000000000042
    y = x.roll(3)
    got = I.jit(binary64_sign, backend=backend, tuning=False)(x, y)
    expected = torch.copysign(x, y)
    assert torch.equal(got.view(torch.int64), expected.view(torch.int64))
    a = torch.randint(-3, 4, (32, 32), dtype=torch.float32, device="cuda") * 0.125
    got = I.jit(binary64_update, backend=backend, tuning=False)(a)
    expected = a.double()
    for i in range(3):
        col = expected[:, i]
        sign = torch.copysign(col.new_tensor(.125), col[i])
        sums = (col[:, None] * expected).sum(0)
        expected = expected + sign * col[:, None] * sums[None, :]
    torch.testing.assert_close(got, expected, rtol=2e-14, atol=1e-15)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_moving_pointwise_snapshot(backend):
    from author_value_cases import moving_rectangle, overlapping_rectangle, shifted_rectangle
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    for op, shape in ((moving_rectangle, (95, 67)), (overlapping_rectangle, (19, 29)),
                      (shifted_rectangle, (19, 29))):
        a = torch.randn(shape, device="cuda", dtype=torch.float32) * 0.125
        expected = a.clone()
        if op is moving_rectangle:
            for k in range(17):
                x = expected[k+1:, k] * .5
                expected[k+1:, k] = x
                expected[k+1:, k+1:] -= x[:, None] * expected[k, k+1:][None, :]
        elif op is overlapping_rectangle:
            for k in range(5):
                expected[k+1:, k+1:] += 1.
        else:
            for k in range(5):
                expected[k+1:, k+1:] = expected[k+1:, k:-1] + 1.
        I.jit(op, backend=backend, tuning=False)(a)
        torch.testing.assert_close(a, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_growing_history_uses_old_prefix(backend):
    from author_value_cases import growing_history
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    run = I.jit(growing_history, backend=backend, tuning=False)
    for _ in range(2):
        x = torch.randn(127, dtype=torch.float32)
        expected = x.double()
        for k in range(1, 127):
            expected[k] += expected[:k].sum() / 64.
        torch.testing.assert_close(run(x.cuda()).cpu(), expected.float(), atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_prioritized_and_absent_rows(backend):
    from author_value_cases import guarded_row_updates
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    a = torch.randn((97, 71), device="cuda")
    expected = a.clone()
    for k, target in enumerate((-1, 97, 2, 6, 12)):
        x, y = expected[k].clone(), expected[k + 1].clone()
        if 0 <= target < 97 and target != k:
            expected[target] = x
        expected[k] = y + 2
        expected[k+1:, k:] *= 0.5
    I.jit(guarded_row_updates, backend=backend, tuning=False)(a)
    assert torch.equal(expected, a)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_private_row_feedback(backend):
    from author_value_cases import row_feedback
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    a = torch.randn((64, 64), device="cuda") * 0.125
    expected = a.clone()
    for k in range(7):
        expected[k+1:, k+1:] -= expected[k+1:, k, None] * expected[k, None, k+1:]
    y = I.jit(row_feedback, backend=backend, tuning=False)(a)
    torch.testing.assert_close(y, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_binary64_paired_columns(backend):
    from author_value_cases import paired_columns
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    a, b = [torch.randn((64, 64), dtype=torch.float64) * .125 for _ in range(2)]
    out = I.jit(paired_columns, backend=backend, tuning=False)(a.cuda(), b.cuda())
    for step in range(3):
        i = torch.arange(32)
        j = 32 + (i + step) % 32
        u, v, r, s = a[:, i], a[:, j], b[:, i], b[:, j]
        gain = (u * v).sum(0) / 32
        a[:, i], a[:, j] = u + gain * v, v - gain * u
        b[:, i], b[:, j] = r - gain * s, s + gain * r
    torch.testing.assert_close(out.cpu(), a + b, atol=1e-15, rtol=2e-14)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_narrow_only_after_binary64_product(backend):
    from author_value_cases import narrow_product
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    a = torch.zeros((64, 64), dtype=torch.float64, device="cuda")
    a[:, 0], a[:, 1], a[:, 2] = 2.0 ** 27, 1.0, -(2.0 ** 27)
    b = torch.ones_like(a)
    out = I.jit(narrow_product, backend=backend, tuning=False)(a, b)
    assert out.dtype == torch.float32 and torch.equal(out, torch.full_like(out, 1.5))


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_expensive_selected_arm_all_none_and_mixed(backend):
    from author_value_cases import selected_series, selected_inverse
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    a = torch.linspace(-1, 1, 8192, device="cuda")
    a[3072:5120:2] = -0.125
    a[3073:5120:2] = 0.125
    b = torch.randn_like(a) * 0.125
    shared = a + 2
    series, chain = shared, a
    for j in range(24):
        series = series + torch.pow(shared + j, b)
        chain = chain.sin()
    y = I.jit(selected_series, backend=backend, tuning=False)(a, b)
    z = I.jit(selected_inverse, backend=backend, tuning=False)(a)
    torch.testing.assert_close(y, torch.where(a < 0, series, shared), rtol=2e-6, atol=1e-6)
    torch.testing.assert_close(z, torch.where(a >= 0, a, chain), rtol=2e-6, atol=1e-6)
    assert torch.equal(y[a >= 0], shared[a >= 0])
    assert torch.equal(z[a >= 0], a[a >= 0])


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_project_and_update_partial_column_packet(backend):
    from author_value_cases import column_feedback_direct
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    a = torch.randn((128, 35), device="cuda")
    x = torch.randn(128, device="cuda") * 0.015625
    expected, work = a.clone(), x.clone()
    for k in range(34):
        work[k] *= .5
        old = expected[:, k:]
        old -= work[:, None] * (work[:, None] * old).sum(0)
    I.jit(column_feedback_direct, backend=backend, tuning=False)(a, x)
    torch.testing.assert_close(a, expected, rtol=5e-6, atol=2e-6)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_mutable_view_crop_lifetime(backend):
    from author_value_cases import terminal_crop, captured_crop
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    for op, m in ((terminal_crop, 256), (captured_crop, 16)):
        work = torch.randn((m, 13), device="cuda")
        snapshot = work.clone()
        _, crop = I.jit(op, backend=backend, tuning=False)(work)
        source = snapshot if op is captured_crop else work
        assert torch.equal(crop, source[:m // 2])
        assert torch.equal(work[0], snapshot[0] + 1)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_growing_matrix_dots(backend):
    from author_value_cases import growing_matrix_dots
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    a = torch.randn((192, 192), device="cuda") * 0.03125
    m = torch.zeros_like(a)
    for k in range(16):
        m[k, k] = a[k, k]
        m[k+1:, k] = a[k+1:, k] + (m[k+1:, :] * m[k, :]).sum(1)
    actual = I.jit(growing_matrix_dots, backend=backend, tuning=False)(a)
    torch.testing.assert_close(actual, (m[:, :16] ** 2).sum(0), atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_shrinking_projection_uses_current_range(backend):
    from author_value_cases import shrinking_projection
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.randn(160, device="cuda") / 64
    a = torch.randn((160, 65), device="cuda")
    expected = a.clone()
    for k in range(65):
        v = x[k:, None]
        p = expected[k:, k:]
        p -= v * (v * p).sum(0)
    I.jit(shrinking_projection, backend=backend, tuning=False)(a, x)
    torch.testing.assert_close(a, expected, rtol=1e-5, atol=3e-6)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_guarded_private_coefficients_and_neighbor_dependence(backend):
    from author_value_cases import guarded_row_coefficients, dependent_row_coefficients
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    a = torch.linspace(-0.02, 0.02, 64 * 129, device="cuda").reshape(64, 129)
    for k in range(7):
        a[63 - 2 * k, k] = 0.4
    a[13, 0] = a[63, 0]
    for kernel in (guarded_row_coefficients, dependent_row_coefficients):
        expected = a.clone()
        for k in range(7):
            if kernel is guarded_row_coefficients:
                pos = int(expected[:, k].argmax())
                expected[[k, pos], :] = expected[[pos, k], :]
            basis = expected[k].clone()
            for i in range(k + 1, 64):
                prior = expected[i if kernel is guarded_row_coefficients else i - 1, k].clone()
                expected[i] -= prior * basis
                expected[i, k] = prior + basis[k]
        actual = I.jit(kernel, backend=backend, tuning=False)(a)
        torch.testing.assert_close(actual, expected, atol=2.e-6, rtol=2.e-6)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_masked_tail_product_preserves_inactive_rows_and_columns(backend):
    from author_value_cases import masked_tail_product
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    a = torch.randn((128, 256), device="cuda") / 128
    expected = a.clone()
    for k in range(9):
        expected[k+1:, k+1:] += expected[k+1:, k, None] * expected[k, None, k+1:]
    I.jit(masked_tail_product, backend=backend, tuning=False)(a)
    torch.testing.assert_close(a, expected, rtol=2.e-6, atol=2.e-7)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_floor_mod_rotation_keeps_the_fixed_lane_separate(backend):
    from author_value_cases import rotating_lanes
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    a = torch.randn(32, 32, device="cuda") * 0.0625
    expected = a.clone()
    lane = torch.arange(16, device="cuda")
    for r in range(31):
        p = (r - lane) % 31
        q = torch.where(lane == 0, 31, (r + lane) % 31)
        x, y = expected[:, p], expected[:, q]
        weight = (x * y).sum(0) * 0.01
        expected[:, p], expected[:, q] = x - y * weight, y + 0.125 * x
    value = I.jit(rotating_lanes, backend=backend, tuning=False)(a, use_floor=True)
    torch.testing.assert_close(value, expected, rtol=2.e-5, atol=1.e-6)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_projected_tail_and_distinct_marker_are_preserved(backend):
    from author_value_cases import masked_column_updates
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    run = I.jit(masked_column_updates, backend=backend, tuning=False)
    for fixed in (False, True):
        a = torch.randn((128, 71), device="cuda") / 64
        expected = a.clone()
        for k in range(28, 66):
            v = expected[:, k].clone()
            dot = (v[:, None] * expected).sum(0)
            expected[k:, k+1:] -= v[k:, None] * dot[None, k+1:]
            expected[k, 0 if fixed else k] = -0.5
        run(a, fixed=fixed)
        torch.testing.assert_close(a, expected, atol=1.e-6, rtol=1.e-5)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_named_full_view_accepts_broadcast_coordinates(backend):
    from author_value_cases import named_input_gather
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    a = torch.arange(19 * 37, device="cuda", dtype=torch.float32).reshape(19, 37)
    ids = torch.arange(11 * 37, device="cuda").reshape(11, 37) % 38 - 19
    columns = torch.arange(37, device="cuda")
    expected = a[ids, columns]
    actual = I.jit(named_input_gather, backend=backend, tuning=False)(a, ids)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_singleton_history_uses_values_before_the_update(backend):
    from author_value_cases import singleton_history
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.randn(64, 1, device="cuda") / 4
    expected = x.clone()
    for i in range(5):
        expected = expected - expected * (expected.square().sum() / 32)
    out = I.jit(singleton_history, backend=backend, tuning=False)(x)
    torch.testing.assert_close(out, expected, rtol=2.e-5, atol=1.e-6)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_wide_partials_keep_small_terms_and_mask_the_last_packet(backend):
    from author_value_cases import wide_total, wide_deviation, wide_guarded_sum
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.zeros(134021, device="cuda")
    x[0], x[1], x[-1] = float(2**27), 1.0, -float(2**27)
    total = I.jit(wide_total, backend=backend, tuning=False)
    assert total(x).item() == 1.0
    deviation = I.jit(wide_deviation, backend=backend, tuning=False)
    data = torch.randn_like(x) + 32768.0
    ref = data.double().var(correction=0).float()
    torch.testing.assert_close(deviation(data), ref, rtol=2.e-6, atol=1.e-7)
    guarded = I.jit(wide_guarded_sum, backend=backend, tuning=False)
    torch.testing.assert_close(guarded(x), x.double().abs().sum().float(), rtol=0, atol=0)
    x[-1] = float("nan")
    assert guarded(x).item() == -1.0


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_private_rectangle_with_two_moving_bounds(backend):
    from author_value_cases import streamed_private_rectangles
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    a = torch.randn((129, 65), device="cuda")
    expected = a.clone()
    for k in range(9):
        expected[k+1:, k:] *= 0.5
        expected[:, k:] += 0.125
    actual = I.jit(streamed_private_rectangles, backend=backend, tuning=False)(a)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_descending_prefix_feedback_preserves_outer_dependence(backend):
    from author_value_cases import descending_prefix_feedback
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.arange(67, dtype=torch.float32, device="cuda")
    expected = x.clone()
    for k in reversed(range(67)):
        expected[:k] -= expected[k] * 0.015625
    actual = I.jit(descending_prefix_feedback, backend=backend, tuning=False)(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_private_suffix_exchange_uses_the_old_row_on_ties(backend):
    from author_value_cases import private_suffix_exchange
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.arange(65 * 73, dtype=torch.float32).reshape(65, 73)
    x[:, 0] = torch.arange(65) % 7
    x[::6, 0] = -float("inf")
    expected = x.clone()
    for i in range(65):
        j = i + int(expected[i:, 0].argmax())
        expected[[i, j]] = expected[[j, i]]
    actual = I.jit(private_suffix_exchange, backend=backend, tuning=False)(x.cuda())
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_column_suffix_can_be_empty_before_the_last_row(backend):
    from author_value_cases import empty_column_suffix
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    a = torch.zeros((129, 65), device="cuda")
    actual = I.jit(empty_column_suffix, backend=backend, tuning=False)(a)
    row = torch.arange(129, device="cuda")[:, None]
    col = torch.arange(65, device="cuda")[None, :]
    expected = torch.minimum(row, col) * 0.5
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_priority_overrides_inactive_mixed_and_tail_tiles(backend):
    from author_value_cases import selected_overrides, selected_ratio_loop
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.ones(8201, device="cuda")
    y = torch.full_like(x, 0.5)
    # The first region is bypassed by a different override on each lane.
    x[:4096:2] = -1
    x[1:4096:2] = 3
    y[2:4096:3] = -1
    x[-5:] = 2
    y[-3:] = -0.25
    v = x.abs() + 2
    total = v.clone()
    for i in range(7):
        total += (v + i).pow(y)
    expected = torch.where(y < 0, v, torch.where(x < 2, torch.where(x < 0, -v, total), y))
    actual = I.jit(selected_overrides, backend=backend, tuning=False)(x, y)
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=1e-6)
    x = torch.linspace(-0.15, 0.1, 8192, device="cuda")
    term = x.double()
    for i in range(32):
        term = term / (x.double().abs() + i * 0.01 + 1)
    expected = torch.where(x > 0, term.float(), x)
    actual = I.jit(selected_ratio_loop, backend=backend, tuning=False)(x)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=0)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_ordered_tail_is_exact_on_finite_exceptional_and_partial_tiles(backend):
    from author_value_cases import ordered_decay, ordered_residual, visible_decay_state, late_growth
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.linspace(0.01, 0.55, 4103, dtype=torch.float64, device="cuda")
    x[2048:3072] = torch.linspace(-3.0, 25.0, 1024, dtype=x.dtype, device=x.device)
    x[-7:] = x.new_tensor([float("inf"), -float("inf"), float("nan"), -0.0, 0, 1e-200, 1e200])
    def compare(kernel, expected):
        actual = I.jit(kernel, backend=backend, tuning=False)(x)
        torch.testing.assert_close(actual, expected, equal_nan=True, rtol=0, atol=0)
        zeros = expected == 0
        assert torch.equal(actual[zeros].signbit(), expected[zeros].signbit())
    total = torch.zeros_like(x)
    term = torch.ones_like(x)
    for i in range(48):
        total = total + term
        term = term * x / torch.full_like(x, i + 1.0)
    compare(ordered_decay, total)
    compare(visible_decay_state, total * term)
    residual, term = torch.full_like(x, 2.0), x
    for i in range(40):
        residual = residual - term
        term = term * term / torch.full_like(x, (i + 2.) ** 2)
    compare(ordered_residual, residual)
    total, term = torch.zeros_like(x), torch.ones_like(x)
    for i in range(48):
        total = total + term
        term = term * x / torch.full_like(x, (48. - i) ** 2)
    compare(late_growth, total)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_mixed_radix_ordered_maps_and_multiple_publications(backend):
    from author_value_cases import mixed_radix_rows, mixed_radix_outputs
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.arange(2 * 5 * 7 * 19, device="cuda", dtype=torch.float32).reshape(2, 5, 7, 19) - 650
    y = torch.full_like(x, float("nan"))
    I.jit(mixed_radix_rows, backend=backend, tuning=False)(x, y)
    expected = torch.zeros_like(x)
    for r in range(3):
        for s in range(2):
            expected = expected * 0.5 + x * (r + s + 1)
    p = torch.arange(70, device="cuda").view(2, 5, 7, 1)
    torch.testing.assert_close(y, (expected + p).abs(), rtol=0, atol=0)
    x = x[1].reshape(7, 5, 19)
    a = x.new_full((7, 5), float("nan"))
    b = torch.full_like(a, float("nan"))
    I.jit(mixed_radix_outputs, backend=backend, tuning=False)(x, a, b)
    torch.testing.assert_close(a, x.sum(dim=2), rtol=0, atol=0)
    torch.testing.assert_close(b, x.amax(dim=2), rtol=0, atol=0)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_projected_view_gather_restores_fixed_axes_and_keeps_padding(backend):
    from author_value_cases import projected_view_gather
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.arange(105, dtype=torch.float32, device="cuda").reshape(3, 7, 5)
    y = I.jit(projected_view_gather, backend=backend, tuning=False)(x)
    a = x[-1].roll(1, 0)
    a[0] = -3
    b = x[torch.arange(7, device=x.device) % 3, 2]
    b[:, 1] = 5
    torch.testing.assert_close(y, a - b, atol=0, rtol=0)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_reused_wide_projection_keeps_precision_and_active_bounds(backend):
    from author_value_cases import wide_projected_update
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.linspace(-1.0, 1.0, 51*37, dtype=torch.float64, device="cuda").reshape(51, 37)
    c = torch.linspace(0.025, 0.125, 51, dtype=x.dtype, device=x.device)
    expected = x.clone()
    for j in range(12):
        tail = expected[j:, j+1:]
        scale = c[j:, None]
        tail -= scale * (scale * tail).sum(dim=0, keepdim=True)
    actual = I.jit(wide_projected_update, backend=backend, tuning=False)(x, c)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_grouped_scale_keeps_its_axis_and_permutation(backend):
    from author_value_cases import factored_scale, permuted_scale
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.randn((3, 24, 8192), device="cuda")
    scale = torch.arange(24, dtype=torch.float32, device="cuda") / 16
    v = x.reshape(3, 3, -1)
    d = v - v.mean(2, keepdim=True)
    y = (d + d.abs().mean(2, keepdim=True)).reshape_as(x)
    for kernel, w in ((factored_scale, scale), (permuted_scale, scale.view(8, 3).T.reshape(-1))):
        actual = I.jit(kernel, backend=backend, tuning=False)(x, scale)
        torch.testing.assert_close(actual, y * w[None, :, None], rtol=1e-5, atol=3e-6)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_repeated_remainders_with_asymmetric_axes(backend):
    from author_value_cases import repeated_remainders
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.arange(210, dtype=torch.float32, device="cuda").reshape(7, 5, 3, 2)
    y = I.jit(repeated_remainders, backend=backend, tuning=False)(x)
    assert y.is_contiguous()
    torch.testing.assert_close(y, x.permute(3, 2, 1, 0), rtol=0, atol=0)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_partial_output_binding_preserves_storage_and_warmup(backend):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")

    @I.kernel
    def pair(x: I.In[I.f32, (73,)], y: I.Out[I.f32, (73,)], z: I.Out[I.f32, (73,)]):
        y[:] = x[:] + I.f32(1)
        z[:] = -x[:]

    x = torch.arange(73, device="cuda", dtype=torch.float32)
    buf = torch.full_like(x, float("nan"))
    run = I.jit(pair, backend=backend, tuning=False)
    run.warmup(x, outputs=(None, buf))
    assert buf.isnan().all()
    a, b = run(x, None, buf)
    assert b is buf and torch.equal(b, -x)
    next_a, _ = run(x, outputs=(None, buf))
    assert a is not next_a and torch.equal(a, x + 1)
    a, b = run(x, outputs=(buf, None))
    assert a is buf and torch.equal(a, x + 1) and torch.equal(b, -x)
    with pytest.raises(ValueError, match="overlaps"):
        run(x, outputs=(x, None))


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_math_literals_round_once_at_the_declared_precision(backend):
    import math
    from author_value_cases import fixed_normalization
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.linspace(-2, 2, 103, device="cuda")
    expected = x * (math.sqrt(3.0) ** -1) + math.log(2.0 * math.pi)
    actual = I.jit(fixed_normalization, backend=backend, tuning=False)(x)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
