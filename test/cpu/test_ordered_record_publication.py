"""One ordered tensor update and a second publication of the same record."""
import os
import shutil

import numpy as np
import pytest

import intentdsl as I
from compiler_profiles import specialize
from examples.recurrences.paths import _best_paths


@I.kernel
def minimum_walk(increments: I.In[I.f32, ("B", "T", "S")],
                 cost: I.In[I.f32, ("S", "S")],
                 source: I.Out[I.i32, ("B", "T", "S")],
                 result: I.Out[I.f32, ("B", "S")]):
    for b in I.parallel(increments.dim(0)):
        values = increments[b, 0, :]
        source[b, 0, :] = I.full((increments.dim(2),), I.i32(0), dtype=I.i32)
        for t in I.ordered(1, increments.dim(1)):
            distance, key = I.arg_reduce.min(cost[:, :] + values[:, None], axis=0)
            source[b, t, :] = I.cast(key, I.i32)
            values = increments[b, t, :] - distance
        result[b, :] = values


def compile_walk(fn, target, n, *, alias=False, strict=False):
    rows = (13, 7, n)
    cc, root = specialize(target, fn, [rows, (n, n), rows, (13,) if fn is _best_paths else (13, n)])
    options = cc.configuration["exits"][target]["options"]
    if alias:
        options["arguments"][2]["alias_group"] = 0
    if strict:
        options["fpmath_mode"] = "strict"
    with cc.derive({"exits": {target: {"options": options}}}) as compiler:
        return (compiler.compile(root, exit=target, through="cpu@formed", text=True),
                compiler.compile(root, exit=target, through="cpu@vectorized", text=True),
                compiler.compile(root, exit=target))


@pytest.mark.parametrize("fn", [_best_paths, minimum_walk])
@pytest.mark.parametrize("target", ["mojo", "rvv"])
@pytest.mark.parametrize("strict", [False, True])
def test_one_record_per_destination_preserves_the_old_row(fn, target, strict):
    formed, vector, _ = compile_walk(fn, target, 64, strict=strict)
    # The max version alone needs a second reduction for the terminal state.
    assert formed.count(b"iter_args(") == (2 if fn is _best_paths else 1)
    assert formed.count(b"memref.alloca(") == 2
    assert b"kir.sequential_state" in vector
    if target == "mojo":
        assert b"-> (vector<8xf32>, vector<8xindex>)" in vector


def test_overlapping_destination_does_not_distribute_the_sweep():
    formed, _, _ = compile_walk(_best_paths, "mojo", 8, alias=True)
    assert formed.count(b"memref.alloca(") == 0


@pytest.mark.parametrize("target", ["mojo", "rvv"])
@pytest.mark.parametrize("fn", [_best_paths, minimum_walk])
@pytest.mark.parametrize("n,t", [(64, 6), (19, 5), (11, 1)])
def test_column_state_tracks_first_winner_without_reordering(target, fn, n, t):
    if target == "rvv":
        from rvv_support import require_rvv
        require_rvv()
    elif not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    rng = np.random.default_rng(674)
    x = rng.integers(-4, 5, (11, t, n)).astype(np.float32) / 8
    cost = rng.integers(-2, 3, (n, n)).astype(np.float32) / 8
    cost[:, ::3] = 0
    cost[5, 1], cost[7, 1] = np.nan, np.nan
    x[0] = 0
    x[1, 0, :] = -np.inf
    x[2, 0, :] = np.inf
    x[3, 0, 2::4] = np.nan
    x[4, 0, ::2] = -0.
    values = x[:, 0]
    expected = np.zeros_like(x, dtype=np.int32)
    choose = np.argmax if fn is _best_paths else np.argmin
    for j in range(1, t):
        terms = values[:, :, None] + cost
        key = choose(terms, axis=1)
        value = np.take_along_axis(terms, key[:, None, :], axis=1)[:, 0]
        expected[:, j] = key
        values = value + x[:, j] if fn is _best_paths else x[:, j] - value
    if fn is _best_paths:
        key = choose(values, axis=1)
        values = values[np.arange(len(values)), key]
        expected[:, 0, :] = key[:, None]
    out, final = I.jit(fn, backend=target)(x, cost)
    np.testing.assert_array_equal(out, expected)
    np.testing.assert_array_equal(final, values)
    assert np.array_equal(np.signbit(final[values == 0]), np.signbit(values[values == 0]))
