"""Independent trajectories may share SIMD, never a time reduction."""
import json
import os
import shutil

import numpy as np
import pytest

import intentdsl as I


@I.kernel
def crossings(x: I.In[I.f32, ("B", "T", "D")],
              u: I.In[I.f32, ("B", "D")], v: I.In[I.f32, ("B", "D")],
              y: I.Out[I.f32, ("B", "T", "D")],
              final: I.Out[I.f32, ("B", "D")]):
    for b in I.parallel(x.dim(0)):
        for j in I.parallel(x.dim(2)):
            a = u[b, j]
            h = v[b, j]
            for t in I.ordered(x.dim(1)):
                prev = a
                a = (a * 0.5 + x[b, t, j]) - h
                h = I.select(h > prev, h * 0.25, prev * 0.25)
                y[b, t, j] = a
            final[b, j] = h


def render(width, *, steps=64, interval=1, alias=3, regs=32, bits=512, enable=True):
    a = [8, steps, width]
    b = [8, width]
    row = [width, 1]
    stream = [steps * width, width, 1]
    args = [
        dict(shape=a, strides=[interval * s for s in stream], alias_group=0),
        dict(shape=b, strides=row, alias_group=1),
        dict(shape=b, strides=row, alias_group=2),
        dict(shape=a, strides=stream, alias_group=alias),
        dict(shape=b, strides=row, alias_group=4),
    ]
    opts = dict(vector_bits=bits, vector_registers=regs, workers=8, calibration="x86",
                arguments=args, l1_cache_bytes=49152, block_packed_columns=enable)
    with I.Compiler(configuration={"exits": {"mojo": {"options": opts}}}) as cc:
        return json.loads(cc.compile(I.canonical_ir(crossings), exit="mojo"))["source"]


@pytest.mark.parametrize("width", [4096, 4093])
def test_full_and_shifted_streams_are_lane_parallel(width):
    src = render(width)
    # Two seeds and one time-varying input, two writes, one ordered loop.
    assert src.count("unsafe_load[width=16]") == 3 * 16
    assert src.count(".unsafe_store(") == 2 * 16
    assert src.count(".select(") == 16 and src.count(" in range(") == 2
    assert "[unsafe_offset=" not in src
    assert render(width, regs=16).count("unsafe_load[width=16]") == 3 * 8
    assert render(width, steps=8).count("unsafe_load[width=16]") == 3 * 8


@pytest.mark.parametrize("width", [67, 129, 4097])
def test_split_tail_never_overwrites_a_neighbouring_task(width):
    src = render(width)
    assert "masked_load[16]" in src and "masked_store[16]" in src
    assert "[unsafe_offset=" not in src
    if width > 256:
        assert src.count("masked_load[16]") >= 3 * 2


@pytest.mark.parametrize("option", [dict(interval=2), dict(alias=1), dict(enable=False)])
def test_packet_group_requires_independent_unit_step_and_target_support(option):
    assert "unsafe_load[width=16]" not in render(4096, **option)


def test_narrow_register_file_and_clipped_scalar_fallback():
    assert "masked_load[8]" in render(4097, bits=256)
    assert render(4097, regs=4).count("masked_load[16]") == 6
    scalar = render(4097, interval=2)
    assert "masked_load[" not in scalar and scalar.count(" in range(") == 3


@pytest.mark.parametrize("width", [67, 129, 1021, 1024, 4097])
def test_bitwise_trajectories_across_shifted_last_packet(width):
    if not shutil.which(os.environ.get("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    rng = np.random.default_rng(8649)
    x = rng.integers(-7, 8, (9, 13, width)).astype("f") * .125
    u, v = rng.integers(-4, 5, (2, 9, width)).astype("f") * .125
    a, h = u, v
    expected = np.empty_like(x)
    for t in range(x.shape[1]):
        prev = a
        a = (a * .5 + x[:, t]) - h
        h = np.where(h > prev, h * .25, prev * .25)
        expected[:, t] = a
    y, result = I.jit(crossings, backend="mojo", tuning=False)(x, u, v)
    np.testing.assert_array_equal(y.view("u4"), expected.view("u4"))
    np.testing.assert_array_equal(result.view("u4"), h.view("u4"))


@I.kernel
def segmented_sum(x: I.In[I.f32, ("B", "T", "D")],
                  keys: I.In[I.i32, ("B", "T")],
                  alpha: I.In[I.f32, ("B", "T")],
                  y: I.Out[I.f32, ("B", "T", "D")]):
    for n in I.parallel(x.dim(0)):
        for d in I.parallel(x.dim(2)):
            last = I.i32(0)
            v = I.f32(0)
            lag = I.f32(0)
            for i in I.ordered(x.dim(1)):
                group = keys[n, i]
                w = I.select(group == last, alpha[n, i], 0.0)
                old = v
                v = (v - lag) * w + x[n, i, d]
                lag = old
                last = group
                y[n, i, d] = v


@pytest.mark.parametrize("width", [4096, 4097])
def test_shared_metadata_and_delayed_lane_carry(width):
    from compiler_profiles import specialize

    stream = (3, 8, width)
    params = (3, 8)
    cc, ir = specialize("mojo", segmented_sum, [stream, params, params, stream])
    code = json.loads(cc.compile(ir, exit="mojo"))["source"]
    assert code.count("[unsafe_offset=") == 2
    lanes = cc.configuration["exits"]["mojo"]["options"]["vector_bits"] // 32
    assert f"unsafe_load[width={lanes}]" in code or f"masked_load[{lanes}]" in code
    if not shutil.which(os.environ.get("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    rng = np.random.default_rng(307)
    x = rng.integers(-16, 17, stream).astype("f") * .0625
    keys = rng.integers(0, 2, params, dtype="i4")
    alpha = rng.integers(-2, 3, params).astype("f") * .5
    y = I.jit(segmented_sum, backend="mojo", tuning=False)(x, keys, alpha)
    v = lag = np.zeros_like(x[:, 0])
    last = np.zeros(3, "i4")
    for i in range(8):
        w = np.where(keys[:, i] == last, alpha[:, i], 0.)[:, None]
        v, lag = (v - lag) * w + x[:, i], v
        last = keys[:, i]
        np.testing.assert_array_equal(y[:, i], v)
