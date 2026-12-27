"""Wide output streams keep their memory and per-lane arithmetic contracts."""
import json
import os
import re
import shutil

import numpy as np
import pytest

import intentdsl as I
from compiler_profiles import specialize
from examples import batched_row_affine, rms_norm


def issue(rows=257, cols=4093, *, alias=False, **options):
    shape = (17, rows, cols)
    cc, ir = specialize("mojo", batched_row_affine, [shape, shape[:2], shape[:2], shape])
    opts = cc.configuration["exits"]["mojo"]["options"]
    opts.update(calibration="x86", vector_bits=512, vector_registers=32, workers=8,
                l3_cache_bytes=104 << 20)
    opts.update(options)
    if alias:
        opts["arguments"][-1]["alias_group"] = 0
    return cc.derive({"exits": {"mojo": {"options": opts}}}), ir


def test_aligned_publication_is_local_to_the_exit():
    cc, ir = issue()
    slow, _ = issue(streaming_stores=False)
    before = cc.compile(ir, exit="mojo", through="mojo@realized", text=True)
    assert before == slow.compile(ir, exit="mojo", through="mojo@realized", text=True)
    after = cc.compile(before, exit="mojo", after="mojo@realized", through="mojo@callable", text=True)
    assert after.count(b'"mojo_row.stream_store"') == after.count(b'"mojo_row.stream_fence"') == 1
    assert after.count(b'"mojo_row.stream_head"') == 1
    assert after.count(b'"mojo_row.store_scalar"') == 2
    assert b'intent.implementation = "exits/mojo::stream-f32"' in after
    code = json.loads(cc.compile(ir, exit="mojo"))["source"]
    assert "non_temporal=True, alignment=64" in code and "& 63) == 0:" in code
    assert code.count("llvm.x86.sse.sfence") == 1 and code.index("sfence") > code.index("unsafe_store")
    damaged = re.sub(rb'(?m)^.*"mojo_row.stream_fence".*\n', b"", after)
    assert damaged != after
    for target, image in [(cc, damaged), (slow, after)]:
        with pytest.raises(I.CompilationError, match="streaming|stream-f32"):
            target.compile(image, exit="mojo", after="mojo@callable")


@pytest.mark.parametrize("opts", [
    dict(alias=True), dict(rows=2), dict(vector_bits=256, vector_registers=16),
    dict(l3_cache_bytes=0), dict(streaming_stores=False), dict(arch="aarch64"),
])
def test_cached_path_for_alias_short_or_unavailable_stream(opts):
    cc, ir = issue(**opts)
    src = json.loads(cc.compile(ir, exit="mojo"))["source"]
    assert "non_temporal" not in src and "sfence" not in src


def test_aligned_rows_and_reduction_epilogues_need_no_scalar_prologue():
    x = (8192, 4096)
    cc, _ = specialize("mojo", rms_norm, [x, (4096,), x, None, None])
    ir = I.canonical_ir(rms_norm, dimensions={"Element": "f32", "*M": (x[0],)})
    with cc.derive({"exits": {"mojo": {"options": {
            "workers": 8, "vector_bits": 512, "vector_registers": 32,
            "calibration": "x86", "l3_cache_bytes": 104 << 20}}}}) as c:
        body = c.compile(ir, exit="mojo", through="mojo@callable", text=True)
    assert b"mojo_row.stream_store" in body and b"mojo_row.stream_head" not in body


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("cols", [511, 512])
def test_cached_call_rechecks_displaced_views_and_every_tail(monkeypatch, cols):
    from intentdsl.runtime.mojo.binding import target
    if target.discover(tuple(sorted(os.sched_getaffinity(0))))[1] != 512:
        pytest.skip("requires AVX-512 streaming stores")
    profile = target.machine_profile

    def compact(*args):
        return dict(profile(*args), l3_cache_bytes=4096)

    monkeypatch.setattr(target, "machine_profile", compact)
    shape = (3, 33, cols)
    rng = np.random.default_rng(316)
    source = rng.integers(-16, 16, size=np.prod(shape) + 1).astype(np.float32)[1:].reshape(shape)
    scale, bias = (rng.integers(-8, 8, size=shape[:2]).astype(np.float32) for _ in range(2))
    expected = source * scale[..., None] + bias[..., None]
    source[0, 0, 0:3] = (np.nan, np.inf, -np.inf)
    scale[0, 0] = 1
    expected[0, 0] = source[0, 0] + bias[0, 0]
    fn = I.jit(batched_row_affine, backend="mojo")
    buffer = np.empty(source.size + 34, dtype=np.float32)
    for shift in range(1, 17):
        buffer.fill(1001)
        out = buffer[shift:shift + source.size].reshape(shape)
        call = fn.prepare(source, scale, bias, outputs=(out,))
        assert "sfence" in call.artifact.data["source"]
        call.execute()
        np.testing.assert_array_equal(out, expected)
        assert (buffer[:shift] == 1001).all()
        assert (buffer[shift + source.size:] == 1001).all()
