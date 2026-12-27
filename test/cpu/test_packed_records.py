"""Contract, ownership, publishing and native execution of packed records."""

import json
import math
import os
import shutil

import numpy as np
import pytest

import intentdsl as I
from examples.quantization.packed import decode_rows, encode_blocks, encode_extrema, encode_rows, project_rows, record_product
from rvv_support import require_rvv, vector_options


def facts(shapes):
    return [dict(shape=list(shape), strides=[math.prod(shape[i+1:]) for i in range(len(shape))],
                 alias_group=j) for j, shape in enumerate(shapes)]


def compile_record(backend, shapes):
    machine = vector_options() if backend == "rvv" else dict(vector_bits=512, workers=8, calibration="x86")
    return I.Compiler(configuration={"exits": {backend: {"options": dict(machine, arguments=facts(shapes))}}})


@pytest.mark.parametrize("backend", ["rvv", "mojo"])
@pytest.mark.parametrize("m,n,g", [(1, 1027, 16), (128, 4096, 16), (3, 7, 1)])
def test_product_uses_a_bounded_group_reduction(backend, m, n, g):
    root = I.canonical_ir(record_product)
    with compile_record(backend, [(n, g, 144), (m, g, 292), (m, n)]) as cc:
        owners = cc.compile(root, exit=backend, through="cpu@formed", text=True)
        assert b'"cpu.owner_space"' in owners and b'"cpu.record_product"' in owners
        package = json.loads(cc.compile(root, exit=backend))
        source = package["source"]
        assert "intent_dot_q4_q8" in source
        # Local dot uses bounded groups even when the matrix grows.
        assert source.count("intent_dot_q4_q8") <= 33
        assert "intent_dot_q4_q8" not in package["host"]


@pytest.mark.parametrize("backend", ["rvv", "mojo"])
def test_record_layout_and_mismatched_group_rejection(backend):
    ir = I.canonical_ir(record_product)
    with compile_record(backend, [(3, 2, 144), (2, 2, 292), (2, 3)]) as cc:
        with pytest.raises(I.CompilationError, match="record axes|Q4_K"):
            cc.compile(ir.replace(b"lhs_format = !kir.q4_k", b"lhs_format = !kir.q8_k"),
                       exit=backend, through="kir@canonical")
    with compile_record(backend, [(3, 2, 144), (2, 3, 292), (2, 3)]) as cc:
        with pytest.raises(I.CompilationError, match="reduction axes|dimension|extent|shape"):
            cc.compile(ir, exit=backend)


def local_products(n=4096, stride=1, **options):
    inputs = facts([(n, 16, 144), (1, 16, 292), (1, n)])
    inputs[0]["strides"] = [stride * step for step in inputs[0]["strides"]]
    machine = vector_options(arguments=inputs, **options)
    with I.Compiler(configuration={"exits": {"rvv": {"options": machine}}}) as cc:
        return cc.compile(I.canonical_ir(record_product), exit="rvv",
                          through="rvv@realized", text=True)


@pytest.mark.parametrize("options,tiles,scalar", [
    ({}, 1, 0), ({"record_group": 8}, 2, 0),
    ({"record_group": 1}, 1, 0), ({"record_tiles": False}, 0, 1),
    ({"n": 4099}, 1, 0), ({"n": 4098}, 1, 0), ({"stride": 2}, 0, 1),
    ({"record_group": 4}, 1, 0), ({"record_group": 4, "record_partials": True}, 4, 0),
    ({"record_group": 4, "n": 4099}, 0, 1), ({"record_group": 4, "n": 4098}, 0, 2),
    ({"record_group": 4, "stride": 2}, 0, 4),
    ({"vector_bits": 128, "record_group": 2}, 2, 0),
    ({"vector_bits": 128, "max_lmul_eighths": 32}, 1, 0),
    ({"vector_bits": 128, "max_lmul_eighths": 16}, 1, 0),
    ({"vector_bits": 128, "max_lmul_eighths": 8}, 0, 4),
    ({"vector_bits": 128, "record_tiles": False}, 0, 1),
    ({"vector_bits": 256, "max_lmul_eighths": 32}, 1, 0),
    ({"vector_bits": 256, "max_lmul_eighths": 16}, 1, 0),
    ({"vector_bits": 256, "max_lmul_eighths": 8}, 0, 8),
    ({"vector_bits": 256, "max_lmul_eighths": 32, "record_group": 4}, 0, 4),
])
def test_columns_require_independent_records_and_shared_activation(options, tiles, scalar):
    ir = local_products(**options)
    assert ir.count(b'"rvv_host.task_record_tile"') == tiles
    assert ir.count(b'"rvv_host.task_record_product"') == scalar


@pytest.mark.parametrize("options", [
    {"record_group": 3}, {"record_group": 0}, {"record_tiles": "yes"},
    {"record_tiles": True, "vector_bits": 128, "max_lmul_eighths": 8},
    {"record_tiles": True, "vector_bits": 256, "max_lmul_eighths": 32, "record_group": 4},
    {"record_tiles": True, "vector_bits": 256, "max_lmul_eighths": 8},
    {"record_partials": "enabled"}, {"record_partials": False, "record_group": 1},
    {"record_partials": False, "record_group": 4, "vector_bits": 128},
    {"record_tiles": True, "vector_registers": 16},
])
def test_reject_invalid_record_requests(options):
    with pytest.raises(I.CompilationError, match="record_(tiles|group|partials)"):
        local_products(**options)


def _native(backend):
    if backend == "rvv":
        require_rvv()
    elif not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")


@pytest.mark.parametrize("bits", [128, 256])
def test_packed_group_pair_shares_one_load(bits):
    options = vector_options(vector_bits=bits, arguments=facts([(3, 2, 144), (3, 2, 256)]))
    with I.Compiler(configuration={"exits": {"rvv": {"options": options}}}) as cc:
        pkg = json.loads(cc.compile(I.canonical_ir(decode_rows), exit="rvv"))
    assert "intent_unpack_q4" in pkg["source"]
    assert "intent_unpack_q4" not in pkg["host"]
    code = json.dumps(pkg)
    assert code.count("static inline uint64_t intent_tile_fields(") == 1
    assert "intent_decode_group(lo," in code and "intent_decode_group(hi," in code
    assert "__riscv_vsetvl_e8m1(32 - i)" in code
    low, high = code.index("intent_decode_group(lo,"), code.index("intent_decode_group(hi,")
    assert "__riscv_vse32_v_f32m4(x, a, vl)" in code[low:high]
    assert "__riscv_vsse32_v_f32m4(x," in code[low:high]
    assert "__riscv_vsetvlmax_e8m1() >= 32" in code


@pytest.mark.parametrize("sx,sy", [(1, 1), (2, 3)])
def test_unpack_paired_nibbles_six_bit_factors_and_padding(sx, sy):
    _native("rvv")
    rng = np.random.default_rng(902)
    raw = rng.integers(0, 256, 1 + 3 * 2 * 144 * sx, dtype="u1")
    w = raw[1::sx].reshape(3, 2, 144)
    w[..., :4] = np.array([0.125, 0.25], dtype="<f2").view("u1")
    expected = np.empty((3, 2, 256), dtype="f")
    for j in range(8):
        scale, minimum = w[..., 4 + j % 4], w[..., 8 + j % 4]
        if j < 4:
            scale, minimum = scale & 63, minimum & 63
        else:
            extra = w[..., 8 + j]
            scale = (scale >> 6) * 16 + (extra & 15)
            minimum = (minimum >> 6) * 16 + (extra >> 4)
        start = 16 + 32 * (j // 2)
        q = (w[..., start:start+32] >> (4 * (j % 2))) & 15
        expected[..., 32*j:32*(j+1)] = (
            q * (scale[..., None] * 0.125) - minimum[..., None] * 0.25)
    storage = np.full((3, 2, 256 * sy), -1000, dtype="f")
    out = storage[..., ::sy]
    I.jit(decode_rows, backend="rvv")(w, outputs=(out,))
    np.testing.assert_array_equal(out, expected)
    assert np.all(storage.reshape(-1, sy)[:, 1:] == -1000)


@pytest.mark.parametrize("backend", ["rvv", "mojo"])
@pytest.mark.parametrize("step", [1, 2])
@pytest.mark.parametrize("algorithm", [encode_blocks, encode_extrema])
def test_record_bytes_and_signed_extremum(backend, step, algorithm):
    _native(backend)
    rng = np.random.default_rng(239)
    x = rng.uniform(-1., 1., (5, 256 * step)).astype("f")[:, ::step]
    x[0] = 0
    x[1, :2] = (2., -2.)
    x[2, :2] = (-2., 2.)
    x[3, -1] = -4.
    strongest = x[np.arange(len(x)), np.abs(x).argmax(-1)]
    if algorithm is encode_extrema:
        strongest[1] = -2.
    inv = np.divide(np.float32(-127), strongest, out=np.zeros(5, "f"), where=strongest != 0)
    scale = np.divide(1., inv, out=np.zeros(5, "f"), where=inv != 0)
    codes = np.rint(x * inv[:, None]).clip(-128, 127).astype(np.int8)
    sums = codes.reshape(5, 16, 16).sum(2, dtype="<i2")
    expected = np.concatenate([scale.view("u1").reshape(5, 4), codes.view("u1"), sums.view("u1")], axis=1)
    actual = I.jit(algorithm, backend=backend).run(x)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("backend", ["rvv", "mojo"])
def test_composed_projection_all_columns(backend):
    _native(backend)
    rng = np.random.default_rng(297)
    m, n, g = 3, 19, 3
    w = rng.integers(0, 256, size=(n, g, 144), dtype="u1")
    w[:, :, :4] = np.array([0.03125, 0.015625], dtype="<f2").view("u1")
    x = rng.uniform(-1., 1., (m, g, 256)).astype("f")
    result = I.jit(project_rows, backend=backend)(w, x)
    values = I.jit(decode_rows, backend=backend).run(w)
    records = I.jit(encode_rows, backend=backend).run(x)
    codes = records[..., 4:260].view("i1").astype("d")
    scales = records[..., :4].copy().view("<f4").astype("d")
    expected = (codes * scales).reshape(m, -1) @ values.astype("d").reshape(n, -1).T
    np.testing.assert_allclose(result, expected, rtol=1e-4, atol=3e-3)


def test_packed_widening_extrema_and_unaligned_views():
    _native("rvv")
    kernel = I.jit(record_product, backend="rvv")
    # All six-bit factors are 63. Each signed 32-member dot overflows i16.
    # Separate the weight and activation offsets to exercise both guards.
    for wo, xo in ((0, 0), (1, 0), (0, 1), (3, 1)):
        w = np.full(8 * 144 + wo, 255, "u1")[wo:].reshape(8, 1, 144)
        x = np.empty(2 * 292 + xo, "u1")[xo:].reshape(2, 1, 292)
        w[:, :, :4] = np.array([1.0, 0.5], dtype="<f2").view("u1")
        x[:, :, :4] = np.array([1.0], dtype="<f4").view("u1")
        values = np.array([-128, 127], dtype=np.int32)
        x[..., 4:260].view("i1")[:] = values[:, None, None]
        x[..., 260:].view("<i2")[:] = values[:, None, None] * 16
        expected = (values * 256 * 63 * (15 - 0.5)).astype("f")
        np.testing.assert_array_equal(kernel(w, x), np.broadcast_to(expected[:, None], (2, 8)))


@pytest.mark.parametrize("pad_w,pad_x", [(0, 1), (2, 0), (1, 3)])
def test_record_alignment_may_change_between_consecutive_groups(pad_w, pad_x):
    _native("rvv")
    rng = np.random.default_rng(712)
    w = rng.integers(0, 256, (7, 5, 144 + pad_w), dtype="u1")[..., :144]
    x = rng.integers(0, 256, (3, 5, 292 + pad_x), dtype="u1")[..., :292]
    w[..., :4] = np.array([0.5, -0.125], dtype="<f2").view("u1")
    x[..., :4] = np.array([0.25], dtype="<f4").view("u1")
    plain = {"exits": {"rvv": {"options": {"record_tiles": False}}}}
    ref = I.jit(record_product, backend="rvv", configuration=plain)(w, x)
    got = I.jit(record_product, backend="rvv")(w, x)
    np.testing.assert_array_equal(got, ref)


def test_serialized_record_correction_uses_widened_pairs():
    _native("rvv")
    # A raw record's two signed metadata fields need 17 bits when added.
    # Keep the dot zero so this isolates widening before the bias product.
    w = np.full((4, 1, 144), 255, "u1")
    w[:, :, :4] = np.array([1, 1], dtype="<f2").view("u1")
    x = np.zeros((2, 1, 292), "u1")
    x[:, :, :4] = np.array([1], dtype="<f4").view("u1")
    values = np.array([-32768, 32767], dtype=np.int32)
    x[..., 260:].view("<i2")[:] = values[:, None, None]
    expected = (-values * 16 * 63).astype("f")
    np.testing.assert_array_equal(I.jit(record_product, backend="rvv")(w, x),
                                  np.broadcast_to(expected[:, None], (2, 4)))
