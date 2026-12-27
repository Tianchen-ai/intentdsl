"""Record-local VNNI selection, independent of output grouping and author names."""
import json
import os
import shutil

import numpy as np
import pytest

import intentdsl as I
from examples.quantization.packed import record_product
from test_packed_records import facts


def config(stride=1, **overrides):
    views = facts([(128, 5, 144), (3, 5, 292), (3, 128)])
    views[1]["strides"] = [stride * n for n in views[1]["strides"]]
    opts = dict(vector_bits=512, vector_registers=32, grouped_i8=True, workers=8,
                calibration="x86", arguments=views)
    opts.update(overrides)
    return I.Compiler(configuration={"exits": {"mojo": {"options": opts}}})


@pytest.mark.parametrize("opts,native", [
    ({}, True), ({"vector_bits": 256}, False), ({"record_vnni": False}, False),
    ({"stride": 2}, False), ({"grouped_i8": False}, False),
    ({"vector_registers": 8}, False),
])
def test_vnni_requires_contiguous_byte_fields_and_a_native_dot(opts, native):
    with config(**opts) as c:
        ir = c.compile(I.canonical_ir(record_product), exit="mojo", through="mojo@realized", text=True)
        assert (b"exits/mojo::record-vnni" in ir) == native
        assert (b"exits/mojo::record-widened" in ir) != native
        src = json.loads(c.compile(ir, exit="mojo", after="mojo@realized"))["source"]
        assert ("llvm.x86.avx512.vpdpbusd.512" in src) == native
        assert ("llvm.x86.avx512.vpdpwssd.512" in src) == native
        assert ("llvm.x86.avx512.pmaddubs.w.512" in src) == native
        assert ("llvm.x86.avx2.pmadd.wd" in src) == native
        if native:
            bad = ir.replace(b"activation_step = 1", b"activation_step = 2")
            assert bad != ir
            with pytest.raises(I.CompilationError, match="record dot|implementation"):
                c.compile(bad, exit="mojo", after="mojo@realized")


def test_paired_words_require_native_byte_support_on_every_worker():
    ir = I.canonical_ir(record_product)
    with config(avx512_bw=True, record_group=1) as paired, config(avx512_bw=False) as plain, config(
        avx512_bw=True, record_pairs=False
    ) as disabled:
        a = paired.compile(ir, exit="mojo", through="mojo@realized", text=True)
        assert b"exits/mojo::record-vnni-pairs" in a
        assert " = intent_dot_q4_q8_pairs[" in json.loads(paired.compile(ir, exit="mojo"))["source"]
        for other in (plain, disabled):
            b = other.compile(ir, exit="mojo", through="mojo@realized", text=True)
            assert b"exits/mojo::record-vnni" in b and b"record-vnni-pairs" not in b
            with pytest.raises(I.CompilationError, match="AVX-512BW|implementation"):
                other.compile(a, exit="mojo", after="mojo@realized")


@pytest.mark.parametrize("group", [1, 4])
def test_record_group_does_not_change_with_the_byte_product(group):
    views = facts([(4096, 16, 144), (1, 16, 292), (1, 4096)])
    outer = []
    for pairs in (True, False):
        with config(arguments=views, avx512_bw=True, record_pairs=pairs, record_group=group) as c:
            code, report = c.compile(I.canonical_ir(record_product), exit="mojo", explain=True)
            outer.append(next(d["structure"] for d in report["decisions"]
                              if d["family"].endswith("::ordered-owners")))
            fun = "intent_dot_q4_q8_pairs" if pairs else "intent_dot_q4_q8_vnni"
            source = json.loads(code)["source"]
            joint = pairs and group == 4
            assert source.count(" = intent_dot_q4_q8_quad(") == int(joint)
            assert source.count(" = " + fun + "[") == (0 if joint else group)
    assert outer[0] == outer[1]
    assert outer[0].startswith("grain-" if group == 1 else "shared-")


def test_four_record_contraction_requires_joint_layout_and_registers():
    views = facts([(4096, 16, 144), (1, 16, 292), (1, 4096)])
    ir = I.canonical_ir(record_product)
    with config(arguments=views, avx512_bw=True, record_group=4) as c:
        joint = c.compile(ir, exit="mojo", through="mojo@realized", text=True)
        assert joint.count(b'"mojo_row.record_quad"') == 1
        assert b'exits/mojo::record-vnni-quad' in joint
        assert b'"mojo_row.record_product"' not in joint
        bad = joint.replace(b"weight_step = 1", b"weight_step = 2")
        assert bad != joint
        with pytest.raises(I.CompilationError, match="record dot|implementation"):
            c.compile(bad, exit="mojo", after="mojo@realized")
    for limit in (dict(record_group=2), dict(vector_registers=24)):
        with config(arguments=views, avx512_bw=True, **limit) as c:
            with pytest.raises(I.CompilationError, match="record quad|implementation"):
                c.compile(joint, exit="mojo", after="mojo@realized")
    for slot in (0, 1):
        views = facts([(4096, 16, 144), (1, 16, 292), (1, 4096)])
        views[slot]["strides"] = [2 * s for s in views[slot]["strides"]]
        with config(arguments=views, avx512_bw=True) as c:
            source = json.loads(c.compile(ir, exit="mojo"))["source"]
            assert " = intent_dot_q4_q8_quad(" not in source
            assert " = intent_dot_q4_q8[" in source


@pytest.mark.parametrize("opts", [
    dict(record_group=3), dict(record_group=4, vector_registers=16),
    dict(record_group=0), dict(record_pairs=True, avx512_bw=False),
])
def test_explicit_record_controls_reject_unsupported_targets(opts):
    with pytest.raises((I.CompilationError, ValueError), match="record_group|record_pairs"):
        with config(**opts) as c:
            c.compile(I.canonical_ir(record_product), exit="mojo")


@pytest.mark.parametrize("registers,limit", [(32, 4), (24, 2), (16, 1)])
def test_schedule_reserves_registers_for_concurrent_record_partials(registers, limit):
    with config(vector_registers=registers) as c:
        ir, report = c.compile(I.canonical_ir(record_product), exit="mojo",
                               through="cpu@formed", text=True, explain=True)
        widths = [int(r["details"]["candidate"].split("x", 1)[1].split("-")[0])
                  for r in report["events"] if r["action"] == "candidate"
                  and r["details"]["candidate"].startswith("shared-")]
        assert max(widths, default=1) == limit
        assert b"cpu.record_product" in ir


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("stride", [1, 2])
def test_byte_offsets_signed_extrema_and_lane_order(stride):
    rng = np.random.default_rng(600)
    def raw(n, width):
        return rng.integers(0, 256, (n, 3, stride*width+1), "u1")[..., 1::stride]
    w, x = raw(53, 144), raw(7, 292)
    w[..., :4] = np.array([1., 1.], "<f2").view("u1")
    x[..., :4] = np.array([1.], "<f4").view("u1")
    w[0, :, 4:] = 255
    x[:2, :, 4:260] = np.array([128, 127], "u1")[:, None, None]
    x[:2, :, 260:] = np.broadcast_to(
        np.array([-32768, 32767], "<i2")[:, None], (2, 16)).copy().view("u1")[:, None]
    cfg = {"exits": {"mojo": {"options": {"record_vnni": False}}}}
    plain = I.jit(record_product, backend="mojo", configuration=cfg)(w, x)
    got = I.jit(record_product, backend="mojo")(w, x)
    prior = I.jit(record_product, backend="mojo", configuration={
        "exits": {"mojo": {"options": {"record_pairs": False}}}
    })(w, x)
    np.testing.assert_array_equal(got, plain)
    np.testing.assert_array_equal(prior, plain)
    for i, (v, bias) in enumerate([(-128, -32768), (127, 32767)]):
        assert got[i, 0] == 3 * 63 * (256 * 15 * v - 16 * bias)


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
def test_pair_products_stay_inside_their_scale_and_bias_fields():
    # Give the low and high nibbles distinct signed inputs and factors.
    # Each of the 8 scale groups can independently reach its upper bound.
    w = np.zeros((8, 1, 144), dtype="u1")
    x = np.zeros((2, 1, 292), dtype="u1")
    w[..., :4] = np.array([1., 1.], "<f2").view("u1")
    x[..., :4] = np.array([1.], "<f4").view("u1")
    x[0, 0, 4:260] = np.tile(np.repeat([128, 127], 32), 4)
    x[1, 0, 4:260] = np.tile([128, 127], 128)
    bias = np.array([[-32768, -32768], [32767, -32768]], "<i2")
    x[:, 0, 260:] = np.tile(bias, (1, 8)).view("u1")
    w[..., 16:] = 255
    for i in range(8):
        if i < 4:
            w[i, 0, 4+i] = w[i, 0, 8+i] = 63
        else:
            w[i, 0, i] = w[i, 0, 4+i] = 192
            w[i, 0, 8+i] = 255
    got = I.jit(record_product, backend="mojo")(w, x)
    for i in range(8):
        code = 127 if i % 2 else -128
        assert got[0, i] == 63 * (32 * 15 * code + 65536)
        assert got[1, i] == 63 * (16 * 15 * (-128 + 127) + 1)


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
def test_quads_preserve_group_order_unequal_scales_and_unaligned_addresses():
    from intentdsl.runtime.mojo.binding.target import discover

    _, bits, flags = discover(tuple(sorted(os.sched_getaffinity(0))))
    if bits != 512 or not flags["grouped_i8"] or not flags["avx512_bw"]:
        pytest.skip("requires AVX-512 VNNI, BW and AVX2")
    rng = np.random.default_rng(709)
    # Unaligned record origins, independent FP16 multipliers, full signed
    # correction range and seven FP32 updates of different magnitudes.
    w = rng.integers(256, size=(1024, 7, 147), dtype="u1")[..., 1:145]
    x = rng.integers(256, size=(3, 7, 295), dtype="u1")[..., 1:293]
    w[..., :4] = rng.normal(size=(1024, 7, 2)).astype("<f2").view("u1")
    x[..., :4] = rng.normal(size=(3, 7, 1)).astype("<f4").view("u1")
    x[0, :, 260:] = np.full(16, -32768, "<i2").view("u1")
    x[1, :, 260:] = np.full(16, 32767, "<i2").view("u1")

    def project(group):
        cfg = {"exits": {"mojo": {"options": {"record_group": group}}}}
        return I.jit(record_product, backend="mojo", tuning=False, configuration=cfg).prepare(w, x)

    joint = project(4)
    assert " = intent_dot_q4_q8_quad(" in joint.artifact.data["source"]
    single = project(1)
    joint.execute()
    single.execute()
    np.testing.assert_array_equal(joint.result().view("u4"), single.result().view("u4"))
