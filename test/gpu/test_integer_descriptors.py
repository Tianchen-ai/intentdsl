"""Mixed-width descriptors for byte products with word-valued publications."""
import json

import intentdsl as I
import pytest

from compiler_profiles import profile, specialize
from examples import int8_gemm


@I.kernel
def dot_only(lhs: I.In[I.i8, ("M", "K")], rhs: I.In[I.i8, ("K", "N")],
             dst: I.Out[I.i32, ("M", "N")]):
    dst[:, :] = I.contract(lhs[:, :], rhs[:, :], axes=((1,), (0,)), acc=I.i32)


def test_rectangular_product_without_bias_has_the_same_transfer_contract():
    m, n, k = 577, 384, 768
    cc, ir = specialize("triton", dot_only, [(m, k), (k, n), (m, n)])
    cfg = profile("triton")
    options = cfg["exits"]["triton"]["options"]
    options.pop("host_descriptors")
    options.update(host_descriptor_abi=True, l2_cache_bytes=50 << 20)
    with cc.derive(cfg) as target:
        image, report = target.compile(ir, exit="triton", explain=True)
    assert {arg["slot"] for arg in json.loads(image)["host_descriptors"]} == {0, 1, 2}
    terms = next(e["details"]["terms"] for e in report["events"]
                 if e["action"] == "candidate" and e["details"]["candidate"] == "128x128x64")
    assert terms["input_footprint"]["value"] == (m+n)*k
    assert terms["output_bytes"]["value"] == m*n*4
    assert terms["operand_bytes"]["value"] == 5*3*256*k


def program(sm=90, *, extent=2048, depth=2048, pitch=None, explain=False, **kwargs):
    shapes = [(extent, depth), (depth, extent), (extent,), (extent, extent)]
    cc, ir = specialize("triton", int8_gemm, shapes)
    cfg = profile("triton", sm)
    options = cfg["exits"]["triton"]["options"]
    options.pop("host_descriptors")
    args = cc.configuration["exits"]["triton"]["options"]["arguments"]
    if pitch is not None:
        args[1]["strides"][0] = pitch
    options.update(arguments=args, host_descriptor_abi=True)
    options.update(kwargs)
    with cc.derive(cfg) as compiler:
        if explain:
            image, report = compiler.compile(ir, exit="triton", explain=True)
            return json.loads(image), {
                e["details"]["candidate"]: e["details"] for e in report["events"]
                if e["action"] == "candidate" and "terms" in e["details"]
            }
        return json.loads(compiler.compile_runtime(ir, exit="triton")[0])


@pytest.mark.parametrize("sm", [90, 120])
def test_integer_descriptor_slots_keep_the_vector_pointer(sm):
    bound = program(sm)
    device = program(sm, host_descriptors=False)
    assert bound["grid"] == device["grid"] and bound["rows"] == device["rows"]
    assert bound["abi"] == device["abi"]
    assert {b["slot"] for b in bound["host_descriptors"]} == {0, 1, 3}
    for arg in bound["host_descriptors"]:
        size = 4 if arg["slot"] == 3 else 1
        assert arg["strides"][-1] == 1 and arg["strides"][0] * size % 16 == 0
    assert "tl.make_tensor_descriptor(" not in bound["source"]
    assert device["source"].count("tl.make_tensor_descriptor(") == 3
    for p in (bound, device):
        assert p["source"].count("tl.dot(") == 1
        assert "out_dtype=tl.int32" in p["source"] and "tl.load(" in p["source"]


@pytest.mark.parametrize("kw,absent", [
    (dict(host_descriptor_abi=False), {0, 1, 3}),
    (dict(allow_tma=False), {0, 1, 3}),
    (dict(matrix_descriptors=False), {0, 1, 3}),
    (dict(extent=520), {1}),
    (dict(depth=520), {0}),
    (dict(pitch=2064), {1}),
])
def test_integer_layout_requires_real_byte_alignment_and_exact_pitch(kw, absent):
    slots = {b["slot"] for b in program(**kw).get("host_descriptors", [])}
    assert not slots & absent


def test_staged_byte_product_accounts_for_a_single_launch_and_word_output():
    n = 2048
    data, candidates = program(explain=True, l2_cache_bytes=50 << 20)
    assert data["grid"] == [16, 16, 1]
    launches = []
    for tile, stages, slots in (("64x128x64", 5, 2), ("128x128x64", 3, 2),
                                ("128x256x64", 4, 1)):
        m, w, k = map(int, tile.split("x"))
        row = candidates[tile]
        values = {key: v["value"] for key, v in row["terms"].items()}
        jobs = (n // m) * (n // w)
        assert values["input_footprint"] == 2 * n**2
        assert values["operand_bytes"] == jobs * (m + w) * n
        assert values["output_bytes"] == 4 * n**2
        assert values["accumulator_words"] == m * w
        assert values["matrix_stage_bytes"] == max(stages * (m + w) * k, m*w*4)
        assert values["matrix_resident_ctas"] == slots
        assert values["matrix_reuse_utilization"] == pytest.approx(min(jobs/132, slots)/2)
        assert 0 <= values["matrix_hidden_ns"] <= min(
            values["matrix_issue_ns"], values["matrix_repeated_ns"])
        if slots == 1:
            assert values["matrix_hidden_ns"] == 0
        launches.append(row["predicted_ns"] - values["matrix_cold_ns"] -
                        values["matrix_repeated_ns"] - values["matrix_issue_ns"] +
                        values["matrix_hidden_ns"])
    assert launches[0] > 0 and launches == pytest.approx([launches[0]] * 3)
    assert candidates["128x128x64"]["predicted_ns"] < candidates["128x256x64"]["predicted_ns"]


@pytest.mark.parametrize("n", [128, 512])
def test_deeper_panels_save_issue_work_at_fixed_traffic(n):
    _, rows = program(explain=True, l2_cache_bytes=50 << 20, extent=n, depth=n)
    narrow, wide = (rows[f"32x64x{k}"]["terms"] for k in (32, 64))
    assert narrow["operand_bytes"] == wide["operand_bytes"]
    assert narrow["matrix_issue_ns"]["value"] > wide["matrix_issue_ns"]["value"]
    assert ("matrix_reuse_utilization" in wide) == (n == 512)


def test_resource_pressure_and_grid_underfill_are_separate_from_host_binding():
    def price(**options):
        _, rows = program(explain=True, l2_cache_bytes=50 << 20, **options)
        return {k: v["value"] for k, v in rows["128x128x64"]["terms"].items()}

    default = price()
    assert price(host_descriptors=False) == default
    assert price(registers=32768)["matrix_resident_ctas"] == 1
    assert price(dynamic_shared_per_block=98304)["matrix_resident_ctas"] == 1
    short = price(extent=512, depth=512)
    assert short["matrix_resident_ctas"] == default["matrix_resident_ctas"]
    assert short["matrix_reuse_utilization"] < default["matrix_reuse_utilization"]


@pytest.mark.parametrize("options", [
    dict(sm=120), dict(allow_tma=False), dict(matrix_descriptors=False),
    dict(pitch=2064), dict(depth=520), dict(extent=520),
    dict(l2_cache_bytes=8 << 20), dict(depth=128, extent=128),
])
def test_no_reuse_for_unproven_or_unamortized_transfers(options):
    _, rows = program(explain=True, **{"l2_cache_bytes": 50 << 20, **options})
    terms = rows["128x128x64"]["terms"]
    assert "matrix_reuse_utilization" not in terms


def test_word_bias_and_substituted_integer_output_on_device():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("triton.tools.tensor_descriptor")
    gen = torch.Generator().manual_seed(311)
    a = torch.randint(-128, 128, (257, 512), generator=gen, dtype=torch.int8)
    b = torch.randint(-128, 128, (512, 256), generator=gen, dtype=torch.int8)
    bias = torch.arange(-128, 128, dtype=torch.int32)
    ref = a.int() @ b.int() + bias
    args = a.cuda(), b.cuda(), bias.cuda()
    for host in (False, True):
        cfg = {"exits": {"triton": {"options": {"host_descriptors": host}}}}
        kernel = I.jit(int8_gemm, backend="triton", configuration=cfg)
        for offset in (0, 8):
            buf = torch.full((257 * 256 + 16,), -9, dtype=torch.int32, device="cuda")
            out = buf[offset:offset+257*256].view(257, 256)
            call = kernel.prepare(*args, outputs=(out,))
            if host:
                assert {b["slot"] for b in call.artifact.data["host_descriptors"]} == {0, 1, 3}
            call.execute()
            torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)
            assert (buf[:offset] == -9).all() and (buf[offset+257*256:] == -9).all()
