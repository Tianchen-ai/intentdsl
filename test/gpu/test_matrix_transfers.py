"""Descriptor transfer choices must be independent of projection sharing."""

import json

import intentdsl as I
import pytest

from compiler_profiles import profile, specialize
from examples.linalg.layouts import gated_dual_gemm
from examples.linalg.ops import batched_gemm, gemm
from examples import gemm_nt


@pytest.mark.parametrize("backend", ["triton", "cutile"])
@pytest.mark.parametrize("pitch", [769, 772, 776])
def test_native_panel_load_width_uses_pitch_not_extent(backend, pitch):
    shapes = [(1025, 769), (1537, 769), (1025, 1537)]
    cc, ir = specialize(backend, gemm_nt, shapes)
    cfg = profile(backend, 90)
    args = [dict(shape=list(shape), strides=[pitch if i < 2 else shape[1], 1],
                 alias_group=i) for i, shape in enumerate(shapes)]
    cfg["exits"][backend]["options"].update(arguments=args, l2_cache_bytes=52428800, allow_tma=True)
    with cc.derive(cfg) as kernel:
        _, report = kernel.compile(ir, exit=backend, explain=True)
    rows = [e["details"] for e in report["events"] if e["action"] == "candidate"
            and e["family"].endswith("::contraction") and not e["details"]["eliminated"]]
    selected = next(r for r in rows if r["selected"])
    if pitch == 776:
        assert all("narrow_load_issue_ns" not in r["terms"] for r in rows)
        assert selected["candidate"] == "128x128x64"
    else:
        for row in rows:
            terms = row["terms"]
            assert terms["narrow_load_issue_ns"]["value"] > 0
            assert terms["lhs_packet_elements"]["value"] == (4 if pitch == 772 else 1)
            assert terms["rhs_packet_elements"] == terms["lhs_packet_elements"]
        if pitch == 769:
            assert selected["terms"]["output_tiles"]["value"] > 132


def hopper_wave(m, n, k, **options):
    cc, ir = specialize("cutile", gemm, [(m, k), (k, n), (m, n)])
    cfg = profile("cutile", 90)
    cfg["exits"]["cutile"]["options"].update(options)
    with cc.derive(cfg) as kernel:
        code, report = kernel.compile(ir, exit="cutile", explain=True)
    candidates = {e["details"]["candidate"]: e["details"] for e in report["events"]
                  if e["action"] == "candidate" and e["family"].endswith("::contraction")}
    return json.loads(code), candidates


@pytest.mark.parametrize("m,n,k,width", [
    (2048, 2048, 2048, 256), (2048, 3072, 2048, 128), (4096, 14336, 4096, 256),
])
def test_complete_ctas_trade_panel_revisits_for_wave_fill(m, n, k, width):
    code, rows = hopper_wave(m, n, k)
    assert rows[f"128x{width}x64"]["selected"]
    narrow, wide = (rows[key]["terms"] for key in ("128x128x64", "128x256x64"))
    assert narrow["input_footprint"]["value"] == wide["input_footprint"]["value"] == 2*k*(m+n)
    assert wide["wave_panel_bytes"]["value"] < narrow["wave_panel_bytes"]["value"]
    if width == 128:
        assert wide["wave_mma_ns"]["value"] > narrow["wave_mma_ns"]["value"]
    else:
        assert code["rows"][0]["native"]["num_worker_warps"] == 8
        assert code["source"].count("ct.mma(") == 1
        assert code["grid"][:2] == [m//128, n//256]


@pytest.mark.parametrize("opts", [
    dict(registers=32768), dict(allow_tma=False), dict(max_threads=128),
    dict(dynamic_shared_per_block=65536),
])
def test_wide_panel_needs_both_worker_groups_and_staging(opts):
    _, candidates = hopper_wave(2048, 2048, 2048, **opts)
    assert "128x256x64" not in candidates


def test_wide_panel_is_not_a_fringe_implementation():
    for dims in ((2047, 2048, 2048), (2048, 1920, 2048), (2048, 2048, 2064)):
        _, candidates = hopper_wave(*dims)
        assert "128x256x64" not in candidates


def source(share, *, tma=True, **controls):
    w = (4096, 512)
    cc, ir = specialize("triton", gated_dual_gemm, [(4096, 4096), w, w, w])
    cfg = profile("triton", 90)
    cfg["exits"]["triton"]["options"].update(allow_tma=tma, **controls)
    cfg["nodes"] = {"block": {
        "decisions": {"levels/execution/block::contraction": {"candidate": "64x32x32"}},
        "optimizations": {"levels/execution/block::shared-input": share},
    }}
    with cc.derive(cfg) as c:
        return json.loads(c.compile_runtime(ir, exit="triton")[0])["source"]


@pytest.mark.parametrize("share", [True, False])
def test_matrix_descriptor_choice_only_restricts_legal_devices(share):
    automatic = source(share, host_descriptors=False)
    host = source(share, host_descriptors=True)
    plain = source(share, matrix_descriptors=False)
    assert "tl.make_tensor_descriptor" in automatic
    assert "tl.make_tensor_descriptor" not in host
    assert host.count(".load([") == automatic.count(".load([") == 4 - share
    assert "tl.make_tensor_descriptor" not in plain
    assert plain.count("tl.load(") == 4 - share
    assert plain.count("tl.dot(") == automatic.count("tl.dot(") == 2
    assert "tl.make_tensor_descriptor" not in source(share, tma=False, matrix_descriptors=True)


def test_matrix_descriptor_option_is_boolean():
    with pytest.raises(I.CompilationError, match="matrix_descriptors must be a boolean"):
        source(True, matrix_descriptors=1)


def direct(sm=90, *, host=None, abi=True, dtype="bf16", shape=(1024, 768, 2048)):
    m, n, k = shape
    cc, _ = specialize("triton", gemm, [(m, k), (k, n), (m, n)])
    ir = I.canonical_ir(gemm, dimensions={"Element": dtype})
    cfg = profile("triton", sm)
    opts = cfg["exits"]["triton"]["options"]
    opts.pop("host_descriptors")
    opts["host_descriptor_abi"] = abi
    if host is not None:
        opts["host_descriptors"] = host
    with cc.derive(cfg) as c:
        return json.loads(c.compile_runtime(ir, exit="triton")[0])


@pytest.mark.parametrize("sm", [90, 120])
@pytest.mark.parametrize("dtype", ["f16", "bf16"])
def test_matrix_host_slots_keep_the_same_tile_and_address_class(sm, dtype):
    enabled = direct(sm, dtype=dtype)
    device = direct(sm, dtype=dtype, host=False)
    missing = direct(sm, dtype=dtype, abi=False)
    assert enabled["rows"] == device["rows"] == missing["rows"]
    assert enabled["grid"] == device["grid"] == missing["grid"]
    assert enabled["matrix_views"] and enabled["native_views"] == {}
    assert {x["slot"] for x in enabled["host_descriptors"]} == {0, 1, 2}
    assert "tl.make_tensor_descriptor" not in enabled["source"]
    assert device["source"].count("tl.make_tensor_descriptor") == 3
    assert missing["source"] == device["source"]


@pytest.mark.parametrize("sm", [90, 120])
@pytest.mark.parametrize("abi,host", [(True, None), (False, None), (True, False)])
def test_direct_batch_preserves_the_physical_rank_and_stride(sm, abi, host):
    shapes = [(7, 256, 512), (7, 512, 384), (7, 256, 384)]
    cc, ir = specialize("triton", batched_gemm, shapes)
    cfg = profile("triton", sm)
    opts = cfg["exits"]["triton"]["options"]
    opts.pop("host_descriptors")
    opts["host_descriptor_abi"] = abi
    if host is not None:
        opts["host_descriptors"] = host
    with cc.derive(cfg) as compiler:
        pkg = json.loads(compiler.compile_runtime(ir, exit="triton")[0])
    if not abi or host is False:
        assert not pkg.get("host_descriptors")
        assert pkg["source"].count("tl.make_tensor_descriptor(") == 3
        return
    assert sorted(x["slot"] for x in pkg["host_descriptors"]) == [0, 1, 2]
    for binding in pkg["host_descriptors"]:
        b, m, n = shapes[binding["slot"]]
        assert binding["shape"] == [b, m, n]
        assert binding["block_shape"][0] == 1
        assert binding["strides"] == [m * n, n, 1]
    assert "tl.make_tensor_descriptor(" not in pkg["source"]


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("sm", [90, 120])
@pytest.mark.parametrize("batches,m,n,k", [(32, 512, 512, 1024), (13, 768, 384, 512)])
def test_batch_wave_supply_respects_shared_panels(target, sm, batches, m, n, k):
    shapes = [(batches, m, k), (batches, k, n), (batches, m, n)]
    cc, ir = specialize(target, batched_gemm, shapes)
    cfg = profile(target, sm)
    opts = cfg["exits"][target]["options"]
    opts["l2_cache_bytes"] = (50 if sm == 90 else 96) << 20
    with cc.derive(cfg) as c:
        _, report = c.compile(ir, exit=target, through="block@decided", explain=True)
    candidates = [e["details"] for e in report["events"] if e["action"] == "candidate"
                  and "wave_panel_bytes" in e["details"].get("terms", {})]
    assert candidates
    for row in candidates:
        tm, tn, tk = map(int, row["candidate"].split("x"))
        if m % tm or n % tn or k % tk:
            continue
        count = batches * (m // tm) * (n // tn)
        sms = opts["sm_count"]
        actual = 0
        for start in range(0, count, sms):
            ids = range(start, min(start + sms, count))
            a = {(i // ((m // tm) * (n // tn)), i % (m // tm)) for i in ids}
            b = {i // (m // tm) for i in ids}
            actual += 2 * k * (len(a) * tm + len(b) * tn)
        values = {key: item["value"] for key, item in row["terms"].items()}
        assert values["input_footprint"] == 2 * batches * k * (m + n)
        assert actual <= values["wave_panel_bytes"] <= values["operand_bytes"]
        assert values["matrix_panel_waves"] == ((count + sms - 1) // sms) * (k // tk)
        assert "sync" not in row["machine_versions"]


@pytest.mark.parametrize("shared,stages", [(0, 4), (102400, 3), (163840, 4)])
def test_batch_pipeline_uses_the_device_residency_limit(shared, stages):
    cc, ir = specialize("triton", batched_gemm,
                        [(32, 512, 1024), (32, 1024, 512), (32, 512, 512)])
    cfg = profile("triton", 120)
    cfg["exits"]["triton"]["options"].update(
        l2_cache_bytes=96 << 20, shared_per_sm=shared)
    with cc.derive(cfg) as c:
        pkg = json.loads(c.compile_runtime(ir, exit="triton")[0])
    assert pkg["grid"] == [8, 8, 32]
    assert pkg["rows"][0]["native"] == {"num_warps": 4, "num_stages": stages}


@pytest.mark.parametrize("reason", ["stride", "capacity"])
def test_batch_reuse_needs_physical_evidence(reason):
    cc, ir = specialize("triton", batched_gemm, [(3, 256, 512), (3, 512, 384), (3, 256, 384)])
    cfg = profile("triton", 120)
    opts = cfg["exits"]["triton"]["options"]
    args = cc.configuration["exits"]["triton"]["options"]["arguments"]
    opts.update(l2_cache_bytes=4096 if reason == "capacity" else 96 << 20, arguments=args)
    if reason == "stride":
        args[1]["strides"][0] += 128
    with cc.derive(cfg) as c:
        _, report = c.compile(ir, exit="triton", through="block@decided", explain=True)
    assert all(e["details"].get("bottleneck") != "dense batched matrix waves"
               for e in report["events"] if e["action"] == "candidate")


def test_matrix_binding_checks_actual_storage_and_rebinds_publication():
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton.tools.tensor_descriptor")
    from intentdsl.runtime.triton.launch.call import Artifact

    package = direct()
    dims = ((1024, 2048), (2048, 768), (1024, 768))
    views = tuple(torch.empty(shape, dtype=torch.bfloat16) for shape in dims)
    call = Artifact(package).bind(views, (views[-1],), torch.device("cpu"), dims[-1], None)
    assert all(d.base is t for d, t in zip(call.flat, views, strict=True))
    spare = torch.empty_like(views[-1])
    assert call.flatten((*views[:-1], spare))[-1].base is spare
    with pytest.raises(ValueError, match="slot 2"):
        call.flatten((*views[:-1], spare.T))
    package["native_views"] = {"2": [1024, 768]}
    with pytest.raises(ValueError, match="direct-view"):
        Artifact(package).bind(views, (spare,), torch.device("cpu"), dims[-1], None)


@pytest.mark.parametrize("dtype", ["f16", "bf16"])
def test_host_matrix_transfer_matches_the_device_control(dtype):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("requires CUDA with TMA")
    pytest.importorskip("triton.tools.tensor_descriptor")
    ty = torch.float16 if dtype == "f16" else torch.bfloat16
    lhs = torch.randn((1024, 2048), device="cuda", dtype=ty) * .125
    rhs = torch.randn((2048, 768), device="cuda", dtype=ty) * .125
    answer = lhs.float() @ rhs.float()
    values = []
    for host in (False, True):
        config = {"exits": {"triton": {"options": {"host_descriptors": host}}}}
        run = I.jit(gemm, backend="triton", configuration=config)
        out = torch.empty((1024, 768), device="cuda", dtype=ty)
        run.prepare(lhs, rhs, outputs=(out,)).execute()
        torch.testing.assert_close(out.float(), answer, rtol=.01, atol=.01)
        values.append(out)
    torch.testing.assert_close(*values, rtol=0, atol=0)
