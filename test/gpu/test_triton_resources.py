"""Per-launch device resources are observations, independent of tuning samples."""
import json
from types import SimpleNamespace

import pytest


def runtime():
    pytest.importorskip("torch")
    pytest.importorskip("triton")
    from intentdsl.runtime.triton.launch import call
    return call


def test_resource_counters_distinguish_zero_from_absent():
    mod = runtime()
    requested = {"num_warps": 8, "num_stages": 3}
    native = SimpleNamespace(n_regs=177, n_spills=0,
                             metadata=SimpleNamespace(shared=4096, num_warps=4))
    actual = mod._launch_resources(native, requested)
    assert actual["requested"] == requested
    assert actual["observed"] == {"registers_per_thread": 177, "triton_n_spills": 0,
                                  "shared_bytes": 4096, "warps": 4}
    assert mod._launch_resources(SimpleNamespace(), requested)["observed"] == {}


def test_image_inspection_has_no_compilation_or_report_side_effects():
    mod = runtime()
    blob = b"\x7fELFdata"
    img = mod._native_image(SimpleNamespace(asm={"cubin": blob}, name="kernel"))
    assert img == ("kernel", blob)
    assert mod._native_image(SimpleNamespace(name="unknown")) is None
    options = {"num_warps": 8}
    build = dict(id=8, _image=img, resources={"requested": options})
    item = SimpleNamespace(builds=[dict(id=7), build], rows=[{}])
    rid, opts, symbol, binary = next(mod.Prepared.native_images(item))
    assert (rid, opts, symbol, binary) == (8, options, "kernel", blob)
    assert opts is not options and binary is blob
    item.compile = lambda **kwargs: None
    assert "_image" not in json.dumps(mod.Prepared.compilation_report(item))
    assert build["_image"] is img


def test_absent_and_failed_rows_do_not_acquire_observations():
    mod = runtime()
    item = SimpleNamespace(artifact=SimpleNamespace(receipt=None),
                           row={"id": 3}, rows=[{"id": 3}], timings={1: [], 3: [1.5]},
                           builds=[{"id": "pre_stage", "resources": {"observed": {"shared_bytes": 0}}},
                                   {"id": 1, "resources": {"observed": {}, "rejected": "out_of_resources"}},
                                   {"id": 3, "resources": {"observed": {"registers_per_thread": 95}}}],
                           compile=lambda **kwargs: None)
    compiled = mod.Prepared.compilation_report(item)
    assert [x["id"] for x in compiled["rows"]] == ["pre_stage", 3]
    assert [x["id"] for x in compiled["rejected"]] == [1]
    report = mod.Prepared.tuning_report(item)
    assert report["winner_row_id"] == 3 and report["trials_us"][0]["samples"] == []
    assert [r["row_id"] for r in report["native_resources"]] == ["pre_stage", 1, 3]
    assert report["native_resources"][1]["observed"] == {}
    report["native_resources"][2]["observed"].clear()
    compiled["rows"][1]["resources"]["observed"].clear()
    assert item.builds[2]["resources"]["observed"] == {"registers_per_thread": 95}


def test_loaded_kernel_reports_resources_without_another_build(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    runtime()
    import intentdsl as I
    from examples import attention

    monkeypatch.setenv("INTENT_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("INTENT_AUTOTUNE", "0")
    op = I.jit(attention, backend="triton")
    q, k, v = [torch.ones((2, h, 2048, 64), device="cuda", dtype=torch.bfloat16)
               for h in (8, 2, 2)]
    prepared = op.prepare(q, k, v, .125)
    prepared.launch()
    torch.cuda.synchronize()
    info = prepared.tuning_report()
    before = prepared.compilation_report()
    images = list(prepared.native_images())
    assert [rid for rid, *_ in images] == ["pre_stage", info["winner_row_id"]]
    assert all(name and blob.startswith(b"\x7fELF") for _, _, name, blob in images)
    assert list(prepared.native_images()) == images
    assert before == prepared.compilation_report()
    assert "_image" not in json.dumps(before)
    data = {r["row_id"]: r for r in info["native_resources"]}
    assert "pre_stage" in data
    assert len([r for r in data.values() if "rejected" not in r]) == 2
    for rid in ("pre_stage", info["winner_row_id"]):
        obs = data[rid]["observed"]
        assert obs["registers_per_thread"] > 0 and obs["shared_bytes"] >= 0
        assert obs["warps"] == data[rid]["requested"]["num_warps"]
    assert json.loads(json.dumps(prepared.tuning_report()["native_resources"])) == info["native_resources"]
