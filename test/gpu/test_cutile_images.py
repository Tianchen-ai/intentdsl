"""Inspecting a cuTile binary must never build another specialization."""
import pytest


def test_cutile_images_match_only_prepared_arguments(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile")
    import intentdsl as I
    from examples import attention

    monkeypatch.setenv("INTENT_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("INTENT_AUTOTUNE", "0")
    op = I.jit(attention, backend="cutile")
    q, k, v = [torch.ones((2, h, 2048, 64), device="cuda", dtype=torch.bfloat16)
               for h in (8, 2, 2)]
    call = op.prepare(q, k, v, .125)
    call.launch()
    torch.cuda.synchronize()
    data = call.tuning_report()
    n = call.compilation_report()["native_compiles"]
    before = list(call.native_images())
    assert [rid for rid, *_ in before] == ["pre_stage", data["winner_row_id"]]
    assert all(name and blob.startswith(b"\x7fELF") for _, _, name, blob in before)
    assert before == list(call.native_images())
    assert call.compilation_report()["native_compiles"] == n
    assert call.tuning_report() == data
