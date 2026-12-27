"""Probe complete schedule choices on the same logical binding."""
import numpy as np
import pytest

import intentdsl as I
from intentdsl.runtime.kir.binding import schedules
from examples import softmax


@pytest.mark.parametrize("bad", [
    True, 0, {"budget": False}, {"budget": 0}, {"budget": -1}, {"options": {}},
    {"fixed": {}}, {"fixed": {"row_id": 1}, "budget": 3}, {"candidates": []},
    {"candidates": [{"row_id": 0}, {"row_id": 1}], "budget": 1},
    {"candidates": [{"structure": "one"}, {"structure": "one"}]},
    {"fixed": {"native": {"num_warps": 8}, "row_id": 0}},
])
def test_reject_invalid_schedule_options(bad):
    with pytest.raises(ValueError):
        schedules.policy(bad)


def test_host_comparison_rotates_candidates_and_restores_before_every_call(monkeypatch):
    # A fixed wakeup cost for the first full round must not affect selection.
    launches = []
    now = 0

    class Scratch:
        def reset(self):
            self.value = 5

    shadow = Scratch()

    class Program:
        def __init__(self, i):
            self.i = i

        def enqueue(self):
            nonlocal now
            assert shadow.value == 5
            shadow.value = -1
            now += (100 if len(launches) < 3 else 0) + 1000 * (1 + self.i)
            launches.append(self.i)

    monkeypatch.setattr(schedules, "perf_counter_ns", lambda: now)
    samples = schedules._cpu_measurements([Program(i) for i in range(3)], shadow)
    assert samples == [[1.] * 5, [2.] * 5, [3.] * 5]
    assert launches[:6] == [0, 1, 2, 2, 1, 0]
    assert len(launches) == 21
    assert all(sorted(launches[i:i + 3]) == [0, 1, 2] for i in range(0, 21, 3))
    assert set(launches[6::3]) == {0, 1, 2}


def test_quantized_device_trials_preserve_bin_frequency_and_raw_samples():
    a = [4., 6., 4., 6., 6., 6., 4., 6., 6.]
    b = [6.] * len(a)
    raw = list(a)
    assert schedules._event_cost(a) < schedules._event_cost(b)
    assert a == raw
    assert schedules._event_cost([.1, *b, 1000.]) == 6.
    assert schedules._event_cost([20., 3., 4.]) == 4.


def test_diversify_before_issuing_more_stages():
    def row(name, blocks, segments):
        return dict(candidate=name, topology="panel", blocks=blocks, segments=segments)
    choices = [row("p", 8, 3), row("q", 8, 6), row("r", 8, 12),
               row("s", 16, 3.5), row("t", 16, 5.5)]
    assert schedules._structural_order(choices) == ["p", "q", "s", "t", "r"]


@pytest.mark.parametrize("cache,fits", [(50 << 20, True), (16 << 20, False)])
def test_candidate_filter_accounts_for_reuse_on_the_same_invocation(cache, fits):
    from compiler_profiles import profile, specialize
    from examples import online_attention

    shape = (2, 8, 2048, 128)
    cc, ir = specialize("triton", online_attention, [shape] * 4 + [None])
    cfg = profile("triton", 90)
    cfg["exits"]["triton"]["options"].update(registers=65536, l2_cache_bytes=cache)
    with cc.derive(cfg) as compiler:
        _, trace = compiler.compile(ir, exit="triton", explain=True)
    ranked = trace["alternatives"][0]["ranked"]
    best = ranked[0]["ns"]
    second = schedules._structural_order(ranked, staged=True)[1]
    alternate = next(r for r in ranked if r["candidate"] == second)
    assert alternate["blocks"] > ranked[0]["blocks"]
    assert alternate["ns"] > 1.5 * best
    assert ("resident_panel_ns" in alternate) == fits
    assert schedules._competitive(alternate, best) == fits


def test_short_staged_launch_trades_owner_count_against_register_pressure():
    def candidate(name, blocks, segments, resident):
        return dict(candidate=name, topology="panel", blocks=blocks, segments=segments,
                    register_blocks=resident, grid_waves=2)

    plan = [candidate("a", 96, 8, 1), candidate("b", 96, 16, 1),
            candidate("c", 192, 8, 2)]
    assert schedules._structural_order(plan, staged=True) == ["a", "c", "b"]
    assert schedules._structural_order(plan) == ["a", "b", "c"]
    assert schedules._structural_order([dict(plan[0], grid_waves=3), *plan[1:]],
                                       staged=True) == ["a", "b", "c"]
    assert schedules._structural_order([*plan[:2], dict(plan[2], register_blocks=1)],
                                       staged=True) == ["a", "b", "c"]


@I.kernel
def increment(x: I.InOut[I.f32, ("M", "N")]):
    x[:, :] = x[:, :] + 1.


def device(backend):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile" if backend == "cutile" else "triton")
    return torch


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_complete_launch_budget_and_replay(backend, monkeypatch, tmp_path):
    torch = device(backend)
    monkeypatch.delenv("INTENT_AUTOTUNE", raising=False)
    monkeypatch.setenv("INTENT_CACHE_DIR", str(tmp_path))
    x = torch.randn((127, 2048), device="cuda")
    expected = torch.softmax(x, -1)
    call = I.jit(softmax, backend=backend, tuning={"budget": 4}).prepare(x)
    call.compile()
    assert call.tuning_report()["schedule"]["winner"] is None
    call.execute()
    torch.testing.assert_close(call.result(), expected)
    report = call.tuning_report()
    plan = report["schedule"]
    assert 1 < len(plan["entries"]) <= 4
    assert len({entry["structure"] for entry in plan["entries"]}) > 1
    pair = dict(zip(("structure", "row_id"), plan["winner"], strict=True))
    fixed = I.jit(softmax, backend=backend, tuning={"fixed": pair}).prepare(x)
    fixed.execute()
    torch.testing.assert_close(fixed.result(), expected)
    assert fixed.tuning_report()["schedule"]["entries"] == [pair]
    assert fixed.tuning_report()["runtime_identity"]["row_selection"] == "forced"
    auto = I.jit(softmax, backend=backend, tuning={"budget": 4}).prepare(x)
    auto.execute()
    assert auto.tuning_report()["schedule"]["cached"]
    with pytest.raises(ValueError, match="not available"):
        I.jit(softmax, backend=backend, tuning={"fixed": {"structure": "bad"}}).prepare(x).compile()
    with pytest.raises(ValueError, match="unique"):
        I.jit(softmax, backend=backend, tuning={"fixed": {"row_id": 10**6}}).prepare(x).compile()
    with pytest.raises(ValueError, match="unique"):
        I.jit(softmax, backend=backend, tuning={"fixed": {"native": {"absent": 1}}}).prepare(x).compile()


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_private_trials_restore_storage_and_only_publish_once(backend, monkeypatch, tmp_path):
    torch = device(backend)
    monkeypatch.delenv("INTENT_AUTOTUNE", raising=False)
    monkeypatch.setenv("INTENT_CACHE_DIR", str(tmp_path))
    x = torch.zeros((256, 128), device="cuda")
    call = I.jit(increment, backend=backend, tuning={"budget": 3}).prepare(x)
    call.compile()
    assert not x.count_nonzero()
    call.execute()
    assert torch.all(x == 1)
    call.execute()
    assert torch.all(x == 2)
    assert len(call.tuning_report()["schedule"]["entries"]) >= 2


def test_cpu_explicit_list_and_model_only(monkeypatch, tmp_path):
    import shutil, os
    if not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    monkeypatch.delenv("INTENT_AUTOTUNE", raising=False)
    monkeypatch.setenv("INTENT_CACHE_DIR", str(tmp_path))
    x = np.ones((64, 256), dtype="float32")
    basic = I.jit(softmax, backend="mojo", tuning=False).prepare(x)
    basic.execute()
    assert not any("samples_us" in e for e in basic.tuning_report()["schedule"]["entries"])
    group = basic.model_receipt["alternatives"][0]
    choices = [{"structure": r["candidate"], "row_id": 0} for r in group["ranked"][:2]]
    assert len(choices) == 2
    explicit = I.jit(softmax, backend="mojo", tuning={"candidates": choices}).prepare(x)
    explicit.execute()
    np.testing.assert_array_equal(basic.result(), explicit.result())
    entries = explicit.tuning_report()["schedule"]["entries"]
    assert [{k: v for k, v in rec.items() if k != "samples_us"} for rec in entries] == choices
    assert all(len(r["samples_us"]) >= 3 for r in entries)
