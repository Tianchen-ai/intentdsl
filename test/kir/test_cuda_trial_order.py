"""CUDA schedule comparisons use one private binding and fixed work per trial."""
import pytest

from intentdsl.runtime.kir.binding import trials


@pytest.mark.parametrize("count", [2, 3, 4, 12])
def test_every_launch_visits_each_slot_in_reversed_pairs(count):
    visits = list(trials._trial_order(count, 2 * count))
    orders = [[i for s, i in visits if s == r] for r in range(2 * count)]
    for forward, back in zip(orders[::2], orders[1::2], strict=True):
        assert forward == back[::-1]
    for slot in zip(*orders[::2], strict=True):
        assert sorted(slot) == list(range(count))


def test_each_cached_graph_reads_its_own_reset_including_warmups(monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        original = torch.arange(8192, device="cuda", dtype=torch.int32)
        state = trials.TrialBindings([original, original[1:]], [
            {"direction": "InOut"}, {"direction": "In"}])
        private, view = state.values
        published = [torch.empty_like(view) for _ in range(3)]
        invocations = []

        def kernel(i):
            def launch():
                invocations.append(i)
                private.add_(i + 1)
                published[i].copy_(view)
            return launch

        launches = [kernel(i) for i in range(3)]
        for launch in launches:
            state.reset()
            launch()
        invocations.clear()
        resets = []
        restore = state.reset

        def reset():
            resets.append(1)
            restore()

        monkeypatch.setattr(state, "reset", reset)
        timings = trials.cuda_replay_trials(state, stream, launches, samples=5)
        assert invocations == [0, 1, 2]
        assert len(resets) == 3 * (2 + 5)
        assert len(timings) == 3 and all(len(row) == 5 for row in timings)
        assert torch.equal(original, torch.arange(8192, device="cuda", dtype=torch.int32))
        for i, result in enumerate(published):
            assert torch.equal(result, original[1:] + i + 1)
