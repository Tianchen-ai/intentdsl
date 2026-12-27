"""A fixed program launch must bind every kernel before executing any of them."""
from types import SimpleNamespace

import numpy as np
import pytest

from intentdsl.runtime.kir.binding.sequence import Fill, PreparedSequence


class Member:
    def __init__(self, dst, ids, failure=None):
        self.dst = dst
        self.artifact = SimpleNamespace(data={"rows": [{"id": i} for i in ids]})
        self.failure = failure
        self.selected = None
        self.timings = {0: [1.]}

    def bind_row(self, row_id):
        self.selected = row_id
        self._forced = self.failure != "automatic"
        if self.failure == "resource":
            raise RuntimeError("resource limit")
        if self.failure == "different":
            self.selected += 1
        return self

    def tuning_report(self):
        return {"winner_row_id": self.selected}

    def enqueue(self):
        assert self._forced and not self.timings
        self.dst += self.selected


def sequence(failure=None):
    dst = np.zeros(8, dtype=np.float32)
    steps = [Member(dst, (2, 4)), Fill(dst, 3.), Member(dst, (5, 9), failure)]
    result = PreparedSequence(steps, ("f", "out", "g"), dst, "cpu", None, None)
    result.sharing = ("out",)
    result._replay = lambda: pytest.fail("old replay reused")
    return result


def test_bind_sequence_skips_fills_and_replaces_cached_replay():
    original = sequence()
    bound = original.bind_rows((4, 5))
    assert bound.sharing == original.sharing and bound.outputs is original.outputs
    assert bound.steps[1] is original.steps[1]
    assert original.steps[0].selected is None and original.steps[2].selected is None
    assert original.steps[0].timings == {0: [1.]}
    bound.enqueue()
    np.testing.assert_equal(bound.result(), np.full(8, 8.))


@pytest.mark.parametrize("ids,failure,error", [
    ((2,), None, ValueError), ((2, 1, 5), None, ValueError), ((2, 40), None, ValueError),
    ((4, 9), "resource", RuntimeError), ((4, 9), "automatic", RuntimeError),
    ((4, 9), "different", RuntimeError),
])
def test_binding_failure_does_not_install_a_partial_sequence(ids, failure, error):
    original = sequence(failure)
    replay = original._replay
    with pytest.raises(error):
        original.bind_rows(ids)
    assert original._replay is replay
    assert original.steps[0].selected is None and original.steps[2].selected is None
    np.testing.assert_equal(original.result(), np.zeros(8))
