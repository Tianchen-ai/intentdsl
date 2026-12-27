"""A producer and its team reduction share scratch only on the same queue."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest


def test_partial_buffers_follow_prepared_call_queue_and_thread(monkeypatch):
    torch = pytest.importorskip("torch")
    from intentdsl.runtime.bangc.launch.call import Call

    created = []

    class Buffer:
        def __init__(self, n, *, device, dtype):
            assert n == 13 and device == "mlu:0" and dtype == torch.float32
            self.streams = []
            created.append(self)

        def data_ptr(self):
            return created.index(self) + 1

        def record_stream(self, stream):
            self.streams.append(stream.mlu_stream)

    from threading import local

    call = object.__new__(Call)
    call.device = "mlu:0"
    call.artifact = SimpleNamespace(data={"rows": [{"tasks": 13}]})
    call._workspace = local()
    one, two = (SimpleNamespace(mlu_stream=n) for n in (1, 2))
    monkeypatch.setattr(torch, "empty", Buffer)
    assert call._partials(one) == call._partials(one) == (1,)
    assert call._partials(two) == (2,)
    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(call._partials, two).result() == (3,)
    assert call._partials(two) == (2,)
    assert [b.streams for b in created] == [[1, 1], [2, 2], [2]]
