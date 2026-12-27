"""CPU output allocation keeps container identity, ownership, and fresh storage."""
import os
import shutil

import pytest
import intentdsl as I
from intentdsl.runtime.cpu.binding import allocation


def test_hint_is_confined_to_the_new_storage_and_may_fail(monkeypatch):
    torch = pytest.importorskip("torch")
    calls = []
    page = 2 << 20

    def advise(start, size, flag):
        calls.append((start, size, flag))
        return -1

    monkeypatch.setattr(allocation, "_page_hint", lambda: (page, advise, 37))
    small = allocation.empty_output((19,), dtype=torch.float32, device="cpu")
    assert small.numel() == 19 and calls == []
    a = allocation.empty_output((3 * page + 19,), dtype=torch.uint8, device="cpu")
    assert len(calls) == 1
    start, size, flag = calls[0]
    assert start % page == size % page == 0 and size >= 2 * page and flag == 37
    assert a.data_ptr() <= start < a.data_ptr() + page
    assert start + size <= a.data_ptr() + a.nbytes < start + size + page
    a.fill_(89)
    monkeypatch.setattr(allocation, "_page_hint", lambda: None)
    b = allocation.empty_output(a.shape, dtype=a.dtype, device=a.device)
    b.fill_(3)
    assert len(calls) == 1 and torch.all(a == 89) and torch.all(b == 3)


@I.kernel
def pair(x: I.In[I.f32, ("M", "N")], y: I.Out[I.f32, ("M", "N")],
         z: I.Out[I.f32, ("M", "N")]):
    for r in I.parallel(x.dim(0)):
        y[r, :] = x[r, :] + 1.
        z[r, :] = x[r, :] - 2.


@I.program
def program(x):
    y = I.output(x.dtype, (x.dim(0), x.dim(1)))
    z = I.output(x.dtype, (x.dim(0), x.dim(1)))
    pair(x, y, z)
    return y, z


@pytest.mark.parametrize("fn", [pair, program])
def test_replay_owns_new_outputs_and_leaves_caller_storage_alone(monkeypatch, fn):
    if not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    torch = pytest.importorskip("torch")
    calls = []
    monkeypatch.setattr(allocation, "_page_hint", lambda: (4096, lambda *args: calls.append(args), 1))
    x = torch.randn(1024, 512)
    k = I.jit(fn, backend="mojo")
    previous = k.run(x)
    assert calls
    calls.clear()
    current = k.run(x)
    assert len(calls) == 2
    for out in current:
        assert any(out.data_ptr() <= start and start + size <= out.data_ptr() + out.nbytes
                   for start, size, _ in calls)
        out.zero_()
    torch.testing.assert_close(previous[0], x + 1., rtol=0, atol=0)
    torch.testing.assert_close(previous[1], x - 2., rtol=0, atol=0)
    if fn is pair:
        calls.clear()
        k(x, *current)
        torch.testing.assert_close(current[1], x - 2., rtol=0, atol=0)
        assert calls == []
