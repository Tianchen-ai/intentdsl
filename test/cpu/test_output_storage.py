"""Host output allocation can recycle bytes only after the last storage user."""
import gc
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from intentdsl.runtime.cpu.binding import allocation

torch = pytest.importorskip("torch")
size = (1 << 21) + 29


def output(n=size):
    return allocation.empty_output((n,), dtype=torch.float32, device="cpu")


@pytest.fixture
def pool():
    mod = allocation._storage_module()
    if not mod or torch.are_deterministic_algorithms_enabled():
        pytest.skip("requires PyTorch CPU headers and the default allocator")
    return mod


def test_only_unique_blocks_are_reused_and_growth_remains_native(pool):
    n = size + 1
    a = output(n).fill_(13)
    p = a.data_ptr()
    del a
    batch = [output(n) for _ in range(6)]
    addresses = {t.data_ptr() for t in batch}
    assert p in addresses and len(addresses) == len(batch)
    for i, t in enumerate(batch):
        t.fill_(i + 7)
    for i, t in enumerate(batch):
        t.resize_(n + 1024)
        assert t.untyped_storage().resizable()
        assert torch.all(t[:n] == i + 7)


@pytest.mark.parametrize("alias", ["slice", "numpy", "detach", "dlpack", "storage"])
def test_surviving_alias_keeps_old_bytes(alias, pool):
    a = output().fill_(37)
    ptr = a.data_ptr()
    if alias == "slice":
        view = a[1024::2]
    elif alias == "numpy":
        view = a.numpy()
    elif alias == "detach":
        view = a.detach()
    elif alias == "dlpack":
        view = torch.utils.dlpack.to_dlpack(a)
    else:
        view = a.untyped_storage()
    del a
    gc.collect()
    for i in range(4):
        b = output().fill_(i)
        assert b.data_ptr() != ptr
    if alias == "storage":
        view = torch.empty(0).set_(view, 0, (size,))
    elif alias == "dlpack":
        view = torch.utils.dlpack.from_dlpack(view)
    assert (view == 37).all()


def test_parallel_allocations_are_disjoint(pool):
    bar = Barrier(4)

    def one(i):
        t = output()
        bar.wait(timeout=20)
        t[0] = i
        return t

    with ThreadPoolExecutor(max_workers=4) as ex:
        for _ in range(3):
            batch = list(ex.map(one, range(4)))
            assert len({t.data_ptr() for t in batch}) == len(batch)
            assert [t[0].item() for t in batch] == list(range(4))


def test_native_fallback(monkeypatch):
    monkeypatch.setattr(allocation, "_storage_module", lambda: None)
    a = output()
    assert a.is_contiguous() and a.untyped_storage().resizable()
    a.resize_(size * 2)


def test_disable_skips_build(monkeypatch):
    monkeypatch.setenv("INTENT_CPU_OUTPUT_CACHE", "0")
    assert allocation._storage_module.__wrapped__() is None


def test_oversized_and_deterministic_calls_use_torch(monkeypatch):
    def unexpected():
        pytest.fail("unexpected cache access")

    monkeypatch.setattr(allocation, "_storage_module", unexpected)
    assert output((128 << 18) + 1).untyped_storage().resizable()
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
    assert output().untyped_storage().resizable()


@pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="Linux CPU binding")
def test_another_affinity_does_not_take_the_last_allocation(pool):
    cpus = os.sched_getaffinity(0)
    if len(cpus) < 2:
        pytest.skip("needs two allowed processors")
    n = size + 3
    a = output(n)
    ptr = a.data_ptr()
    del a
    try:
        os.sched_setaffinity(0, {min(cpus)})
        assert output(n).data_ptr() != ptr
    finally:
        os.sched_setaffinity(0, cpus)
