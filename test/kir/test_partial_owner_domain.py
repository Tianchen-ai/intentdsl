"""Partial inner domains preserve independent outer coordinates and guarded reads."""

import json
import os
import shutil
from dataclasses import replace

import numpy as np
import pytest

import intentdsl as I
from compiler_profiles import specialize


@I.kernel
def paired_transform(x: I.In[I.f32, ("B", "H", "C")],
                     slot: I.In[I.i32, ("B",)],
                     y: I.InOut[I.f32, ("T", "H", "C")]):
    half = x.dim(2) // 2
    for b in I.parallel(x.dim(0)):
        for h in I.parallel(x.dim(1)):
            for j in I.parallel(half):
                row = I.cast(slot[b], I.index)
                live = (row >= 0) & (row < y.dim(0))
                lo = x[b, h, j]
                hi = x[b, h, j + half]
                I.scatter_unique(y, (row, h, j), lo + hi, valid=live)
                I.scatter_unique(y, (row, h, j + half), lo - hi, valid=live)


def specialize_pair(backend, width=128, alias=False, same_guard=True):
    fn = paired_transform
    if not same_guard:
        fn = replace(fn, source=fn.source.replace(b"lo - hi, valid=live",
                                                   b"lo - hi, valid=live & (row > 0)"))
        assert fn.source != paired_transform.source
    cc, ir = specialize(backend, fn, [(17, 48, width), (17,), (31, 48, width)])
    options = cc.configuration["exits"][backend]["options"]
    if alias:
        options["arguments"][2]["alias_group"] = 0
    return cc.derive({"exits": {backend: {"options": options}}}), ir


@pytest.mark.parametrize("backend", ["triton", "cutile", "mojo", "rvv"])
def test_proper_subdomain_preserves_outer_parallel_axes(backend):
    node = "block" if backend in ("triton", "cutile") else "cpu"
    with_alias, ir = specialize_pair(backend, width=131, alias=True)
    fallback = with_alias.compile(ir, exit=backend, through=node + "@formed", text=True)
    assert b"axes = array<i64: 0, 1>" not in fallback
    cc, ir = specialize_pair(backend, width=131)
    formed = cc.compile(ir, exit=backend, through=node + "@formed", text=True)
    assert b"axes = array<i64: 0, 1>" in formed and formed.count(b"scf.for ") == 1
    assert formed.count(b"kir.disjoint_write") == 2


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_only_identically_guarded_loads_are_shared(backend):
    def emit(same):
        cc, ir = specialize_pair(backend, same_guard=same)
        with cc.derive({"nodes": {"block": {"decisions": {
            "levels/execution/block::ordered-owners": {"candidate": "owners-8"}}}}}) as driver:
            src = json.loads(driver.compile(ir, exit=backend))["source"]
        assert " in range(" not in src
        return src.count(".load(") + src.count(".gather(")
    # One slot and two feature ranges. Different predicates require
    # a separate pair including their own masked-out value.
    assert emit(True) == 3
    assert emit(False) == 5


@pytest.mark.parametrize("backend", ["triton", "cutile", "mojo"])
@pytest.mark.parametrize("width", [128, 131])
def test_invalid_slots_and_unpaired_tail_stay_untouched(backend, width):
    data = np.random.default_rng(881).normal(size=(11, 29, width)).astype(np.float32)
    slots = np.array([1, 6, -1, 3, 2, 5, 0, 17, 7, 12, 8], dtype=np.int32)
    result = np.full((17, 29, width), -9., np.float32)
    expected = result.copy()
    n = width // 2
    for x, s in zip(data, slots, strict=True):
        if 0 <= s < len(result):
            expected[s, :, :n] = x[:, :n] + x[:, n:2*n]
            expected[s, :, n:2*n] = x[:, :n] - x[:, n:2*n]
    if backend == "mojo":
        if not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
            pytest.skip("requires Mojo")
        I.jit(paired_transform, backend=backend)(data, slots, result)
    else:
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA")
        pytest.importorskip("cuda.tile" if backend == "cutile" else "triton")
        actual = torch.from_numpy(result).cuda()
        I.jit(paired_transform, backend=backend)(torch.from_numpy(data).cuda(),
                                                  torch.from_numpy(slots).cuda(), actual)
        result = actual.cpu().numpy()
    np.testing.assert_array_equal(result, expected)
