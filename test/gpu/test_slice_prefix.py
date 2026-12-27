"""A displaced prefix and its terminal state have one ordered traversal."""

import json

import intentdsl as I
import pytest

from compiler_profiles import profile, specialize
from examples.indexing.ops import aligned_offsets


@I.kernel
def partial_sums(x: I.In[I.i32, ("N",)], y: I.Out[I.i32, ("K",)],
                 tail: I.Out[I.i32, (1,)]):
    s = I.cumsum(x[:], axis=0)
    y[0] = I.i32(12)
    y[1] = I.i32(-1)
    y[2:] = s
    tail[0] = s[x.dim(0) - 1]


@I.kernel
def middle_sum(x: I.In[I.i32, ("N",)], y: I.Out[I.i32, ("K",)],
               middle: I.Out[I.i32, (1,)]):
    s = I.cumsum(x[:], axis=0)
    y[1:] = s
    middle[0] = s[1]


@I.fn
def leftmost(a, b):
    return I.where(a == I.i32(-1), b, a)


@I.kernel
def first_valid(x: I.In[I.i32, ("N",)], y: I.Out[I.i32, ("K",)],
                tail: I.Out[I.i32, (1,)]):
    s = I.scan(x[:], axis=0, init=I.i32(-1), combine=leftmost)
    y[0] = I.i32(-1)
    y[1:] = s
    tail[0] = s[x.dim(0) - 1]


def lower(target, fn, *, width=64, alias=False):
    head = 2 if fn is partial_sums else 1
    cc, ir = specialize(target, fn, [(width,), (width + head,), (1,)])
    cfg = profile(target)
    if alias:
        views = cc.configuration["exits"][target]["options"]["arguments"]
        views[1]["alias_group"] = views[0]["alias_group"]
        cfg["exits"][target]["options"]["arguments"] = views
    with cc.derive(cfg) as c:
        stage = c.compile(ir, exit=target, through="block@formed", text=True)
        return stage, json.loads(c.compile_runtime(ir, exit=target)[0])["source"]


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("fn", [aligned_offsets, partial_sums, first_valid])
def test_terminal_observation_does_not_replay_preceding_prefixes(target, fn):
    stage, src = lower(target, fn)
    assert stage.count(b"scf.for ") == 1
    assert stage.count(b"memref.load ") == 1
    assert (".cumsum(" in src) == (fn is not first_valid)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_written_alias_and_interior_observation_do_not_reuse_the_terminal_state(target):
    for fn, alias in ((middle_sum, False), (partial_sums, True)):
        stage, src = lower(target, fn, alias=alias)
        assert stage.count(b"scf.for ") > 1
        assert ".cumsum(" not in src


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("fn", [partial_sums, first_valid, middle_sum])
def test_terminal_and_noncommuting_prefixes_include_tail(target, fn):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.arange(67, dtype=torch.int32, device="cuda")
    x[:23] = -1
    head = 2 if fn is partial_sums else 1
    out, last = x.new_full((67 + head,), -1), x.new_empty((1,))
    I.jit(fn, backend=target)(x, out, last)
    expected = x.cumsum(dim=0, dtype=torch.int32)
    if fn is first_valid:
        expected = torch.where(x < 0, x, torch.full_like(x, 23))
    if fn is partial_sums:
        assert out[:2].tolist() == [12, -1]
    torch.testing.assert_close(out[head:], expected)
    torch.testing.assert_close(last[0], expected[1 if fn is middle_sum else -1])
