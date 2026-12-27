"""Reuse ordered publications without changing the inner combiner or store precision."""

import json

import intentdsl as I
import pytest

from compiler_profiles import profile, specialize
from examples.linalg.ops import lower_triangular_solve


@I.kernel
def signed_prefix(bias: I.In[I.f32, ("B", "N")], x: I.InOut[I.f32, ("B", "N")]):
    for b in I.parallel(x.dim(0)):
        for r in I.ordered(x.dim(1)):
            acc = x[b, r]
            for c in I.ordered(r):
                acc = x[b, c] - acc
            x[b, r] = acc + bias[b, r]


def controls(enabled):
    return {"nodes": {"block": {"optimizations": {
        "levels/execution/block::group-reads": enabled,
    }}}}


def compile_case(target, *, n=16, count=4096, enabled=True,
                 author=lower_triangular_solve, alias=False):
    triangular = author is lower_triangular_solve
    shapes = [(count, n, n) if triangular else (count, n), (count, n)]
    cc, _ = specialize(target, author, shapes)
    cfg = profile(target, 90)
    cfg.update(controls(enabled))
    if alias:
        args = cc.configuration["exits"][target]["options"]["arguments"]
        args[1]["alias_group"] = args[0]["alias_group"]
        cfg["exits"][target]["options"]["arguments"] = args
    dims = dict(B=count, N=n)
    if triangular:
        dims["Element"] = "f32"
    ir = I.canonical_ir(author, dimensions=dims)
    with cc.derive(cfg) as c:
        return json.loads(c.compile_runtime(ir, exit=target)[0])["source"]


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_forward_only_previously_published_values(target):
    src = compile_case(target)
    assert ".load(v1" in src and src.count(".load(v1") == 16
    assert src.count(".store(v1") == 16
    assert src.index(".store(v1") > src.rindex(".load(v1")
    assert " in range(" not in src and "while " not in src
    assert src.count("tl.div_rn" if target == "triton" else "ct.truediv") == 16
    adjacent = compile_case(target, author=signed_prefix, n=7)
    assert adjacent.count(".load(v1") == adjacent.count(".store(v1") == 7


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("reason", ["off", "wide", "alias"])
def test_preserve_memory_when_publications_are_not_independent(target, reason):
    src = compile_case(target, n=17 if reason == "wide" else 8,
                       author=signed_prefix, alias=reason == "alias", enabled=reason != "off")
    assert " in range(" in src or "while " in src


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("triangular", [False, True])
def test_forwarded_order_is_exact_for_noncommutative_folds_and_tail_groups(target, triangular):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile" if target == "cutile" else "triton")
    count, n = (4096, 16) if triangular else (131, 7)
    x = torch.randn((count, n), device="cuda")
    if triangular:
        a = torch.randn((count, n, n), device="cuda") * .125
        a.diagonal(dim1=1, dim2=2).fill_(2)
        author = lower_triangular_solve
    else:
        a = torch.randn_like(x)
        x[:3, 0] = torch.tensor([torch.inf, -torch.inf, torch.nan], device="cuda")
        author = signed_prefix
    ref = x.clone()
    for r in range(n):
        for c in range(r):
            if triangular:
                ref[:, r] = ref[:, r] - a[:, r, c] * ref[:, c]
            else:
                ref[:, r] = ref[:, c] - ref[:, r]
        ref[:, r] = ref[:, r] / a[:, r, r] if triangular else ref[:, r] + a[:, r]
    for enabled in (False, True):
        out = x.clone()
        I.jit(author, backend=target, configuration=controls(enabled))(a, out)
        torch.testing.assert_close(out, ref, atol=0, rtol=0, equal_nan=True)
