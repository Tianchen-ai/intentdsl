"""Static inner strips, reusable views and independent member groups."""

import json
import re

import intentdsl as I
import pytest

from compiler_profiles import profile, specialize
from examples import rope, rope_prefix
from intentdsl.native import CompilationError


@I.kernel
def affine_banks(first: I.InOut[I.f32, ("R", "A", "D")],
                 second: I.InOut[I.f32, ("R", "B", "D")],
                 gain: I.In[I.f32, ("R", "D")], bias: I.In[I.f32, ("R", "D")]):
    for r in I.parallel(first.dim(0)):
        for a in I.parallel(first.dim(1)):
            first[r, a, :] = first[r, a, :] * gain[r, :]
        for b in I.parallel(second.dim(1)):
            second[r, b, :] = second[r, b, :] + bias[r, :]


@I.kernel
def affine_planes(first: I.InOut[I.f16, ("A", "R", "D")],
                  second: I.InOut[I.f16, ("B", "R", "D")],
                  gain: I.In[I.f16, ("R", "D")], bias: I.In[I.f16, ("R", "D")]):
    for r in I.parallel(first.dim(1)):
        for a in I.parallel(first.dim(0)):
            first[a, r, :] = first[a, r, :] * gain[r, :]
        for b in I.parallel(second.dim(0)):
            second[b, r, :] = second[b, r, :] + bias[r, :]


@I.kernel
def varying_planes(first: I.InOut[I.f16, ("A", "R", "D")],
                   second: I.InOut[I.f16, ("B", "R", "D")],
                   gain: I.In[I.f16, ("A", "R", "D")], bias: I.In[I.f16, ("R", "D")]):
    for r in I.parallel(first.dim(1)):
        for a in I.parallel(first.dim(0)):
            first[a, r, :] = first[a, r, :] * gain[first.dim(0) - 1 - a, r, :]
        for b in I.parallel(second.dim(0)):
            second[b, r, :] = second[b, r, :] + bias[r, :]


@I.kernel
def ordered_banks(first: I.InOut[I.f32, ("R", "A", "D")],
                  second: I.InOut[I.f32, ("R", "B", "D")],
                  gain: I.In[I.f32, ("R", "D")], bias: I.In[I.f32, ("R", "D")]):
    for r in I.parallel(first.dim(0)):
        for a in I.ordered(first.dim(1)):
            first[r, a, :] = first[r, a, :] * gain[r, :]
        for b in I.parallel(second.dim(1)):
            second[r, b, :] = second[r, b, :] + bias[r, :]


def lower(target, kernel=rope, *, sm=90, alias=False, reuse=True, forced=None,
          distribute=True, overlapping=False):
    views = [(4, 32, 4096, 128), (4, 8, 4096, 128)] + [(1, 4096, 128)] * 2
    if kernel is affine_banks or kernel is ordered_banks:
        views = [(16384, 9, 64), (16384, 7, 64)] + [(16384, 64)] * 2
    cc, ir = specialize(target, kernel, views)
    cfg = profile(target, sm)
    if alias or overlapping:
        args = cc.configuration["exits"][target]["options"]["arguments"]
        if alias:
            args[2]["alias_group"] = args[0]["alias_group"]
        if overlapping:
            args[0]["strides"][1] = 32
        cfg["exits"][target]["options"]["arguments"] = args
    block = cfg.setdefault("nodes", {}).setdefault("block", {})
    if not reuse:
        block["optimizations"] = {"levels/execution/block::group-reads": False}
    if not distribute:
        block.setdefault("optimizations", {})[
            "levels/execution/block::distribute-parallel-maps"] = False
    if forced:
        block["decisions"] = {
            "levels/execution/block::ordered-owners": {"candidate": f"owners-{forced}"}
        }
    with cc.derive(cfg) as c:
        source, explanation = c.compile(ir, exit=target, explain=True)
        candidates = {
            e["details"]["candidate"]: e["details"] for e in explanation["events"]
            if e["action"] == "candidate"
        }
        return json.loads(source), candidates


def loads_inside(src):
    return len(re.findall(r"^ {8,}\w+ = (?:tl\.load|ct\.gather|ct\.load)\(", src, re.M))


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("sm", [90, 120])
def test_full_map_distributes_exactly_the_independent_members(target, sm):
    native, options = lower(target, sm=sm)
    chosen, = [row for row in options.values() if row["selected"]]
    costs = chosen["terms"]
    assert costs["nested_map_visits"]["value"] == 40
    assert costs["nested_map_panels"]["value"] == 40
    assert options["owners-64"]["terms"]["nested_map_panels"]["value"] == 160
    assert chosen["predicted_ns"] < options["owners-64"]["predicted_ns"]
    paired = target == "cutile"
    assert costs["nested_map_back_edges"]["value"] == (20 if paired else 0)
    assert native["grid"][1] == (20 if paired else 40)
    assert native["source"].count(" in range(") == (2 if paired else 0)
    assert native["source"].count("    if ") == 1
    assert "    else:" in native["source"]
    assert loads_inside(native["source"]) == 4
    if target == "cutile":
        assert native["source"].count("ct.load(") == 6
        assert native["source"].count("ct.store(") == 4
        assert "ct.gather(" not in native["source"] and "ct.scatter(" not in native["source"]
        assert "shape=(1,1,8,64)" in native["source"]
    serial, _ = lower(target, sm=sm, distribute=False)
    assert serial["grid"][1] == 1
    assert serial["source"].count(" in range(") == 2
    no_reuse, _ = lower(target, sm=sm, reuse=False)
    assert native["grid"] == no_reuse["grid"]
    assert loads_inside(no_reuse["source"]) == 8


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_possible_alias_keeps_the_read_inside_the_loop_that_writes_it(target):
    original, _ = lower(target, affine_banks, alias=True, forced=8)
    # The disjointness proof fails for the first bank before projection.
    # Its gain must still be loaded in that bank's loop, not in its preheader.
    source = original["source"]
    first, second = [m.start() for m in re.finditer(r"^    for ", source, re.M)]
    assert re.search(r"(?:tl\.load|ct\.gather)\(v2\b", source[first:second])
    assert not re.search(r"(?:tl\.load|ct\.gather)\(v2\b", source[:first])
    assert loads_inside(lower(target, rope_prefix)[0]["source"]) == 4
    assert loads_inside(lower(target, affine_banks, forced=8)[0]["source"]) == 2


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_grid_must_cover_all_distributed_intervals(target):
    views = [(4, 32, 4096, 128), (4, 8, 4096, 128)] + [(1, 4096, 128)] * 2
    cc, ir = specialize(target, rope, views)
    boundary = f"{target}@callable"
    with cc.derive(profile(target)) as compiler:
        stage = compiler.compile(ir, exit=target, through=boundary, text=True)
        # A power-of-two split is legal for a reduction but drops the last map.
        count = 20 if target == "cutile" else 40
        short = stage.replace(f"block.fold_split = {count}".encode(),
                              f"block.fold_split = {count * 4 // 5}".encode())
        assert short != stage
        with pytest.raises(CompilationError, match="inconsistent parallel map grid"):
            compiler.compile(short, exit=target, after=boundary)
        if target == "cutile":
            altered = stage.replace(b"block.parallel_map_grain = 2", b"block.parallel_map_grain = 3")
            assert altered != stage
            with pytest.raises(CompilationError, match="parallel map grain"):
                compiler.compile(altered, exit=target, after=boundary)


@pytest.mark.parametrize("kernel,a,b,rows,parts", [
    (affine_planes, 8, 4, 4096, 6),
    (affine_planes, 9, 7, 4096, 16),
    (affine_planes, 8, 4, 256, 12),
    (varying_planes, 8, 4, 4096, 12),
])
def test_rectangular_banks_keep_complete_coverage(kernel, a, b, rows, parts):
    gain = (a, rows, 64) if kernel is varying_planes else (rows, 64)
    views = [(a, rows, 64), (b, rows, 64), gain, (rows, 64)]
    cc, ir = specialize("cutile", kernel, views)
    cfg = profile("cutile")
    cfg["nodes"] = {"block": {"decisions": {
        "levels/execution/block::ordered-owners": {"candidate": "owners-8"}}}}
    with cc.derive(cfg) as c:
        image = json.loads(c.compile(ir, exit="cutile"))
    assert image["grid"] == [rows // 8, parts, 1]
    src = image["source"]
    if kernel is varying_planes:
        assert "ct.gather(" in src
        assert src.count("ct.store(") == 2
        return
    assert src.count("ct.store(") == 2 and src.count("ct.load(") == 4
    assert "ct.scatter(" not in src and "ct.gather(" not in src


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_only_dense_disjoint_parallel_banks_can_split(target):
    assert lower(target, affine_banks, forced=8)[0]["grid"][1] == 16
    assert lower(target, ordered_banks, forced=8)[0]["grid"][1] == 1
    assert lower(target, affine_banks, forced=8, alias=True)[0]["grid"][1] == 1
    assert lower(target, affine_banks, forced=8, overlapping=True)[0]["grid"][1] == 1


@pytest.mark.parametrize("a,b", [(8, 4), (9, 7)])
def test_distributed_affine_planes_execute_every_slab_once(a, b):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile")
    # Misrouting or repeating either bank changes at least one exact value.
    def planes(count):
        return (torch.arange(count, device="cuda", dtype=torch.float16)[:, None, None]
                + torch.ones((1, 4096, 64), device="cuda", dtype=torch.float16))
    first, second = planes(a), planes(b)
    gain = torch.full_like(first[0], 2)
    bias = torch.full_like(first[0], -1)
    product, offset = first * gain, second + bias
    I.jit(affine_planes, backend="cutile")(first, second, gain, bias)
    torch.testing.assert_close(first, product, rtol=0, atol=0)
    torch.testing.assert_close(second, offset, rtol=0, atol=0)


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("rows", [256, 261])
def test_two_map_banks_match_independent_reference(target, rows):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    rng = torch.Generator().manual_seed(13)

    def sample(*shape):
        return torch.randint(-8, 9, shape, generator=rng).to("cuda", torch.float32) / 8

    first, second = sample(rows, 9, 64), sample(rows, 7, 64)
    gain, bias = sample(rows, 64), sample(rows, 64)
    product, offset = first * gain[:, None], second + bias[:, None]
    I.jit(affine_banks, backend=target)(first, second, gain, bias)
    torch.testing.assert_close(first, product, rtol=0, atol=0)
    torch.testing.assert_close(second, offset, rtol=0, atol=0)
