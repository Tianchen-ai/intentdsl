"""Pack only independent, complete row maps into rectangular transfers."""

import json
import re

import intentdsl as I
import pytest

from compiler_profiles import profile, specialize
from examples.reductions.ops import batch_norm_training


@I.kernel
def channel_bias(x: I.In[I.f16, ("B", "C", "N")],
                 bias: I.In[I.f32, ("C",)],
                 y: I.Out[I.f16, ("B", "C", "N")]):
    for channel in I.parallel(x.dim(1)):
        y[:, channel, :] = I.cast(I.cast(x[:, channel, :], I.f32) + bias[channel], I.f16)


def lower(fn, *, partial=True, batch=32, width=4096, alias=False, strided=False, enable=True):
    x, ch = (batch, 64, width), (64,)
    norm = fn is batch_norm_training
    shapes = [x, ch, ch, ch, ch, x, ch, ch, None, None] if norm else [x, ch, x]
    cc, ir = specialize("cutile", fn, shapes)
    views = cc.configuration["exits"]["cutile"]["options"]["arguments"]
    if alias:
        views[5 if norm else 2]["alias_group"] = views[0]["alias_group"]
    if strided:
        views[0]["strides"][0] += width
    cfg = profile("cutile", 90)
    cfg["exits"]["cutile"]["options"].update(arguments=views, contiguous_owner_rows=enable)
    cfg["nodes"] = {"block": {"optimizations": {"levels/execution/block::partial-moments": partial}}}
    with cc.derive(cfg) as target:
        return json.loads(target.compile_runtime(ir, exit="cutile")[0])["source"]


@pytest.mark.parametrize("fn", [batch_norm_training, channel_bias])
def test_map_issue_count_is_reduced_without_changing_the_fold(fn):
    for partial in (True, False):
        src = lower(fn, partial=partial)
        match = re.search(r"ct.load\(v0,.*shape=\(32,1,(\d+)\)", src)
        assert match
        width = int(match.group(1))
        assert width * 32 > 2048 and width * 32 <= 16384
        assert f"in range(0,{4096 // width},1)" in src
        if fn is batch_norm_training:
            assert src.count("ct.reduce((") == 1
            assert "in range(0,131072,2048)" in src
            assert re.search(r"ct.load\(v0,.*shape=\(1,1,2048\).*allow_tma=True", src)
            assert width == 512 and "ct.gather(v0," not in src
            line, = (line for line in src.splitlines() if "ct.reduce((" in line)
            assert (len(line) - len(line.lstrip())) == (4 if partial else 8)


@pytest.mark.parametrize("options", [
    dict(strided=True), dict(alias=True), dict(width=4093), dict(batch=29), dict(enable=False)
])
def test_a_row_map_needs_matching_dense_nonaliasing_extents(options):
    src = lower(batch_norm_training, **options)
    assert not re.search(r"ct.load\(v0,.*shape=\((32|29),1,", src)


def test_channel_bias_exact_rows():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile")
    x = torch.randn((32, 64, 4096), device="cuda", dtype=torch.float16)
    bias = torch.randn((64,), device="cuda")
    result = torch.empty_like(x)
    I.jit(channel_bias, backend="cutile")(x, bias, result)
    torch.testing.assert_close(result, (x.float() + bias[None, :, None]).half(), rtol=0, atol=0)
