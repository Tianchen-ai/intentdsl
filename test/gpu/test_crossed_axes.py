"""One publication whose dense axis crosses a dense axis of a read."""
import json
import pytest

import intentdsl as I
from examples.elementwise.ops import transpose
from examples.indexing.relations import transpose_axes
from examples.recurrences.ops import causal_convolution


@I.kernel
def clipped_swap(x: I.In[I.f16, ("M", "N")], y: I.Out[I.f16, ("N", "M")]):
    for i in I.parallel(y.dim(0)):
        for j in I.parallel(y.dim(1)):
            y[i, j] = I.gather(x, (j, i), j + 1 < x.dim(0), I.f16(0))


def swap_source(target, fn, m, n, *, alias=False, native=True):
    args = [dict(shape=[m, n], strides=[n, 1], alias_group=0),
            dict(shape=[n, m], strides=[m, 1], alias_group=0 if alias else 1)]
    opts = dict(sm=90, calibration="sm90", sm_count=132, registers=65536, warp_size=32,
                max_threads=1024, index_bits=32, dynamic_shared_per_block=232448,
                shared_per_block=49152, arguments=args)
    if target == "cutile":
        opts["contiguous_owner_rows"] = native
    with I.Compiler(configuration={"exits": {target: {"options": opts}}}) as cc:
        return json.loads(cc.compile_runtime(I.canonical_ir(fn), exit=target)[0])


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("shape", [(128, 256), (129, 256), (128, 259), (4093, 8191)])
def test_layout_permutation_and_explicit_axes_have_the_same_owner_grid(target, shape):
    a = swap_source(target, transpose_axes, *shape)
    b = swap_source(target, transpose, *shape)
    assert a["grid"] == b["grid"] and a["grid"][1] > 1
    for source in (a["source"], b["source"]):
        if target == "cutile":
            assert source.count("ct.load(") == source.count("ct.store(") == 1
            assert "ct.gather(" not in source and "ct.scatter(" not in source
            assert "ct.transpose(" in source
        else:
            assert "tl.trans(" in source


def test_partial_rectangle_does_not_swallow_user_predicates():
    checked = swap_source("cutile", clipped_swap, 129, 259)["source"]
    assert "ct.gather(" in checked
    indexed = swap_source("cutile", transpose_axes, 129, 259, native=False)["source"]
    assert "ct.gather(" in indexed and "ct.scatter(" in indexed
    aliased = swap_source("cutile", transpose_axes, 256, 256, alias=True)
    assert aliased["grid"][1] == 1


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("shape", [(128, 256), (129, 256), (128, 259), (129, 259)])
def test_swapped_axes_preserve_tails_and_output_guards_on_device(target, shape):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile" if target == "cutile" else "triton")
    m, n = shape
    x = (torch.arange(m * n, device="cuda") % 37).half().reshape(m, n)
    for author in (transpose, transpose_axes, clipped_swap):
        storage = torch.full((n, m + 1), -9, dtype=x.dtype, device="cuda")
        y = storage[:, :m]
        I.jit(author, backend=target).prepare(x, outputs=(y,)).execute()
        expected = x.T.contiguous()
        if author is clipped_swap:
            expected[:, -1] = 0
        torch.testing.assert_close(y, expected, rtol=0, atol=0)
        assert (storage[:, m] == -9).all()


@I.kernel
def difference_of_neighbors(x: I.In[I.f32, ("B", "C", "N")],
                            y: I.Out[I.f32, ("B", "C", "N")]):
    for b in I.parallel(x.dim(0)):
        for c in I.parallel(x.dim(1)):
            for i in I.parallel(x.dim(2)):
                a = I.gather(x, (b, c, i - 2), i - 2 >= 0, I.f32(0))
                b1 = I.gather(x, (b, c, i - 1), i - 1 >= 0, I.f32(0))
                y[b, c, i] = b1 - a


@I.kernel
def lagged_difference(x: I.In[I.f32, ("B", "C", "N")],
                      y: I.Out[I.f32, ("B", "C", "N")]):
    for b in I.parallel(x.dim(0)):
        for c in I.parallel(x.dim(1)):
            for i in I.parallel(x.dim(2)):
                prev = I.gather(x, (b, c, i - 3), i >= 3, I.f32(0))
                y[b, c, i] = x[b, c, i] - prev


def specialize(target, fn=causal_convolution, *, width=4, channels=4096,
               length=4096, transposed=True, overlap=False):
    dims = [4, channels, length]
    contiguous = [channels * length, length, 1]
    strides = [channels * length, 1, channels] if transposed else contiguous
    views = [dict(shape=dims, strides=strides, alias_group=0)]
    if fn is causal_convolution:
        views.extend([
            dict(shape=[channels, width], strides=[width, 1], alias_group=1),
            dict(shape=[channels], strides=[1], alias_group=2),
        ])
    views.append(dict(shape=dims, strides=contiguous, alias_group=0 if overlap else 3))
    cfg = dict(sm=90, calibration="sm90", sm_count=132, registers=65536, warp_size=32,
               max_threads=1024, index_bits=32, dynamic_shared_per_block=232448,
               shared_per_block=49152, arguments=views)
    source = (I.canonical_ir(fn, dimensions={"Element": "bf16"})
              if fn is causal_convolution else I.canonical_ir(fn))
    return I.Compiler(configuration={"exits": {target: {"options": cfg}}}), source


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_consecutive_offsets_are_merged_but_a_gap_is_not(target):
    for fn, expected in [(difference_of_neighbors, 1), (lagged_difference, 0)]:
        cc, src = specialize(target, fn)
        with cc:
            code = json.loads(cc.compile(src, exit=target))["source"]
        assert code.count("tl.join(" if target == "triton" else "ct.cat(") == expected
        if expected:
            assert code.count("tl.load(v0+" if target == "triton" else "ct.gather(v0,") == 3


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("fn", [lagged_difference, causal_convolution])
def test_complementary_stride_maps(target, fn):
    cc, source = specialize(target, fn)
    with cc:
        formed = cc.compile(source, exit=target, through="block@formed", text=True)
        assert b'axes = array<i64: 0, 2>' in formed
        assert b"block.owner_effect_guard" in formed
        pkg = json.loads(cc.compile(source, exit=target))
        assert pkg["grid"][1] > 1 and "mask=" in pkg["source"]
        assert ("tl.trans(" if target == "triton" else "ct.transpose(") in pkg["source"]
        cfg = {"nodes": {"block": {"optimizations": {
            "levels/execution/block::expose-strided-planes": False,
        }}}}
        with cc.derive(cfg) as plain:
            old = plain.compile(source, exit=target, through="block@formed", text=True)
            assert b'axes = array<i64: 0, 1, 2>' in old


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("opts", [
    dict(transposed=False), dict(width=64), dict(channels=7), dict(overlap=True),
])
def test_no_transpose_without_independent_storage_and_short_inner_loop(target, opts):
    cc, src = specialize(target, **opts)
    with cc:
        ir = cc.compile(src, exit=target, through="block@formed", text=True)
    assert b'axes = array<i64: 0, 1, 2>' in ir and b"block.owner_effect_guard" not in ir


@pytest.mark.parametrize("width", [2, 3, 4])
def test_complete_split_plane_groups_only_full_dense_inputs(width):
    cc, ir = specialize("cutile", width=width, channels=192, length=256)
    with cc:
        source = json.loads(cc.compile_runtime(ir, exit="cutile")[0])["source"]
        disable = {"exits": {"cutile": {"options": {"contiguous_owner_rows": False}}}}
        with cc.derive(disable) as old:
            control = json.loads(old.compile_runtime(ir, exit="cutile")[0])["source"]
    assert "ct.store(" in source and "ct.scatter(" not in source
    group = 2 if width == 2 else 4
    assert source.count("ct.gather(v0,") == width + group - 1
    assert source.count("ct.cat(") == group - 1
    assert source.count("mask=") >= width + group - 1
    assert source.count("ct.load(v2,") == 1
    assert source.count("ct.load(v1,") == (width != 3)
    assert source.count("ct.extract(") == (0 if width == 3 else width)
    assert "ct.store(" not in control and "ct.scatter(" in control
    assert "ct.extract(" not in control


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("width", [3, 4, 5, 8])
def test_adjacent_outputs_share_their_masked_neighbor_reads(target, width):
    cc, ir = specialize(target, width=width)
    with cc:
        data = json.loads(cc.compile_runtime(ir, exit=target)[0])
    source = data["source"]
    load, join = ("tl.load(v0+", "tl.join(") if target == "triton" else ("ct.gather(v0,", "ct.cat(")
    group = 8 if target == "triton" and width >= 4 else 4
    assert source.count(load) == width + group - 1 < width * group
    assert source.count(join) == group - 1
    if target == "triton":
        assert source.count("tl.div_rn(") == group
        assert source.count("libdevice.exp(") == group
        assert "tl.sigmoid(" not in source
    assert data["grid"] == [256, 64, 1]


@pytest.mark.parametrize("channels,length", [(193, 256), (192, 257)])
def test_partial_planes_keep_independent_masks(channels, length):
    cc, ir = specialize("cutile", channels=channels, length=length)
    with cc:
        source = json.loads(cc.compile_runtime(ir, exit="cutile")[0])["source"]
    assert "ct.scatter(" in source and "ct.store(" not in source
    assert "ct.extract(" not in source and "mask=" in source


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_batched_complete_planes_keep_owner_and_member_indices(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile" if target == "cutile" else "triton")
    g = torch.Generator().manual_seed(383)

    def sample(*shape):
        return (torch.randint(-8, 9, shape, generator=g) / 8).to("cuda", torch.bfloat16)

    x = sample(4, 256, 192).transpose(1, 2)
    diffs = x.float().contiguous()
    diffs[..., 3:] -= x[..., :-3].float()
    y = I.jit(lagged_difference, backend=target)(x.float())
    torch.testing.assert_close(y, diffs, rtol=0, atol=0)
    w, bias = sample(192, 4), sample(192)
    windows = torch.nn.functional.pad(x.float(), (3, 0)).unfold(-1, 4, 1)
    ref = torch.nn.functional.silu((windows * w.float()[:, None]).sum(-1) + bias.float()[:, None])
    actual = I.jit(causal_convolution, backend=target)(x, w, bias)
    torch.testing.assert_close(actual, ref.bfloat16(), rtol=0, atol=0)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_masked_strided_neighbors_and_both_tails(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile" if target == "cutile" else "triton")
    x = torch.arange(3 * 131 * 79, dtype=torch.float32, device="cuda").reshape(3, 131, 79).transpose(1, 2)
    y = torch.full(x.shape, torch.nan, device="cuda")
    ref = x.contiguous()
    ref[..., 3:] -= x[..., :-3]
    I.jit(lagged_difference, backend=target)(x, y)
    torch.testing.assert_close(y, ref, atol=0, rtol=0)
    values = (x % 5).bfloat16()
    w = ((torch.arange(79 * 3, device="cuda").reshape(79, 3) % 9 - 4)/8).bfloat16()
    bias = ((torch.arange(79, device="cuda") % 11 - 5)/8).bfloat16()
    shifted = torch.nn.functional.pad(values.float(), (2, 0)).unfold(-1, 3, 1)
    expected = torch.nn.functional.silu((shifted * w.float()[:, None]).sum(-1) + bias.float()[:, None])
    actual = I.jit(causal_convolution, backend=target)(values, w, bias)
    torch.testing.assert_close(actual, expected.bfloat16(), atol=0, rtol=0)
