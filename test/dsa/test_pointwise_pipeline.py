"""Block DMA may overlap local maps only with disjoint, aligned live banks."""
import json
import re

import pytest

import intentdsl as I
from examples import relu


@I.kernel
def twice(x: I.In[I.f32, ("M", "N")], out: I.Out[I.f32, ("M", "N")]):
    out[:, :] = x[:, :] + x[:, :]


@I.kernel
def clip_at_zero(x: I.In[I.f32, ("M", "N")], out: I.Out[I.f32, ("M", "N")]):
    out[:, :] = I.maximum(x[:, :], 0.)


@I.kernel
def clip_at_one(x: I.In[I.f32, ("M", "N")], out: I.Out[I.f32, ("M", "N")]):
    out[:, :] = I.maximum(x[:, :], 1.)


def compile_pointwise(author, rows, cols, pitch=None, *, overlap=True, native=True):
    opts = dict(calibration="mlu370", clusters=4, cores=4, isa=372,
                nram_bytes=786432, sram_bytes=4194304, wram_bytes=1048576,
                arguments=[dict(shape=[rows, cols], strides=[pitch or cols, 1],
                                alias_group=i) for i in range(2)])
    opts["pointwise_lookahead"] = overlap
    config = {"options": opts, "optimizations": {"exits/bangc::local-intrinsics": native}}
    with I.Compiler(configuration={"exits": {"bangc": config}}) as cc:
        ir = I.canonical_ir(author)
        supplied = cc.compile(ir, exit="bangc", through="dsa@supplied", text=True)
        package = json.loads(cc.compile(ir, exit="bangc"))
        return supplied, package["source"]


@pytest.mark.parametrize("author,width,intrinsic", [
    (relu, 65536, "positive_half_or_nan(v"), (twice, 32768, "__bang_add("),
])
def test_alternating_whole_views_preserve_the_vector_map(author, width, intrinsic):
    ir, source = compile_pointwise(author, 51, width)
    # Uneven work distribution, some participants finish on each bank.
    assert ir.count(b"scf.if ") >= 2 and b"iter_args" in ir
    assert source.count("__memcpy_async(") == 3 and source.count("for (") == 1
    assert source.index("GDRAM2NRAM") < source.index("for (")
    assert source.rindex("GDRAM2NRAM") < source.index(intrinsic)
    assert source.index(intrinsic) < source.index("__sync_compute()")
    assert source.index("__sync_compute()") < source.index("NRAM2GDRAM")
    assert source.index("NRAM2GDRAM") < source.rindex("__sync_io()")
    assert source.count(f"[{width * 2}]") == 2


@pytest.mark.parametrize("author,width,intrinsic", [
    (relu, 65536, "positive_half_or_nan(v"), (twice, 32768, "__bang_add("),
])
def test_dma_and_local_body_are_independent_at_fixed_lane_count(author, width, intrinsic):
    for overlap in (False, True):
        for native in (False, True):
            ir, source = compile_pointwise(author, 51, width, overlap=overlap, native=native)
            assert ("__memcpy_async(" in source) == overlap
            assert (intrinsic in source) == native
            assert source.count("for (") == (1 if native else 2)
            assert f"({width}LL)" in source and b'"dsa.local_map"' in ir


@pytest.mark.parametrize("rows,cols,pitch", [
    (8, 65536, None), (51, 65535, None), (51, 65536, 65537),
])
def test_short_strided_and_partial_views_keep_the_bounded_path(rows, cols, pitch):
    _, source = compile_pointwise(relu, rows, cols, pitch)
    assert "__memcpy_async(" not in source
    assert "positive_half_or_nan(v" in source


@pytest.mark.parametrize("author,width,dtype", [
    (relu, 65536, "float16"), (twice, 32768, "float32"),
])
def test_device_alternating_banks_and_final_drain(author, width, dtype):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    x = torch.randn((51, width), generator=torch.Generator().manual_seed(413)).to(getattr(torch, dtype))
    x[:, :6] = torch.tensor([float("inf"), -float("inf"), float("nan"), -0., 0., -1.])
    x[:, -1] = torch.arange(51)
    ref = x.relu() if author is relu else x + x
    device = x.to("mlu")
    for overlap in (False, True):
        for native in (False, True):
            cfg = {"exits": {"bangc": {
                "options": {"pointwise_lookahead": overlap},
                "optimizations": {"exits/bangc::local-intrinsics": native},
            }}}
            y = I.jit(author, backend="bangc", configuration=cfg)(device).cpu()
            torch.testing.assert_close(y, ref, equal_nan=True, rtol=0, atol=0)
            if author is relu:
                assert not torch.signbit(y[:, 3:5]).any()


def test_sign_filter_requires_a_disjoint_full_bank_on_replay():
    from compiler_profiles import specialize
    c, s = specialize("bangc", relu, [(64, 256)] * 2)
    ir = c.compile(s, exit="bangc", through="bangc@callable", text=True).decode()
    gate = re.search(r'"bangc_src.positive_half_or_nan"\((%\w+), (%\w+), (%\w+)\)', ir)
    assert gate and gate[1] != gate[2]
    code = json.loads(c.compile(ir, exit="bangc", after="bangc@callable"))["source"]
    assert "fuse.nram.s16" in code and ".ge(" in code and ".mul(" in code
    aliased = ir.replace(gate[0], gate[0].replace(gate[2], gate[1]))
    with pytest.raises(I.CompilationError):
        c.compile(aliased, exit="bangc", after="bangc@callable")


def test_sign_filter_preserves_every_binary16_encoding_on_device():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    values = torch.arange(65536, dtype=torch.int32).short().reshape(64, 1024)
    expected = torch.where(values >= -1023, values, 0)
    output = I.jit(relu, backend="bangc")(values.view(torch.float16).to("mlu"))
    assert torch.equal(output.cpu().view(torch.int16), expected)


@pytest.mark.parametrize("author, rows, grid", [
    (relu, 64, 8), (relu, 256, 16), (clip_at_zero, 64, 8),
    (clip_at_zero, 128, 16), (clip_at_one, 64, 16), (twice, 64, 16),
])
def test_only_complete_short_native_maps_share_dma(author, rows, grid):
    from compiler_profiles import specialize
    c, s = specialize("bangc", author, [(rows, 256)] * 2)
    data = json.loads(c.compile(s, exit="bangc"))
    assert data["grid"][0] == grid
    assert ("positive_float_or_nan(v" in data["source"]) == (author is clip_at_zero)


def test_sign_filter_full_precision_requires_aligned_disjoint_storage():
    from compiler_profiles import specialize
    c, s = specialize("bangc", clip_at_zero, [(64, 256)] * 2)
    ir = c.compile(s, exit="bangc", through="bangc@callable", text=True).decode()
    gate = re.search(r'"bangc_src.positive_float_or_nan"\((%\w+), (%\w+), (%\w+)\)', ir)
    assert gate and gate[1] != gate[2]
    assert "fuse.nram.s32" in json.loads(c.compile(ir, exit="bangc", after="bangc@callable"))["source"]
    for bad in [ir.replace(gate[0], gate[0].replace(gate[2], gate[1])),
                ir.replace("exits/bangc::positive-float", "exits/bangc::positive-half")]:
        with pytest.raises(I.CompilationError):
            c.compile(bad, exit="bangc", after="bangc@callable")


@pytest.mark.parametrize("rows", [64, 6144])
def test_sign_filter_preserves_binary32_payloads_and_subnormals(rows):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    gen = torch.Generator().manual_seed(713)
    bits = torch.randint(-(1 << 31), 1 << 31, (rows, 256), dtype=torch.int32, generator=gen)
    bits[:, :10] = torch.tensor([-(1 << 31), -(1 << 31) + 1, -0x800000, -0x7fffff, -1,
                                0, 1, 0x7f800000, 0x7f800001, 0x7fffffff])
    x = bits.to("mlu").view(torch.float32)
    out = I.jit(clip_at_zero, backend="bangc")(x)
    assert torch.equal(out.view(torch.int32).cpu(), torch.where(bits >= -0x7fffff, bits, 0))
