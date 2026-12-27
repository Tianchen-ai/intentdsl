"""Exercise the BANG C prefix primitive with arbitrary global offsets."""
import json

import pytest
from compiler_profiles import specialize
from examples.attention.online import online_attention_f32


def runtime_source():
    cc, ir = specialize("bangc", online_attention_f32, [(8, 128, 32)] * 4 + [None])
    with cc:
        source = json.loads(cc.compile(ir, exit="bangc"))["source"]
    return source.split("__mlu_global__")[0]


def test_disjoint_prefix_uses_scratch_bounded_signed_strides():
    source = runtime_source()
    assert "2 * span <= count" in source
    assert "NRAM2NRAM, Columns * 4, -4, Rows - 1" in source
    assert "__vv_index" in source


@pytest.mark.parametrize("rows,cols", [(2, 64), (8, 64), (64, 128), (128, 64)])
def test_every_intersecting_prefix_and_integer_wrap(rows, cols):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    from intentdsl.runtime.bangc.cache.native import Native

    # Like the callable emitter, send i64 values as two words. Increment
    # the low word with carry before reconstructing the origin. Device
    # scalar addition can discard the top 16 bits on MTP-372.
    body = r"""
__mlu_global__ void tile(float *x, float *y, unsigned rlo, unsigned rhi,
                          unsigned clo, unsigned chi, int n, int fill) {

    long long col = (long long)(((unsigned long long)chi << 32) | clo);
    __nram__ float a[COUNT] __attribute__((aligned(128)));
    __nram__ float b[COUNT] __attribute__((aligned(128)));
    __nram__ float scratch[COUNT] __attribute__((aligned(128)));
    union { unsigned u; float f; } bits;
    bits.u = unsigned(fill);
    for (int t = taskId; t < n; t += taskDim) {
        __memcpy(a, x, COUNT * 4, GDRAM2NRAM);
        auto *dst = (t & 1) ? a : b;
        unsigned lo = rlo + unsigned(t / 2);
        unsigned hi = rhi + unsigned(lo < rlo);
        long long row = (long long)(((unsigned long long)hi << 32) | lo);
        select_panel_prefix<ROWS, COLS>(dst, a, scratch, row, col, bits.f);
        __sync_compute();
        __memcpy(y + t * COUNT, dst, COUNT * 4, NRAM2GDRAM);
    }
}
extern "C" int intent_enqueue(float *x, long long, long long,
                               float *y, long long, long long,
                               long long row, long long col, long long n,
                               int fill, void *queue) {
    cnrtDim3_t dim = {16, 1, 1};
    tile<<<dim, cnrtFuncTypeBlock, (cnrtQueue_t)queue>>>(x, y, (unsigned)row,
        (unsigned)((unsigned long long)row >> 32), (unsigned)col,
        (unsigned)((unsigned long long)col >> 32), (int)n, fill);
    return int(cnrtGetLastError());
}
"""
    code = runtime_source() + body.replace("COUNT", str(rows * cols)).replace(
        "ROWS", str(rows)).replace("COLS", str(cols))
    row = dict(id=0, rows=rows, width=cols, pitch=cols, bytes=0)
    native = Native(code, row, [dict(dims=["N"], dtype="f32")] * 2)
    bits = torch.tensor([0, -2147483648, 0x7f800000, -8388608, 0x7fc03412,
                         0x7f800111, -17, 0x3f800000], dtype=torch.int32)
    x = bits.repeat(rows * cols // 8)
    src = x.mlu()
    hi = (1 << 63) - 1
    for r, c, count, fill in [(-rows, 0, cols + rows + 1, 0),
                              (2**42 - rows, 2**42, cols + rows + 1, -8388608),
                              (hi - 1, hi - 3, 1, 0x7fc01234),
                              (-hi, hi - 2, 1, -2147483648),
                              (hi - 1000, -hi, 1, 0x123456),
                              (-hi, hi - 1000, 1, -8388608),
                              (-1, -3, 2, -8388608),
                              (hi - 3, -hi, 1, -8388608),
                              (-hi, -hi, 1, 0),
                              (2**32 - rows, 2**32 - 1, 2 * rows, 0x3f800000)]:
        t = count * 2
        dst = torch.empty(t * x.numel(), dtype=torch.int32, device="mlu")
        assert native.launch(src.data_ptr(), x.numel(), 1, dst.data_ptr(), dst.numel(), 1,
                             r, c, t, fill, torch.mlu.current_stream().mlu_stream) == 0
        row_idx = r + (torch.arange(t) // 2)[:, None, None] + torch.arange(rows)[:, None]
        mask = (c + torch.arange(cols)) <= row_idx
        expected = torch.where(mask, x.view(rows, cols), fill)
        assert torch.equal(dst.cpu().view_as(expected), expected)
