"""Verify decoded MX8 right panels against the selected physical leading dimension."""
import json
import math
import os
import re
import shutil

import pytest

import intentdsl as I
from examples import fp8_gemm


def plan(n=1025, transposed=True, *, m=31, g=3, l2=2097152):
    shapes = [(m, g, 32), (m, g), (g, 32, n), (g, n), (m, n)]
    views = [dict(shape=list(s), strides=[math.prod(s[j+1:]) for j in range(len(s))], alias_group=i)
             for i, s in enumerate(shapes)]
    if transposed:
        views[2]["strides"] = [32, 1, 32*g]
        views[3]["strides"] = [1, g]
    options = dict(arguments=views, workers=8, vector_bits=512, vector_registers=32,
                   l1_cache_bytes=49152, l2_cache_bytes=l2, calibration="x86",
                   features=["avx512f", "avx2", "onednn_runtime"])
    return I.Compiler(configuration={"exits": {"mojo": {"options": options}}}), I.canonical_ir(fp8_gemm)


@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.usefixtures("require_brgemm")
def test_scale_order_and_panel_pitch(transposed):
    cc, root = plan(transposed=transposed)
    with cc:
        ir = cc.compile(root, exit="mojo", through="cpu@buffers", text=True)
        pkg = json.loads(cc.compile(root, exit="mojo"))
    assert b'decode-mx8-panel-rhs' in ir and b'decoded-mx8-panels' in ir
    nr = int(re.search(rb'cpu.output_tile = array<i64: \d+, (\d+)', ir)[1])
    assert f'elements = {math.ceil(1025/nr)*96*nr} : i64'.encode() in ir
    assert f', 96LL, {nr}LL,' in pkg["host"] and ', 96LL, 1025LL,' not in pkg["host"]


@pytest.mark.usefixtures("require_brgemm")
def test_decoded_footprint_drives_residency():
    for capacity in (524288, 2097152):
        cc, root = plan(n=14336, m=4096, g=128, l2=capacity)
        with cc:
            ir = cc.compile(root, exit="mojo", through="cpu@buffers", text=True)
        mr, nr = map(int, re.search(rb'cpu.output_tile = array<i64: (\d+), (\d+)', ir).groups())
        group = int(re.search(rb'cpu.column_group = (\d+)', ir)[1])
        permitted = [n for n in (2, 3, 4) if (mr + n * nr) * 4096 * 4 <= capacity * 7 // 8]
        assert group == max([1] + permitted)


@pytest.mark.parametrize("change,reason", [
    (lambda ir: ir.replace(b'decode-mx8-panel-rhs', b'decode-mx8-rhs'), 'layouts disagree'),
    (lambda ir: ir.replace(b'scale_column_axis = 1', b'scale_column_axis = 0'), 'scale axes'),
    (lambda ir: re.sub(rb'elements = \d+ : i64, placement = "heap", role = "rhs-panels"',
                       b'elements = 1 : i64, placement = "heap", role = "rhs-panels"', ir), 'capacity'),
])
@pytest.mark.usefixtures("require_brgemm")
def test_checkpoint_rechecks_decoded_storage(change, reason):
    cc, root = plan()
    with cc:
        ir = cc.compile(root, exit="mojo", through="cpu@buffers", text=True)
        bad = change(ir)
        assert bad != ir
        with pytest.raises(I.CompilationError, match=reason):
            cc.compile(bad, exit="mojo", after="cpu@buffers")


@pytest.mark.parametrize("transposed", [False, True])
def test_real_mx8_tail_scales_and_subnormals(transposed):
    if not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    check_tail("mojo", transposed)


@pytest.mark.parametrize("transposed", [False, True])
def test_rvv_mx8_tail_scales_and_subnormals(transposed):
    from rvv_support import require_rvv
    require_rvv()
    check_tail("rvv", transposed)


@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("packed", [False, True])
def test_rvv_flat_and_packed_decode_share_scale_lookup(transposed, packed):
    from rvv_support import vector_options
    cc, root = plan(transposed=transposed)
    opts = vector_options(arguments=cc.configuration["exits"]["mojo"]["options"]["arguments"])
    config = {"exits": {"rvv": {"options": opts}},
              "nodes": {"cpu": {"decisions": {"levels/execution/cpu::matrix-partition": {
                  "candidate": "4x32x64-rvv-f32-panel-fma" + ("-pack" if packed else "")}}}}}
    with cc.derive(config) as c:
        ir = c.compile(root, exit="rvv", through="cpu@buffers", text=True)
        assert (b"decode-mx8-panel-rhs" in ir) == packed
        host = json.loads(c.compile(ir, exit="rvv", after="cpu@buffers"))["host"]
        assert "g_mx8_scale[" in host and "g_mx8_val[" in host
        assert "cpu.mx8_decode_element" not in host


def check_tail(backend, transposed):
    torch = pytest.importorskip("torch")
    gen = torch.Generator().manual_seed(3294)
    m, g, n = 31, 3, 1025
    a = torch.randn(m, g, 32, generator=gen).to(torch.float8_e4m3fn)
    b = torch.randn(g, 32, n, generator=gen).to(torch.float8_e4m3fn)
    sa = torch.randint(121, 134, (m, g), generator=gen, dtype=torch.uint8)
    sb = torch.randint(121, 134, (g, n), generator=gen, dtype=torch.uint8)
    # Include the reserved NaN scale and the smallest finite E8M0 scale.
    sb[0, -1] = 255
    sb[:, -2] = 0
    if transposed:
        b = b.permute(2, 0, 1).contiguous().permute(1, 2, 0)
        sb = sb.T.contiguous().T
    kernel = I.jit(fp8_gemm, backend=backend)
    if backend == "rvv":
        with kernel.compilation_target(a, sa, b, sb) as cc:
            ir = cc.compile(I.canonical_ir(fp8_gemm), exit="rvv", through="cpu@buffers", text=True)
            assert b"decode-mx8-panel-rhs" in ir
    y = kernel(a, sa, b, sb)
    left = a.float() * torch.exp2(sa.float()-127)[..., None]
    right = b.float() * torch.exp2(sb.float()-127)[:, None, :]
    right[0, :, -1] = torch.nan
    ref = left.reshape(m, -1) @ right.reshape(-1, n)
    torch.testing.assert_close(y, ref, atol=1e-4, rtol=1e-5, equal_nan=True)
    assert torch.isnan(y[:, -1]).all()
    assert (y[:, -2] != 0).any()
