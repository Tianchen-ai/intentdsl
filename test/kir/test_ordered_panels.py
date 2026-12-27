"""Numerical and placement checks for projected ordered contractions."""
import pytest
import intentdsl as I
from examples.linalg.storage import block_sparse_matmul
from test_segmented_programs import specialize


def test_masked_product_uses_one_private_dot_per_enabled_coordinate():
    matrix = (4096, 4096)
    cc, _ = specialize("mojo", block_sparse_matmul, [matrix, matrix, (32, 32, 128), matrix])
    src = I.canonical_ir(block_sparse_matmul, dimensions={
        "M": 4096, "K": 4096, "N": 4096, "MB": 32, "NB": 32, "KB": 128,
    })
    formed = cc.compile(src, exit="mojo", through="cpu@formed", text=True)
    assert formed.count(b'"cpu.panel_matmul"') == 1
    assert formed.index(b"scf.if") < formed.index(b'"cpu.panel_matmul"')
    vector = cc.compile(src, exit="mojo", through="cpu@vectorized", text=True)
    assert b"vector.fma" in vector and b"cpu.register_panel" in vector


def test_masked_product_skips_disabled_nan_blocks():
    torch = pytest.importorskip("torch")
    rng = torch.Generator().manual_seed(170)
    a = torch.randn((64, 96), generator=rng).half()
    b = torch.randn((96, 192), generator=rng).half()
    mask = torch.tensor([[[1, 0, 0], [0, 0, 0], [255, 0, 1]],
                         [[0, 0, 1], [1, 0, 0], [1, 0, 1]]], dtype=torch.uint8)
    a[:, 32:64] = torch.nan
    out = torch.empty((64, 192), dtype=torch.float16)
    I.jit(block_sparse_matmul, backend="mojo").prepare(a, b, mask, outputs=(out,)).execute()
    expected = torch.zeros_like(out, dtype=torch.float32)
    for i, j, k in torch.nonzero(mask):
        rows = slice(i*32, (i+1)*32)
        cols = slice(j*64, (j+1)*64)
        depth = slice(k*32, (k+1)*32)
        expected[rows, cols] += a[rows, depth].float() @ b[depth, cols].float()
    torch.testing.assert_close(out, expected.half(), atol=0.002, rtol=0.002)
