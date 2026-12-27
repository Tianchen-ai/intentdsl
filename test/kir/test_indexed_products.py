"""Bounded pair expressions and exclusive indexed updates under strict math."""
import json

import pytest
import intentdsl as I
from examples.attention.latent_gradient import sparse_gradient_main
from test_segmented_programs import specialize


def test_shared_indexed_products_retain_ordered_dots():
    q, kv = (1, 4096, 64, 576), (1, 8192, 1, 576)
    shapes = [q, kv, (*q[:-1], 512), (1, 4096, 1, 2048), q[:-1], q[:-1], kv, q, None]
    base, _ = specialize("mojo", sparse_gradient_main, shapes)
    ir = I.canonical_ir(sparse_gradient_main, dimensions=dict(
        B=1, T=4096, K=8192, G=1, H=64, D=576, V=512, P=2048,
    )).replace(b"sparse_gradient_main", b"indexed_update")
    serial = base.compile(ir, exit="mojo", through="cpu@formed", text=True)
    assert serial.count(b'"cpu.panel_matmul"') == 5
    cc = base.derive({"exits": {"mojo": {"options": {"workers": 8, "calibration": "x86"}}}})
    formed = cc.compile(ir, exit="mojo", through="cpu@formed", text=True)
    assert formed.count(b'"cpu.panel_matmul"') == 7
    assert b"cpu.owners = 64" in formed
    assert formed.count(b"accumulate = true") == 1
    assert b"kir.atomic" not in formed and b"cpu.owner_atomic" not in formed
    vectorized = cc.compile(ir, exit="mojo", through="cpu@vectorized", text=True)
    assert vectorized.count(b"cpu.ordered_panel") == 7
    assert b"vector.fma" not in vectorized
    emitted = json.loads(cc.compile(ir, exit="mojo"))
    assert emitted["fp_contract"] == "off"
    assert "fma(" not in emitted["source"].split("def owner_task(")[-1]
    # A different upper bound is no longer proof of a valid target row.
    bad = ir.replace(b'opcode = "lt"', b'opcode = "le"')
    assert bad != ir
    fallback = cc.compile(bad, exit="mojo", through="cpu@formed", text=True)
    assert b"cpu.panel_matmul" not in fallback


@pytest.mark.parametrize("length,groups,count", [(3, 2, 64), (16, 1, 256)])
def test_duplicate_selected_rows_with_initial_gradient(length, groups, count, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setenv("INTENT_CPU_THREADS", "4")
    rng = torch.Generator().manual_seed(182)
    width = 16 // groups
    q = torch.zeros(1, length, 16, 32, dtype=torch.bfloat16)
    q[..., 0] = 1.375
    kv = torch.randn(1, 5, groups, 32, generator=rng).bfloat16()
    kv[..., 0] = 0
    dy = torch.randn(1, length, 16, 17, generator=rng).bfloat16()
    selected = torch.randint(-1, 6, (1, length, groups, count), generator=rng, dtype=torch.int32)
    selected[..., :40] = 0
    logs = torch.randint(0, 4, q.shape[:-1], generator=rng).float()
    delta = torch.randn(q.shape[:-1], generator=rng)
    acc = torch.randn(kv.shape, generator=rng)
    got = torch.empty_like(q)
    expected = acc.clone()
    scale = .375
    # Orthogonal query/key features give exactly zero scores, so exp2
    # evaluates only at small integers. All remaining operations and BF16
    # roundings can be compared exactly, including repeated updates.
    reference = torch.empty_like(q)
    for t in range(length):
        for g in range(groups):
            h = slice(g * width, (g + 1) * width)
            ids = selected[0, t, g].long()
            valid = (ids >= 0) & (ids <= t) & (ids < 5)
            safe = torch.where(valid, ids, 0)
            keys = kv[0, safe, g].float()
            do = torch.nn.functional.pad(dy[0, t, h].float(), (0, 15))
            p = torch.where(valid[None], torch.exp2(-logs[0, t, h, None]), 0.)
            dp = torch.zeros(width, count)
            for d in range(32):
                dp += do[:, d, None] * keys[:, d]
            ds = ((dp - delta[0, t, h, None]) * p * scale).bfloat16().float()
            dk = torch.zeros(count, 32)
            dv = torch.zeros_like(dk)
            for r in range(width):
                dk += ds[r, :, None] * q[0, t, g * width + r].float()
                dv += p[r, :, None].bfloat16().float() * do[r]
            update = dk + dv
            dq = torch.zeros(width, 32)
            for i in range(count):
                dq += ds[:, i, None] * keys[i]
                if valid[i]:
                    expected[0, safe[i], g] += update[i]
            reference[0, t, h] = dq.bfloat16()
    kernel = I.jit(sparse_gradient_main, backend="mojo")
    kernel.prepare(q, kv, dy, selected, logs, delta, acc, scale, outputs=(got,)).execute()
    torch.testing.assert_close(got, reference, rtol=0., atol=0.)
    torch.testing.assert_close(acc, expected, rtol=0., atol=0.)
    # An invalid row still receives the literal +0 adjustment. A skipped
    # update would leave the sign of the zero in the initial state intact.
    acc.fill_(-0.)
    selected.fill_(-1)
    kernel.prepare(q, kv, dy, selected, logs, delta, acc, scale, outputs=(got,)).execute()
    assert not torch.signbit(acc[:, 0]).any()
    assert torch.signbit(acc[:, 1:]).all()
