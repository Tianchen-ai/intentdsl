"""One shared lane dot and one per-column dot over the incoming state."""
import json

import pytest

import intentdsl as I
from examples.recurrences.segments import linear_attention_scan
from test_segmented_programs import specialize


def build(t=128, d=32, n=32):
    q, v = (8, t, d), (8, t, n)
    return specialize("bangc", linear_attention_scan, [q, q, v, v, (8, d, n)])


@pytest.mark.parametrize("t,n", [(7, 32), (128, 32), (129, 64), (65, 96)])
def test_reduction_axis_and_complete_time_strips(t, n):
    cc, src = build(t, n=n)
    with cc:
        ir = cc.compile(src, exit="bangc", through="dsa@supplied", text=True)
        assert ir.count(b'"dsa.periodic_scale"') == 2
        assert ir.count(b'"dsa.fragment_sum"') == int(t % 32 != 0)
        assert ir.count(b'"dsa.column_sum"') == 1 + int(t % 32 == 0)
        assert b'"dsa.panel_reduce"' not in ir
        code = json.loads(cc.compile(src, exit="bangc"))["source"].split("__mlu_global__")[-1]
    assert code.count("GDRAM2NRAM") == 3 and code.count("NRAM2GDRAM") == 2
    recurrence = code[code.rindex("for (", 0, code.rindex("__bang_cycle_mul")):]
    assert "GDRAM2NRAM" not in recurrence
    assert recurrence.count("__bang_cycle_mul") == 2
    assert recurrence.count("NRAM2NRAM") == 1


@pytest.mark.parametrize("why", ["partial", "unlicensed", "large", "depth"])
def test_requires_full_independent_rows_and_a_legal_local_sum(why):
    cc, src = build(4096 if why == "large" else 128, d=16 if why == "depth" else 32,
                    n=31 if why == "partial" else 32)
    with cc:
        if why == "unlicensed":
            src = cc.compile(src, exit="bangc", through="block@formed", text=True)
            edited = src.replace(b' {fastmath = #arith.fastmath<reassoc>}', b'')
            assert edited != src
            ir = cc.compile(edited, exit="bangc", after="block@formed",
                            through="dsa@supplied", text=True)
        else:
            ir = cc.compile(src, exit="bangc", through="dsa@supplied", text=True)
        assert b'"dsa.periodic_scale"' not in ir


@pytest.mark.parametrize("t,n", [(7, 32), (128, 32), (129, 64), (65, 96)])
def test_device_preserves_incoming_projection_and_final_state(t, n):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    if not torch.mlu.is_available():
        pytest.skip("requires MLU")
    rng = torch.Generator().manual_seed(601)
    def exact(d):
        return torch.randint(-2, 3, (8, t, d), generator=rng).float() / 4
    q, k, v = exact(32), exact(32), exact(n)
    state = (k[..., None] * v[..., None, :]).cumsum(1)
    ref = (state * q[..., None]).sum(2)
    out, final = I.jit(linear_attention_scan, backend="bangc")(q.mlu(), k.mlu(), v.mlu())
    torch.testing.assert_close(out.cpu(), ref, rtol=0., atol=0.)
    torch.testing.assert_close(final.cpu(), state[:, -1], rtol=0., atol=0.)
