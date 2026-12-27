"""Publication of a complete incoming DMA bank, including a short final job."""
import json

import pytest
import intentdsl as I
from compiler_profiles import specialize
from examples import index_add_copy


@I.kernel
def doubled(x: I.In[I.f32, ("M", "D")], out: I.Out[I.f32, ("M", "D")]):
    for row in I.parallel(x.dim(0)):
        out[row, :] = x[row, :] * 2.0


def policy(mode):
    return {"nodes": {"dsa": {"decisions": {
        "levels/storage/dsa::ordered-supply": {"candidate": mode + "-16-b4"}
    }}}}


@pytest.mark.parametrize("mode,depth", [("direct", 1), ("double-buffer", 2)])
@pytest.mark.parametrize("kernel,forward", [(index_add_copy, True), (doubled, False)])
def test_drain_bank_matches_proven_dataflow_and_charged_storage(mode, depth, kernel, forward):
    cc, src = specialize("bangc", kernel, [(99, 256)] * 2)
    with cc.derive(policy(mode)) as batched:
        _, report = batched.compile_measured(src, exit="bangc")
        d = next(e["details"] for e in report["events"] if e["action"] == "candidate"
                 and e["details"]["candidate"] == mode + "-16-b4")
        terms = next(iter(d["rows"].values()))["terms"]
        assert terms["forwarded_input"]["value"] == int(forward)
        supplied = batched.compile(src, exit="bangc", through="dsa@supplied", text=True)
        assert f"owner_batch_0 = memref<1x{depth * 1024}xf32".encode() in supplied
        assert (b"owner_batch_1 =" not in supplied) == forward
        body = json.loads(batched.compile(supplied, exit="bangc", after="dsa@supplied"))["source"]
        if forward:
            assert terms["working_set"]["value"] == 4096 * depth + 2176
            assert "NRAM2NRAM" not in body and "__sync_compute" not in body
            assert body.count("NRAM2GDRAM") == 1 and body.count("GDRAM2NRAM") == depth
            assert ("__memcpy_async" in body) == (depth == 2)
        else:
            assert "__bang_mul_scalar(" in body


@pytest.mark.parametrize("mode", ["direct", "double-buffer"])
@pytest.mark.parametrize("rows", [96, 99, 257])
def test_forwarding_preserves_every_bit_and_rotates_banks_on_mlu(rows, mode):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    if not torch.mlu.is_available():
        pytest.skip("requires a physical MLU")
    raw = torch.randint(-2**31, 2**31, (rows, 256), dtype=torch.int32,
                        generator=torch.Generator().manual_seed(972))
    raw[-1, :5] = torch.tensor([0, -2**31, 0x7fc00001, 0x7f800000, 1], dtype=torch.int32)
    x = raw.view(torch.float32).to("mlu")
    out = torch.zeros_like(x)
    I.jit(index_add_copy, backend="bangc", configuration=policy(mode))(x, outputs=[out])
    assert torch.equal(out.cpu().view(torch.int32), raw)
