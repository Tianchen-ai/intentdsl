import pytest

import intentdsl as I
from workspace_cases import fresh_workspace

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_overwrite_workspace_without_fill(target):
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    run = I.jit(fresh_workspace, backend=target, tuning=False)
    for _ in range(2):
        x = torch.randn((16, 8), dtype=torch.float32, device="cuda")
        assert torch.equal(run(x), x + 2)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_program_partition_and_private_value_publication(target):
    from workspace_cases import partitioned_workspace
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    x, y = [torch.randint(-9, 9, (12, n), device="cuda", dtype=torch.float32) for n in (7, 2)]
    out = I.jit(partitioned_workspace, backend=target, tuning=False)(x, y)
    assert torch.equal(out, torch.cat((x, y), dim=1).sum(1, keepdim=True))


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_distributed_workspace_initialization_without_fill(target):
    from workspace_cases import distributed_workspace
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    run = I.jit(distributed_workspace, backend=target, tuning=False)
    for i in range(2):
        x = torch.arange(2 * 5 * 7 * 13, device="cuda", dtype=torch.float32).reshape(2, 5, 7, 13)
        x += i
        torch.testing.assert_close(run(x), 3 * x + 1, atol=0, rtol=0)
