import pytest
import intentdsl as I
from domain_cases import crossed_axes, depth_axes, rotate_parts, swap_strips

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_independent_rotations(target):
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    for entry, shape, shift in ((rotate_parts, (8193,), 4097), (swap_strips, (13, 519), 200)):
        x = torch.arange(torch.Size(shape).numel(), dtype=torch.float32, device="cuda").reshape(shape)
        result = I.jit(entry, backend=target, tuning=False)(x)
        assert torch.equal(result, x.roll(shift, dims=-1))


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_reduction_axes_preserve_coordinates(target):
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    left = torch.randint(-3, 4, (128, 4, 8), device="cuda", dtype=torch.float16)
    right = torch.randint(-3, 4, (4, 8, 256), device="cuda", dtype=torch.float16)
    expected = left.reshape(128, 32) @ right.reshape(32, 256)
    for entry, operand in ((depth_axes, right), (crossed_axes, right.transpose(0, 1).contiguous())):
        result = I.jit(entry, backend=target, tuning=False)(left, operand)
        assert torch.equal(result, expected)
