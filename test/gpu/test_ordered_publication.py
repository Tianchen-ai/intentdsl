"""An unmasked short row may be stored without changing state ownership."""

import json

import intentdsl as I
import pytest

from examples.recurrences.ops import causal_linear_attention, gated_delta
from compiler_profiles import profile, specialize


def publication(sm, kernel, width=128, enabled=True):
    x = (2, 256, 8, width)
    y = (16, 256, width)
    shapes = ([x] * 3 + [x[:-1]] * 2 + [x, (2, 8, width, width), None]
              if kernel is gated_delta else [y] * 4 + [(16, width, width)])
    cc, ir = specialize("cutile", kernel, shapes)
    cfg = profile("cutile", sm)
    cfg["exits"]["cutile"]["options"]["contiguous_owner_rows"] = enabled
    with cc.derive(cfg) as c:
        return json.loads(c.compile_runtime(ir, exit="cutile")[0])


@pytest.mark.parametrize("sm", [90, 120])
@pytest.mark.parametrize("kernel", [gated_delta, causal_linear_attention])
def test_short_step_rows_use_their_common_aligned_base(sm, kernel):
    published = publication(sm, kernel)
    control = publication(sm, kernel, enabled=False)
    assert published["grid"] == control["grid"] and published["rows"] == control["rows"]
    expanded = published["source"]
    assert expanded.count("ct.sum(") == control["source"].count("ct.sum(")
    assert expanded.count("ct.store(") == 1 and expanded.count("ct.cat(") == 15
    assert expanded.count("ct.scatter(") == 1
    assert control["source"].count("ct.scatter(") == 17


@pytest.mark.parametrize("width", [127, 129])
def test_incomplete_or_cross_row_owners_keep_indexed_publications(width):
    source = publication(90, gated_delta, width)["source"]
    assert "ct.scatter(" in source
    assert "ct.store(" not in source


@pytest.mark.parametrize("kernel", [gated_delta, causal_linear_attention])
def test_steps_and_last_state_match_the_indexed_control(kernel):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile")
    rng = torch.Generator().manual_seed(703)

    def sample(shape):
        return (torch.randint(-2, 3, shape, generator=rng) / 16.).to("cuda", torch.bfloat16)

    shape = (2, 256, 8, 128) if kernel is gated_delta else (16, 256, 128)
    inputs = [sample(shape) for _ in range(3)]
    final = (2, 8, 128, 128) if kernel is gated_delta else (16, 128, 128)
    if kernel is gated_delta:
        inputs += [-sample(shape[:-1]).abs(), sample(shape[:-1]).sigmoid()]

    def result(enabled):
        options = {"contiguous_owner_rows": enabled}
        jit = I.jit(kernel, backend="cutile", configuration={"exits": {"cutile": {"options": options}}})
        args = [*inputs, torch.empty_like(inputs[0]), torch.empty(final, device="cuda")]
        if kernel is gated_delta:
            args.append(.125)
        jit(*args)
        return args[len(inputs):len(inputs) + 2]

    for actual, expected in zip(result(True), result(False), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
