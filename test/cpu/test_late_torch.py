"""Exercise both import orders without inheriting the test runner's modules."""

import importlib.util
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

import intentdsl as I


@I.kernel
def square(x: I.In[I.f32, ("B", "D")], y: I.Out[I.f32, ("B", "D")]):
    y[:, :] = x[:, :] * x[:, :]


@I.kernel
def gradient(x: I.In[I.f32, ("B", "D")], dy: I.In[I.f32, ("B", "D")],
             dx: I.Out[I.f32, ("B", "D")]):
    dx[:, :] = (x[:, :] + x[:, :]) * dy[:, :]


@I.program
def fourth_power(x):
    y = I.workspace(I.f32, (x.dim(0), x.dim(1)))
    z = I.output(I.f32, (x.dim(0), x.dim(1)))
    square(x, y)
    square(y, z)
    return z


def check(mode):
    assert "torch" not in sys.modules

    def bind(definition):
        return I.jit(definition, backend="mojo", tuning=False)

    kernel, program = bind(square), bind(fourth_power)
    assert "torch" not in sys.modules
    x = np.random.default_rng(123).normal(size=(5, 64)).astype("float32")
    for op, expected in ((kernel, x * x), (program, (x * x) * (x * x))):
        prepared = I.prepare(op, x)
        prepared.execute()
        for output in (prepared.result(), op(x), op(x)):
            np.testing.assert_allclose(output, expected)
        assert "torch" not in sys.modules
    if mode == "numpy":
        return

    eager, grad, shared = bind(square), bind(gradient), bind(fourth_power)
    import torch

    tensor = torch.from_numpy(x)
    # Dynamo may be the first consumer of a previously NumPy-only JIT.
    for op, expected in ((kernel, tensor.square()), (program, tensor.square().square())):
        compiled = torch.compile(op, fullgraph=True, backend="eager")
        torch.testing.assert_close(compiled(tensor), expected)
        torch.testing.assert_close(compiled(tensor), expected)
    with ThreadPoolExecutor(max_workers=4) as pool:
        registrations = list(pool.map(lambda _: shared.op, range(8)))
    assert shared.torch_op is not None and all(op is shared.op for op in registrations)
    eager.register_autograd(grad)
    tensor.requires_grad_()
    eager(tensor).sum().backward()
    torch.testing.assert_close(tensor.grad, 2 * tensor)


@pytest.mark.parametrize("mode", ["numpy", "late"])
def test_numpy_jit_keeps_torch_optional(mode):
    if not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
        pytest.skip("requires the Mojo compiler")
    if mode == "late" and importlib.util.find_spec("torch") is None:
        pytest.skip("requires PyTorch")
    # Do not export this interpreter's stdlib into the Mojo toolchain.
    root = str(Path(I.__file__).resolve().parents[1])
    paths = filter(None, (root, os.environ.get("PYTHONPATH")))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths))
    subprocess.run([sys.executable, "-B", __file__, mode], env=env, check=True)


if __name__ == "__main__":
    check(sys.argv[1])
