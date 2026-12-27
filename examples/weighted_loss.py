"""Run a small algorithm through the selected exit and check its complete output."""
import argparse
from pathlib import Path

import numpy as np
import intentdsl as I
from intentdsl.examples.linalg.projections import gram_residual


@I.kernel
def directed_fit(
    features: I.In[I.f32, ("N", "D")],
    observations: I.In[I.f32, ("N", "N")],
    confidence: I.In[I.f32, ("N", "N")],
    objective: I.Out[I.f32, (1,)],
):
    scores = I.matmul(features, features, transpose_rhs=True, acc=I.f32)
    differences = scores - observations[:, :]
    objective[0] = I.sum(confidence[:, :] * (differences * differences), axis=(0, 1), acc=I.f32)


def problem(weighted):
    rng = np.random.default_rng(71839 if weighted else 1351)
    m, k = (187, 79) if weighted else (131, 67)
    x = rng.integers(-16, 17, (m, k)).astype(np.float32) / 32
    observations = rng.integers(-16, 17, (m, m)).astype(np.float32) / 32
    observations[np.tril_indices(m, -1)] += 1.
    a = x.astype(np.float64)
    residual = a @ a.T - observations
    if not weighted:
        return gram_residual, (x, observations), np.abs(residual).sum()

    confidence = rng.integers(-16, 17, (m, m)).astype(np.float32) / 32 + .5
    confidence[np.triu_indices(m, 1)] *= .25
    loss = confidence * residual**2
    doubled = np.trace(loss) + 2 * np.triu(loss, 1).sum()
    print(f"FP64 loss {loss.sum():.6f}, doubling the upper triangle would give {doubled:.6f}")
    return directed_fit, (x, observations, confidence), loss.sum()


def run(target, save, weighted=False):
    if target == "bangc":
        import torch_mlu  # noqa: F401
    program, inputs, expected = problem(weighted)
    if target in ("triton", "cutile", "bangc"):
        import torch
        device = "mlu" if target == "bangc" else "cuda"
        inputs = tuple(torch.from_numpy(v).to(device) for v in inputs)
    if save:
        save.mkdir(parents=True, exist_ok=False)
    codes = []
    for reuse in [False, True]:
        mode = "paired" if reuse else "full"
        configuration = {"exits": {target: {"options": {"reuse_symmetric_products": reuse}}}}
        kernel = I.jit(program, backend=target, configuration=configuration, tuning=False)
        call = kernel.prepare(*inputs)
        call.compile()
        call.execute()
        output = call.result()
        if isinstance(output, tuple):
            output, = output
        if hasattr(output, "detach"):
            output = output.detach().cpu().numpy()
        if output.shape != (1,) or output.dtype != np.float32:
            raise ValueError("unexpected output type or shape")
        np.testing.assert_allclose(output[0], expected, rtol=2e-5, atol=2e-6)
        package = call.artifact.data
        codes.append(package["source"])
        if save:
            ext = {"triton": "py", "cutile": "py", "mojo": "mojo", "rvv": "c", "bangc": "mlu"}[target]
            (save / f"{mode}.{ext}").write_text(codes[-1])
            stage = {"mojo": "cpu@vectorized", "rvv": "cpu@vectorized", "bangc": "dsa@supplied",
                     "cutile": "block@realized", "triton": "block@realized"}[target]
            with kernel.compilation_target(*inputs) as cc:
                ir = cc.compile(I.canonical_ir(program), exit=target, through=stage, text=True)
                (save / f"{mode}.mlir").write_bytes(ir)
        print(f"{target} {mode} passed, error {abs(output[0] - expected):.6g}")
    if codes[0] == codes[1]:
        print("Both settings selected the same target code on this device.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", choices=("triton", "cutile", "mojo", "rvv", "bangc"), required=True)
    p.add_argument("--emit", type=Path)
    p.add_argument("--weighted", action="store_true",
                   help="Use squared errors with separate weights for the two directions.")
    opt = p.parse_args()
    run(opt.target, opt.emit, opt.weighted)
