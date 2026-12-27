"""Read an RMSNorm algorithm, inspect every target or verify one device.

Run from a checkout after installing IntentDSL. The default mode needs only
NumPy and the compiler. A device check also needs the requested runtime.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import intentdsl as I

if __package__:
    from ..reductions import rms_norm
    from ..trace_fold import PROFILES, EXT, dense
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from examples.reductions import rms_norm
    from examples.trace_fold import PROFILES, EXT, dense


def inputs(rows, width):
    rng = np.random.default_rng(19)
    x = rng.standard_normal((rows, width), dtype=np.float32)
    gain = rng.uniform(0.5, 1.5, size=width).astype(np.float32)
    eps = 1e-5
    wide = x.astype(np.float64)
    reference = (wide * gain) / np.sqrt(np.mean(wide**2, axis=1, keepdims=True) + eps)
    return (x, gain, 1.0 / width, eps), reference


def emit(out, rows, width):
    values = (dense((rows, width), 0), dense((width,), 1), dense((rows, width), 2))
    out.mkdir(exist_ok=True, parents=True)
    ir = I.canonical_ir(rms_norm)
    (out / "algorithm.mlir").write_bytes(ir)
    for target, profile in PROFILES.items():
        options = dict(profile, arguments=[*values, None, None])
        config = {"exits": {target: {"options": options}}}
        with I.Compiler(configuration=config) as compiler:
            artifact, plan = compiler.compile(ir, exit=target, explain=True)
        folder = out / target
        folder.mkdir(exist_ok=True)
        kernel = folder / ("kernel." + EXT[target])
        kernel.write_text(json.loads(artifact)["source"])
        (folder / "plan.json").write_text(json.dumps(plan["decisions"], indent=2) + "\n")
        print("Generated", kernel)


def verify(target, rows, width):
    (x, gain, inv_width, eps), expected = inputs(rows, width)
    if target in ("triton", "cutile", "bangc"):
        import torch
        if target == "bangc":
            import torch_mlu  # noqa: F401
        device = "mlu" if target == "bangc" else "cuda"
        x, gain = [torch.from_numpy(t).to(device) for t in (x, gain)]
    run = I.jit(rms_norm, backend=target, tuning=False)
    actual = run(x, gain, inv_width, eps)
    if hasattr(actual, "cpu"):
        actual = actual.cpu().numpy()
    assert actual.shape == expected.shape and actual.dtype == np.float32
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)
    print(f"{target}: verified {actual.shape}, maximum absolute error "
          f"{np.max(np.abs(actual - expected)):.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=5)
    parser.add_argument("--width", type=int, default=257)
    parser.add_argument("--emit", type=Path, help="write MLIR, five programs and plan decisions")
    parser.add_argument("--run", choices=sorted(PROFILES), help="execute one target and check every value")
    args = parser.parse_args()
    if min(args.rows, args.width) <= 0:
        parser.error("rows and width must be positive")
    if args.emit or not args.run:
        emit(args.emit or Path("build/rmsnorm"), args.rows, args.width)
    if args.run:
        verify(args.run, args.rows, args.width)
