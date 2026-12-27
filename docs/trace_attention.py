"""Inspect and execute a causal fold with one, four and five outputs.

Run from a source checkout with the standalone library and the selected
target installed. No benchmark or third-party attention implementation is used.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np

import intentdsl as I
from examples import attention_statistics, interval_mass, online_attention
from inspect_statistics import reference


STAGES = {
    "triton": ("block@segments", "triton@fragments"),
    "cutile": ("block@segments", "cutile@fragments"),
    "mojo": ("cpu@panels", "cpu@vectorized"),
    "rvv": ("cpu@panels", "cpu@vectorized"),
    "bangc": ("block@realized", "dsa@supplied"),
}
SUFFIX = {"triton": "py", "cutile": "py", "mojo": "mojo", "rvv": "c", "bangc": "mlu"}


def place(arrays, backend):
    if backend in ("mojo", "rvv"):
        return arrays
    import torch
    if backend == "bangc":
        import torch_mlu  # noqa: F401  Register the device with PyTorch.
    device = "mlu" if backend == "bangc" else "cuda"
    return tuple(torch.from_numpy(x).to(device) for x in arrays)


def inspect(backend, program, arguments, expected, directory):
    # Inspect the model's first legal schedule and run that same choice.
    # A timing search could legitimately choose a different partition.
    kernel = I.jit(program, backend=backend, tuning=False)
    options = {} if program is online_attention else {"by_members": True}
    ir = I.canonical_ir(program, **options)
    print(program.name)
    if directory:
        directory = directory / program.name
        directory.mkdir(parents=True, exist_ok=True)
    with kernel.compilation_target(*arguments) as compiler:
        for stage in ("kir@canonical", *STAGES[backend]):
            assembly = compiler.compile(ir, exit=backend, through=stage, text=True).decode()
            if directory:
                (directory / (stage + ".mlir")).write_text(assembly)
            # These are static sites. A peeled boundary can have its own
            # pair of dots, independent of the number of dynamic iterations.
            sites = re.findall(r'\b(?:kir|block|cpu|dsa|ct_src|triton_src)\.'
                               r'(?:region_fold|segment_fold|tensor_contract|score_cache|owner_space|'
                               r'tile_dot|panel_contract|row_sums|segment_panel|'
                               r'score_panel|register_panel|prepared_panel|panel_reduce)\b', assembly)
            print(" ", stage, {k: sites.count(k) for k in sorted(set(sites))})
        artifact, trace = compiler.compile(ir, exit=backend, explain=True)
    data = json.loads(artifact)
    decisions = {d["family"]: d["structure"] for d in trace["decisions"]}
    print("  decisions", decisions)
    if directory:
        (directory / ("kernel." + SUFFIX[backend])).write_text(data["source"])
    for line in data["source"].splitlines():
        if any(token in line for token in ("tl.dot(", "ct.mma(", "ct.reduce(")):
            print(" ", line.strip())

    call = kernel.prepare(*arguments)
    call.execute()
    outputs = call.result()
    actual = (outputs,) if len(expected) == 1 else outputs
    identity = call.tuning_report()["runtime_identity"]
    if identity["structures"] != decisions:
        raise RuntimeError("the executed and inspected structures diverged")
    launch = identity.get("native")
    if launch is None:
        launch = data["rows"][identity.get("row_id") or 0]
    print("  launch", launch)
    if directory:
        summary = {k: data[k] for k in ("grid", "rows", "host_descriptors") if k in data}
        summary.update(selected=decisions, launch=launch)
        (directory / "launch.json").write_text(json.dumps(summary, indent=2) + "\n")
    for i, (result, answer) in enumerate(zip(actual, expected, strict=True)):
        if hasattr(result, "detach"):
            result = result.detach().cpu().numpy()
        if result.shape != answer.shape or result.dtype != (np.float16 if i == 0 else np.float32):
            raise ValueError("unexpected output shape or storage type")
        limit = .003 if i == 0 else .0002
        np.testing.assert_allclose(result, answer, atol=limit, rtol=0)
        print(" ", ("value", "entropy", "second", "third", "mass")[i],
              "max absolute error", float(np.max(np.abs(result - answer))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=STAGES, required=True)
    parser.add_argument("--emit", type=Path, help="write intermediate IR, kernel source and launch options")
    args = parser.parse_args()
    rng = np.random.default_rng(353)
    q, k, v = (rng.normal(size=(1, 2, 257, 64)).astype(np.float16) for _ in range(3))
    q[..., 0] = 8
    k[..., 0] = np.arange(257) // 16
    scale, lo, hi = .125, 47, 138
    reference_outputs = reference(q, k, v, scale, interval=(lo, hi))
    inputs = (*place((q, k, v), args.target), scale)
    for program, n, extra in ((online_attention, 1, ()), (attention_statistics, 4, (True,)),
                              (interval_mass, 5, (lo, hi, True))):
        inspect(args.target, program, (*inputs, *extra), reference_outputs[:n], args.emit)


if __name__ == "__main__":
    main()
