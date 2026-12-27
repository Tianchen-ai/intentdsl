"""Inspect MLIR and target code for one, four and five outputs, without a device.

The profiles describe representative compilation targets. The demonstration
does not invoke a downstream toolchain or time any kernel.
"""
import argparse
import json
import math
from pathlib import Path

import intentdsl as I

if __package__:
    from .attention import attention_statistics, interval_mass, online_attention
else:
    # Prefer the source library beside this script, including local edits.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from examples.attention import attention_statistics, interval_mass, online_attention


GPU = dict(sm=90, sm_count=132, calibration="sm90", warp_size=32, index_bits=64,
           max_threads=1024, registers=65536, shared_per_block=49152,
           dynamic_shared_per_block=232448)
PROFILES = {
    "triton": GPU,
    "cutile": GPU,
    "mojo": dict(vector_bits=256, vector_registers=16, workers=1, calibration="x86-1c"),
    "rvv": dict(arch="riscv64", vector_bits=256, vector_registers=32,
                max_lmul_eighths=64, workers=1, calibration="k1",
                features=["v", "zfh", "zvfh"]),
    "bangc": dict(calibration="mlu370", clusters=4, cores=4, isa=372,
                  nram_bytes=786432, wram_bytes=1048576),
}
STAGES = {
    "triton": ("block@segments", "triton@fragments"),
    "cutile": ("block@segments", "cutile@fragments"),
    "mojo": ("cpu@panels", "cpu@vectorized"),
    "rvv": ("cpu@panels", "cpu@vectorized"),
    "bangc": ("block@realized", "dsa@supplied"),
}
EXT = {"triton": "py", "cutile": "py", "mojo": "mojo", "rvv": "c", "bangc": "mlu"}


def dense(shape, slot):
    return dict(shape=list(shape), strides=[math.prod(shape[i+1:]) for i in range(len(shape))],
                alias_group=slot)


def lower(target, program, outputs, length, out):
    # Q, K, V and the vector output are followed by one view per row statistic.
    tensor = (1, 2, length, 64)
    shapes = [tensor]*4 + [tensor[:-1]]*(outputs-1)
    scalars = 3 if program is interval_mass else 1  # scale and optional interval bounds
    arguments = [dense(shape, i) for i, shape in enumerate(shapes)] + [None]*scalars
    machine = dict(PROFILES[target], arguments=arguments)
    config = {"exits": {target: {"options": machine}}}
    ir = I.canonical_ir(program, **({} if outputs == 1 else {"by_members": True}))
    out.mkdir(parents=True, exist_ok=True)
    with I.Compiler(configuration=config) as cc:
        for step in ("kir@canonical", *STAGES[target]):
            code = cc.compile(ir, exit=target, through=step, text=True)
            # Keep source locations useful when the trace moves with the examples.
            directory = str(Path(__file__).resolve().parent).encode()
            code = code.replace(b'"' + directory + b'/', b'"examples/')
            (out / (step + ".mlir")).write_bytes(code)
        artifact, trace = cc.compile(ir, exit=target, explain=True)
    (out / ("kernel." + EXT[target])).write_text(json.loads(artifact)["source"])
    report = dict(target=target, outputs=outputs, options=machine, decisions=trace["decisions"])
    (out / "plan.json").write_text(json.dumps(report, indent=2) + "\n")
    choices = ", ".join(str(d["structure"]) for d in report["decisions"])
    print(f"{target:7}  {program.name:23}  {outputs} output(s)  {choices}")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", choices=["all", *PROFILES], default="all")
    ap.add_argument("--length", type=int, default=257)
    ap.add_argument("--emit", type=Path, required=True)
    args = ap.parse_args()
    if args.length < 1:
        ap.error("--length must be positive")
    for target in (PROFILES if args.target == "all" else [args.target]):
        for program, outputs in ((online_attention, 1), (attention_statistics, 4), (interval_mass, 5)):
            lower(target, program, outputs, args.length, args.emit / target / program.name)


if __name__ == "__main__":
    main()
