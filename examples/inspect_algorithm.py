"""Inspect the typed algorithm and a window shape without a GPU or third-party SDK."""
from pathlib import Path
import argparse

import intentdsl as I
from intentdsl import manual
from intentdsl.examples.linalg.projections import gram_residual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write the complete textual IR")
    args = parser.parse_args()
    windows = manual.unfold([2, 7, 13, 19], [3, 3], padding=1)
    plan = manual.contraction("bchwij,fcij->bfhw", windows, [17, 7, 3, 3])
    print("Window shape", windows)
    print("Filter output", plan["shape"])
    ir = I.canonical_ir(gram_residual)
    if args.output:
        args.output.write_bytes(ir)
        print("Algorithm IR written to", args.output)
    else:
        print(ir.decode())


if __name__ == "__main__":
    main()
