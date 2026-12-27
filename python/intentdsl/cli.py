"""List targets, inspect a program, or compile textual and binary MLIR."""
import argparse
import json
from pathlib import Path
import sys

from . import Compiler, doctor


def main(argv=None):
    parser = argparse.ArgumentParser(prog="intentdsl")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("layout", help="list supported targets and lowering phases")
    commands.add_parser("doctor", help="check compiler and downstream tools").add_argument("--backend")
    compile_parser = commands.add_parser("compile", help="lower MLIR to an IR checkpoint or launch package")
    compile_parser.add_argument("input", type=Path)
    compile_parser.add_argument("--backend")
    compile_parser.add_argument("--config", type=Path, help="target facts and pass options as JSON")
    compile_parser.add_argument("--through")
    compile_parser.add_argument("--after")
    compile_parser.add_argument("--bytecode", action="store_true")
    compile_parser.add_argument("--explain", type=Path, help="save pass and scheduling decisions")
    compile_parser.add_argument("-o", "--output", type=Path)
    for command in commands.choices.values():
        command.add_argument("--library", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "doctor":
            print(json.dumps(doctor(backend=args.backend, library=args.library), indent=2))
        elif args.command == "layout":
            print(json.dumps(Compiler(args.library).describe(), indent=2))
        else:
            config = json.loads(args.config.read_text()) if args.config else {}
            compiler = Compiler(args.library, config)
            data = compiler.compile(args.input.read_bytes(), exit=args.backend, through=args.through,
                                    after=args.after, text=not args.bytecode, explain=bool(args.explain))
            if args.explain:
                data, report = data
                args.explain.write_text(json.dumps(report, indent=2) + "\n")
            if args.output:
                args.output.write_bytes(data)
            else:
                sys.stdout.buffer.write(data)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"intentdsl: {error}\n")
    return 0


def compile_main():
    return main(["compile", *sys.argv[1:]])
