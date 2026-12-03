"""Command-line entry point for one pair or a folder of matched pairs."""

import argparse
from pathlib import Path

from .inference import DEFAULT_WEIGHTS, Pair, batch_pairs, run_pairs


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fuse registered H&E and MPM images with HEM-Path.")
    commands = parser.add_subparsers(dest="command", required=True)
    single = commands.add_parser("single", help="fuse one pair")
    single.add_argument("--he", type=Path, required=True)
    single.add_argument("--mpm", type=Path, required=True)
    batch = commands.add_parser("batch", help="fuse matching images in HE/ and MPM/")
    batch.add_argument("--input", type=Path, required=True, help="input folder or parent of sample folders")
    for command in (single, batch):
        command.add_argument("--output", type=Path, required=True, help="output file or batch output folder")
        command.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="HEM-Path NPZ weights")
        command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        command.add_argument("--tile-size", type=int, default=512, help="tile edge in pixels (default: 512)")
        command.add_argument("--overwrite", action="store_true", help="replace existing fusion outputs")
    args = parser.parse_args(argv)
    try:
        if args.command == "batch":
            pairs = batch_pairs(args.input, args.output)
        else:
            pairs = [Pair(args.he, args.mpm, args.output)]
        run_pairs(pairs, args.weights, args.device, args.tile_size, args.overwrite)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"HEM-Path: {exc}\n")


if __name__ == "__main__":
    main()
