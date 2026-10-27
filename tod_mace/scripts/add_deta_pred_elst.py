#!/usr/bin/env python3
"""Add deta_pred_elst to one or more extended-XYZ datasets.

The signed residual follows the convention used by the TOD-MACE datasets::

    deta_pred_elst = reference_elst - pred_elst_total_kcal_mol

Files are processed one configuration at a time so very large training sets do
not need to be loaded into memory.  New files are written by default; input
files are never replaced unless ``--in-place`` is explicitly requested.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import TextIO

from ase.io import iread
from ase.io.extxyz import write_extxyz


AUTO_REFERENCE_KEYS = ("ELST", "ES")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Add deta_pred_elst = reference ELST - predicted multipole ELST "
            "to extended-XYZ files."
        )
    )
    parser.add_argument("inputs", nargs="+", type=Path, help="Input .xyz files")
    parser.add_argument(
        "--reference-key",
        default="auto",
        help="Reference key (default: auto, trying ELST and then ES)",
    )
    parser.add_argument(
        "--prediction-key",
        default="pred_elst_total_kcal_mol",
        help="Predicted multipole electrostatic-energy key",
    )
    parser.add_argument(
        "--target-key",
        default="deta_pred_elst",
        help="Output residual key",
    )
    parser.add_argument(
        "--suffix",
        default="_with_deta_pred_elst",
        help="Suffix for new output files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: beside each input file)",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Atomically replace each input file after successful conversion",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=10000,
        help="Print progress every N configurations; 0 disables progress",
    )
    return parser.parse_args()


def reference_key_for(info: dict, requested_key: str, frame_index: int) -> str:
    if requested_key != "auto":
        if requested_key not in info:
            raise KeyError(
                f"frame {frame_index}: missing reference key {requested_key!r}"
            )
        return requested_key

    present = [key for key in AUTO_REFERENCE_KEYS if key in info]
    if not present:
        raise KeyError(
            f"frame {frame_index}: neither 'ELST' nor 'ES' is present"
        )
    return present[0]


def output_path_for(input_path: Path, args: argparse.Namespace) -> Path:
    if args.in_place:
        return input_path.with_name(f".{input_path.name}.deta_pred_elst.tmp")
    output_dir = args.output_dir or input_path.parent
    return output_dir / f"{input_path.stem}{args.suffix}{input_path.suffix}"


def write_frame(handle: TextIO, atoms) -> None:
    # write_extxyz accepts a sequence; a one-item tuple keeps processing fully
    # streaming while preserving all Atoms.info and Atoms.arrays fields.
    write_extxyz(handle, (atoms,))


def process_file(input_path: Path, args: argparse.Namespace) -> tuple[Path, int]:
    if not input_path.is_file():
        raise FileNotFoundError(f"input file not found: {input_path}")

    output_path = output_path_for(input_path, args)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not args.in_place and output_path.resolve() == input_path.resolve():
        raise ValueError("output path equals input path; use --in-place explicitly")

    count = 0
    try:
        with output_path.open("w", encoding="utf-8", newline="\n") as handle:
            for count, atoms in enumerate(
                iread(str(input_path), index=":"), start=1
            ):
                info = atoms.info
                ref_key = reference_key_for(info, args.reference_key, count - 1)
                if args.prediction_key not in info:
                    raise KeyError(
                        f"frame {count - 1}: missing prediction key "
                        f"{args.prediction_key!r}"
                    )

                try:
                    reference = float(info[ref_key])
                    prediction = float(info[args.prediction_key])
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"frame {count - 1}: non-numeric {ref_key!r} or "
                        f"{args.prediction_key!r}"
                    ) from exc

                info[args.target_key] = reference - prediction
                write_frame(handle, atoms)

                if args.progress_every and count % args.progress_every == 0:
                    print(f"{input_path.name}: processed {count} configurations")

        if count == 0:
            raise ValueError(f"no configurations found in {input_path}")

        if args.in_place:
            os.replace(output_path, input_path)
            output_path = input_path
        return output_path, count
    except BaseException:
        if output_path.exists():
            output_path.unlink()
        raise


def main() -> int:
    args = parse_args()
    if args.progress_every < 0:
        raise ValueError("--progress-every must be non-negative")
    if args.in_place and args.output_dir is not None:
        raise ValueError("--in-place and --output-dir cannot be used together")

    for input_path in args.inputs:
        output_path, count = process_file(input_path, args)
        print(f"Done: {input_path} -> {output_path} ({count} configurations)")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
