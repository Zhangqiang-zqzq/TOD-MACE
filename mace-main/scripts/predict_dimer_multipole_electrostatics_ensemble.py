"""Ensemble atomic multipoles and calculate AP-Net-style dimer electrostatics.

This is the multi-model companion to
``predict_dimer_multipole_electrostatics.py``.  Any number of models can be
passed through ``--models``.  Models are loaded one at a time to avoid keeping
the complete ensemble in GPU memory.
"""

from __future__ import annotations

import argparse
import gc
import glob
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
from ase import Atoms
from ase.io import read, write

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.predict_dimer_multipole_electrostatics import (
    ENERGY_COMPONENTS,
    evaluate_dimer,
    load_calculator,
    normalize_index,
    parse_monomer_charges,
    predict_monomer,
    write_csv,
)


def resolve_model_paths(entries: Sequence[str]) -> List[Path]:
    """Expand literal paths and glob expressions, preserving stable order."""
    resolved: List[Path] = []
    seen = set()
    for entry in entries:
        matches = sorted(glob.glob(entry)) if glob.has_magic(entry) else [entry]
        if not matches:
            raise FileNotFoundError(f"No models matched: {entry}")
        for match in matches:
            path = Path(match).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(f"Model not found: {path}")
            if path not in seen:
                resolved.append(path)
                seen.add(path)
    if not resolved:
        raise ValueError("At least one model is required")
    return resolved


def normalized_weights(values: Sequence[float] | None, count: int) -> np.ndarray:
    if values is None:
        return np.full(count, 1.0 / count, dtype=float)
    weights = np.asarray(values, dtype=float)
    if weights.shape != (count,):
        raise ValueError(f"Expected {count} weights, found {weights.size}")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
        raise ValueError("Ensemble weights must be finite and non-negative")
    if weights.sum() <= 0.0:
        raise ValueError("At least one ensemble weight must be positive")
    return weights / weights.sum()


def enforce_charge(charges: np.ndarray, total_charge: float) -> np.ndarray:
    result = np.asarray(charges, dtype=float).copy()
    result -= (result.sum() - float(total_charge)) / len(result)
    return result


def make_quadrupoles_traceless(quadrupoles: np.ndarray) -> np.ndarray:
    """Project [xx, xy, xz, yy, yz, zz] tensors onto their traceless part."""
    result = np.asarray(quadrupoles, dtype=float).copy()
    trace_third = (result[:, 0] + result[:, 3] + result[:, 5]) / 3.0
    result[:, 0] -= trace_third
    result[:, 3] -= trace_third
    result[:, 5] -= trace_third
    return result


def validate_dimer(
    dimer: Atoms,
    frame_index: int,
    mol_id_key: str,
    charge_key: str,
) -> tuple[np.ndarray, np.ndarray]:
    if mol_id_key not in dimer.arrays:
        raise KeyError(f"Frame {frame_index} has no atomic array '{mol_id_key}'")
    monomer_ids = np.unique(dimer.arrays[mol_id_key])
    if monomer_ids.size != 2:
        raise ValueError(
            f"Frame {frame_index} must contain exactly two monomer IDs; "
            f"found {monomer_ids.tolist()}"
        )
    if charge_key not in dimer.info:
        raise KeyError(f"Frame {frame_index} has no info field '{charge_key}'")
    charges = parse_monomer_charges(dimer.info[charge_key], 2)
    return monomer_ids, charges


def progress(label: str, current: int, total: int, every: int) -> None:
    if every > 0 and (current % every == 0 or current == total):
        print(
            f"{label}: {current}/{total} ({100.0 * current / total:.1f}%)",
            flush=True,
        )


def run(args: argparse.Namespace) -> None:
    model_paths = resolve_model_paths(args.models)
    weights = normalized_weights(args.weights, len(model_paths))
    loaded = read(args.input, index=normalize_index(args.index))
    dimers: Sequence[Atoms] = loaded if isinstance(loaded, list) else [loaded]
    if not dimers:
        raise ValueError("The selected input contains no dimers")

    print(f"Ensemble models: {len(model_paths)}")
    for index, (path, weight) in enumerate(zip(model_paths, weights), start=1):
        print(f"  {index}: weight={weight:.8f}  {path}")
    print(f"Dimers: {len(dimers)}", flush=True)

    metadata = [
        validate_dimer(dimer, index, args.mol_id_key, args.charge_key)
        for index, dimer in enumerate(dimers)
    ]
    charge_mean = [np.zeros(len(dimer), dtype=float) for dimer in dimers]
    dipole_mean = [np.zeros((len(dimer), 3), dtype=float) for dimer in dimers]
    quad_mean = [np.zeros((len(dimer), 6), dtype=float) for dimer in dimers]
    charge_m2 = [np.zeros(len(dimer), dtype=float) for dimer in dimers]
    dipole_m2 = [np.zeros((len(dimer), 3), dtype=float) for dimer in dimers]
    quad_m2 = [np.zeros((len(dimer), 6), dtype=float) for dimer in dimers]

    # Load only one model at a time so ensemble size does not multiply GPU RAM.
    cumulative_weight = 0.0
    for model_number, (model_path, weight) in enumerate(
        zip(model_paths, weights), start=1
    ):
        new_cumulative_weight = cumulative_weight + weight
        update_ratio = weight / new_cumulative_weight
        calculator = load_calculator(model_path, args.device)
        for frame_index, (dimer, (monomer_ids, monomer_charges)) in enumerate(
            zip(dimers, metadata)
        ):
            for monomer_id, total_charge in zip(monomer_ids, monomer_charges):
                mask = dimer.arrays[args.mol_id_key] == monomer_id
                charge, dipole, quadrupole = predict_monomer(
                    dimer[mask], total_charge, calculator
                )
                charge = np.asarray(charge, dtype=float)
                dipole = np.asarray(dipole, dtype=float)
                quadrupole = np.asarray(quadrupole, dtype=float)

                old_charge_mean = charge_mean[frame_index][mask]
                charge_delta = charge - old_charge_mean
                new_charge_mean = old_charge_mean + update_ratio * charge_delta
                charge_mean[frame_index][mask] = new_charge_mean
                charge_m2[frame_index][mask] += (
                    weight * charge_delta * (charge - new_charge_mean)
                )

                old_dipole_mean = dipole_mean[frame_index][mask]
                dipole_delta = dipole - old_dipole_mean
                new_dipole_mean = old_dipole_mean + update_ratio * dipole_delta
                dipole_mean[frame_index][mask] = new_dipole_mean
                dipole_m2[frame_index][mask] += (
                    weight * dipole_delta * (dipole - new_dipole_mean)
                )

                old_quad_mean = quad_mean[frame_index][mask]
                quad_delta = quadrupole - old_quad_mean
                new_quad_mean = old_quad_mean + update_ratio * quad_delta
                quad_mean[frame_index][mask] = new_quad_mean
                quad_m2[frame_index][mask] += (
                    weight * quad_delta * (quadrupole - new_quad_mean)
                )
            progress(
                f"Model {model_number}/{len(model_paths)}",
                frame_index + 1,
                len(dimers),
                args.progress_every,
            )
        del calculator
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        cumulative_weight = new_cumulative_weight

    output_dimers: List[Atoms] = []
    summary_rows: List[Dict[str, object]] = []
    all_pair_rows: List[Dict[str, object]] = []
    model_names = ",".join(path.name for path in model_paths)
    weight_text = ",".join(f"{weight:.12g}" for weight in weights)

    for frame_index, (dimer, (monomer_ids, monomer_charges)) in enumerate(
        zip(dimers, metadata)
    ):
        charges = charge_mean[frame_index]
        dipoles = dipole_mean[frame_index]
        quadrupoles = make_quadrupoles_traceless(quad_mean[frame_index])
        for monomer_id, total_charge in zip(monomer_ids, monomer_charges):
            mask = dimer.arrays[args.mol_id_key] == monomer_id
            charges[mask] = enforce_charge(charges[mask], total_charge)

        charge_std = np.sqrt(
            np.maximum(charge_m2[frame_index] / cumulative_weight, 0.0)
        )
        dipole_std = np.sqrt(
            np.maximum(dipole_m2[frame_index] / cumulative_weight, 0.0)
        )
        quad_std = np.sqrt(
            np.maximum(quad_m2[frame_index] / cumulative_weight, 0.0)
        )

        monomers: List[Atoms] = []
        multipoles: List[np.ndarray] = []
        for monomer_id in monomer_ids:
            mask = dimer.arrays[args.mol_id_key] == monomer_id
            monomers.append(dimer[mask])
            multipoles.append(
                np.concatenate(
                    [charges[mask, None], dipoles[mask], quadrupoles[mask]], axis=1
                )
            )
        terms, pair_rows = evaluate_dimer(
            monomers[0],
            multipoles[0],
            monomers[1],
            multipoles[1],
            collect_pairs=args.pair_output is not None,
        )

        result = dimer.copy()
        result.arrays["pred_mbis_charge"] = charges
        result.arrays["pred_mbis_dipole"] = dipoles
        result.arrays["pred_mbis_quadrupole"] = quadrupoles
        result.arrays["pred_mbis_charge_std"] = charge_std
        result.arrays["pred_mbis_dipole_std"] = dipole_std
        result.arrays["pred_mbis_quadrupole_std"] = quad_std
        result.info["ensemble_size"] = len(model_paths)
        result.info["ensemble_models"] = model_names
        result.info["ensemble_weights"] = weight_text
        result.info["pred_charge_A"] = float(
            charges[result.arrays[args.mol_id_key] == monomer_ids[0]].sum()
        )
        result.info["pred_charge_B"] = float(
            charges[result.arrays[args.mol_id_key] == monomer_ids[1]].sum()
        )
        for name, value in terms.items():
            result.info[f"pred_elst_{name}_kcal_mol"] = value
        if "ELST" in dimer.info:
            result.info["deta_pred_elst"] = float(dimer.info["ELST"]) - terms["total"]
        output_dimers.append(result)

        source_index = args.index if not isinstance(loaded, list) else frame_index
        if args.summary is not None:
            row: Dict[str, object] = {
                "frame": source_index,
                "config_name": dimer.info.get("config_name", ""),
                "ensemble_size": len(model_paths),
                "requested_charge_A": float(monomer_charges[0]),
                "requested_charge_B": float(monomer_charges[1]),
                "predicted_charge_A": result.info["pred_charge_A"],
                "predicted_charge_B": result.info["pred_charge_B"],
            }
            row.update(
                {f"e_{name}_kcal_mol": terms[name] for name in ENERGY_COMPONENTS}
            )
            row.update(
                {
                    "e_charge_order_kcal_mol": terms["charge_order"],
                    "e_dipole_order_kcal_mol": terms["dipole_order"],
                    "e_quadrupole_order_kcal_mol": terms["quadrupole_order"],
                    "e_total_kcal_mol": terms["total"],
                }
            )
            if "ELST" in dimer.info:
                row["sapt_elst_kcal_mol"] = float(dimer.info["ELST"])
                row["deta_pred_elst"] = result.info["deta_pred_elst"]
            summary_rows.append(row)
        for pair_row in pair_rows:
            all_pair_rows.append({"frame": source_index, **pair_row})
        progress("Ensemble electrostatics", frame_index + 1, len(dimers), args.progress_every)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write(args.output, output_dimers, format="extxyz")
    if args.summary is not None:
        write_csv(args.summary, summary_rows)
    if args.pair_output is not None:
        write_csv(args.pair_output, all_pair_rows)
    print(f"Atomic multipoles: {args.output}")
    if args.summary is not None:
        print(f"Energy summary:    {args.summary}")
    if args.pair_output is not None:
        print(f"Atom-pair terms:   {args.pair_output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ensemble any number of multipole MACE models and compute dimer electrostatics."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="Model paths and/or glob patterns; model count is detected automatically",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional non-negative model weights; default is equal weighting",
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--index", default=":")
    parser.add_argument(
        "--output", type=Path, default=Path("ensemble_predicted_multipoles.xyz")
    )
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--pair-output", type=Path, default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--mol-id-key", default="mol_ids")
    parser.add_argument("--charge-key", default="charge")
    parser.add_argument("--progress-every", type=int, default=1000, metavar="N")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
