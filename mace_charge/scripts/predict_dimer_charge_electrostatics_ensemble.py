"""Average multipole models, write only atomic charges to extxyz.

Dipoles and Cartesian traceless quadrupoles are still predicted and used for
the complete multipole electrostatic expansion.  They are deliberately not
stored as atomic arrays in the output file.  The original single-model and
ensemble scripts are not modified.
"""

from __future__ import annotations

import argparse
import gc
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
    predict_monomer,
    write_csv,
)
from scripts.predict_dimer_multipole_electrostatics_ensemble import (
    enforce_charge,
    make_quadrupoles_traceless,
    normalized_weights,
    progress,
    resolve_model_paths,
    validate_dimer,
)


def run(args: argparse.Namespace) -> None:
    model_paths = resolve_model_paths(args.models)
    weights = normalized_weights(args.weights, len(model_paths))
    loaded = read(args.input, index=normalize_index(args.index))
    dimers: Sequence[Atoms] = loaded if isinstance(loaded, list) else [loaded]
    if not dimers:
        raise ValueError("The selected input contains no dimers")

    print(f"Ensemble models: {len(model_paths)}")
    for model_number, (model_path, weight) in enumerate(
        zip(model_paths, weights), start=1
    ):
        print(f"  {model_number}: weight={weight:.8f}  {model_path}")
    print(f"Dimers: {len(dimers)}", flush=True)

    metadata = [
        validate_dimer(dimer, frame_index, args.mol_id_key, args.charge_key)
        for frame_index, dimer in enumerate(dimers)
    ]
    charge_mean = [np.zeros(len(dimer), dtype=float) for dimer in dimers]
    dipole_mean = [np.zeros((len(dimer), 3), dtype=float) for dimer in dimers]
    quad_mean = [np.zeros((len(dimer), 6), dtype=float) for dimer in dimers]

    # Weighted online mean.  With no --weights this is the ordinary arithmetic
    # mean: (prediction_1 + ... + prediction_N) / N.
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

                charge_mean[frame_index][mask] += update_ratio * (
                    charge - charge_mean[frame_index][mask]
                )
                dipole_mean[frame_index][mask] += update_ratio * (
                    dipole - dipole_mean[frame_index][mask]
                )
                quad_mean[frame_index][mask] += update_ratio * (
                    quadrupole - quad_mean[frame_index][mask]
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

    for frame_index, (dimer, (monomer_ids, monomer_charges)) in enumerate(
        zip(dimers, metadata)
    ):
        charges = charge_mean[frame_index]
        dipoles = dipole_mean[frame_index]
        quadrupoles = make_quadrupoles_traceless(quad_mean[frame_index])

        # Reapply the requested integer charge after averaging to remove any
        # floating-point accumulation error for each monomer independently.
        for monomer_id, total_charge in zip(monomer_ids, monomer_charges):
            mask = dimer.arrays[args.mol_id_key] == monomer_id
            charges[mask] = enforce_charge(charges[mask], total_charge)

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
        # Do not carry stale prediction arrays through when an already
        # annotated extxyz file is used as input.
        for key in (
            "pred_mbis_dipole",
            "pred_mbis_quadrupole",
            "pred_mbis_charge_std",
            "pred_mbis_dipole_std",
            "pred_mbis_quadrupole_std",
        ):
            result.arrays.pop(key, None)
        # This is intentionally the only newly saved per-atom prediction.
        result.arrays["pred_mbis_charge"] = charges
        result.info["pred_charge_A"] = float(
            charges[result.arrays[args.mol_id_key] == monomer_ids[0]].sum()
        )
        result.info["pred_charge_B"] = float(
            charges[result.arrays[args.mol_id_key] == monomer_ids[1]].sum()
        )
        for name, value in terms.items():
            result.info[f"pred_elst_{name}_kcal_mol"] = value
        # Use SAPT0 ELST when available; otherwise accept the DM-EDA ES reference.
        reference_key = next(
            (
                key
                for key in ("ELST", "ES")
                if key in dimer.info and dimer.info[key] is not None
            ),
            None,
        )
        reference_value = (
            float(dimer.info[reference_key]) if reference_key is not None else None
        )
        if reference_value is not None:
            result.info["deta_pred_elst"] = reference_value - terms["total"]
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
            if reference_value is not None:
                if reference_key == "ELST":
                    row["sapt_elst_kcal_mol"] = reference_value
                else:
                    row["es_kcal_mol"] = reference_value
                row["deta_pred_elst"] = result.info["deta_pred_elst"]
            summary_rows.append(row)
        for pair_row in pair_rows:
            all_pair_rows.append({"frame": source_index, **pair_row})
        progress(
            "Ensemble electrostatics",
            frame_index + 1,
            len(dimers),
            args.progress_every,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write(args.output, output_dimers, format="extxyz")
    if args.summary is not None:
        write_csv(args.summary, summary_rows)
    if args.pair_output is not None:
        write_csv(args.pair_output, all_pair_rows)
    print(f"Atomic charges and electrostatics: {args.output}")
    if args.summary is not None:
        print(f"Energy summary:                  {args.summary}")
    if args.pair_output is not None:
        print(f"Atom-pair terms:                 {args.pair_output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Average multipole MACE models, calculate dimer electrostatics, "
            "and save only predicted atomic charges in extxyz."
        )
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
        "--output", type=Path, default=Path("ensemble_predicted_charges.xyz")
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
