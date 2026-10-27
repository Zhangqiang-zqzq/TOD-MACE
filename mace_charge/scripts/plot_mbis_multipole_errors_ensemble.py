"""Evaluate and plot an ensemble of atomic MBIS multipole MACE models.

Model paths (or glob patterns) are supplied through ``--models``; the number
of ensemble members is detected automatically.
"""

from __future__ import annotations

import argparse
import csv
import gc
import sys
from pathlib import Path

import numpy as np
import torch
from ase.io import read, write

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mace.tools import torch_tools
from scripts.plot_mbis_multipole_errors import (
    attach_predictions,
    load_model,
    make_figure,
    predict,
    prepare_dataset,
    resolve_device,
    save_metrics,
)
from scripts.predict_dimer_multipole_electrostatics_ensemble import (
    enforce_charge,
    make_quadrupoles_traceless,
    normalized_weights,
    resolve_model_paths,
)


def save_uncertainty(
    standard_deviations: tuple[np.ndarray, np.ndarray, np.ndarray], path: Path
) -> None:
    names = ("Monopole", "Dipole components", "Quadrupole components")
    rows = []
    for name, values in zip(names, standard_deviations):
        flat = np.asarray(values).reshape(-1)
        rows.append(
            {
                "quantity": name,
                "n": flat.size,
                "mean_model_std": float(np.mean(flat)),
                "rms_model_std": float(np.sqrt(np.mean(flat**2))),
                "max_model_std": float(np.max(flat)),
            }
        )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def enforce_structure_constraints(
    atoms_list,
    charge: np.ndarray,
    quadrupole: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    charge = np.asarray(charge, dtype=float).reshape(-1, 1).copy()
    quadrupole = make_quadrupoles_traceless(quadrupole)
    start = 0
    for structure_index, atoms in enumerate(atoms_list):
        stop = start + len(atoms)
        total_charge = atoms.info.get("total_charge", atoms.info.get("charge", 0.0))
        total_charge_array = np.asarray(total_charge, dtype=float).reshape(-1)
        if total_charge_array.size != 1:
            raise ValueError(
                f"Structure {structure_index} must have one molecular charge, "
                f"found {total_charge!r}"
            )
        charge[start:stop, 0] = enforce_charge(
            charge[start:stop, 0], float(total_charge_array[0])
        )
        start = stop
    return charge, quadrupole


def attach_uncertainties(atoms_list, standard_deviations) -> None:
    charge_std, dipole_std, quadrupole_std = standard_deviations
    start = 0
    for atoms in atoms_list:
        stop = start + len(atoms)
        atoms.arrays["pred_mbis_charge_std"] = charge_std[start:stop].reshape(-1)
        atoms.arrays["pred_mbis_dipole_std"] = dipole_std[start:stop]
        atoms.arrays["pred_mbis_quadrupole_std"] = quadrupole_std[start:stop]
        start = stop


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Make MBIS multipole error plots for an arbitrary-size model ensemble."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="Model paths and/or glob patterns; model count is detected automatically",
    )
    parser.add_argument("--weights", nargs="+", type=float, default=None)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-prefix", default="mbis_multipole_ensemble_test")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-structures", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_paths = resolve_model_paths(args.models)
    weights = normalized_weights(args.weights, len(model_paths))
    input_path = Path(args.input).resolve()
    output_prefix = Path(args.output_prefix).resolve()
    device = resolve_device(args.device)
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    if not input_path.is_file():
        raise FileNotFoundError(f"Test set not found: {input_path}")

    atoms_list = read(input_path, index=":")
    if args.max_structures is not None:
        atoms_list = atoms_list[: args.max_structures]
    if not atoms_list:
        raise ValueError("The selected test set is empty")

    print(f"Device: {device}")
    print(f"Ensemble models: {len(model_paths)}")
    for index, (path, weight) in enumerate(zip(model_paths, weights), start=1):
        print(f"  {index}: weight={weight:.8f}  {path}")
    print(f"Structures: {len(atoms_list)}; atoms: {sum(map(len, atoms_list))}")

    prediction_mean = None
    prediction_m2 = None
    references = None
    graphs = None
    signature = None

    cumulative_weight = 0.0
    for model_index, (model_path, weight) in enumerate(
        zip(model_paths, weights), start=1
    ):
        new_cumulative_weight = cumulative_weight + weight
        update_ratio = weight / new_cumulative_weight
        print(f"\nModel {model_index}/{len(model_paths)}: {model_path}")
        model = load_model(model_path, device)
        model_signature = (
            tuple(int(z) for z in model.atomic_numbers.detach().cpu().tolist()),
            float(model.r_max.detach().cpu()),
            next(model.parameters()).dtype,
        )
        if signature is None:
            signature = model_signature
            model_dtype = model_signature[2]
            torch.set_default_dtype(model_dtype)
            torch_tools.set_default_dtype(
                "float64" if model_dtype == torch.float64 else "float32"
            )
            graphs, ref_charge, ref_dipole, ref_quad = prepare_dataset(
                atoms_list, model
            )
            references = (
                np.concatenate(ref_charge, axis=0),
                np.concatenate(ref_dipole, axis=0),
                np.concatenate(ref_quad, axis=0),
            )
        elif model_signature != signature:
            raise ValueError(
                "All ensemble models must have identical atomic numbers, r_max, "
                f"and dtype. First={signature}, current={model_signature}"
            )

        current = predict(model, graphs, device, args.batch_size)
        if prediction_mean is None:
            prediction_mean = [np.zeros_like(value, dtype=float) for value in current]
            prediction_m2 = [
                np.zeros_like(value, dtype=float) for value in current
            ]
        for quantity_index, value in enumerate(current):
            value = np.asarray(value, dtype=float)
            delta = value - prediction_mean[quantity_index]
            prediction_mean[quantity_index] += update_ratio * delta
            prediction_m2[quantity_index] += (
                weight
                * delta
                * (value - prediction_mean[quantity_index])
            )

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        cumulative_weight = new_cumulative_weight

    predictions = tuple(prediction_mean)
    pred_charge, pred_quad = enforce_structure_constraints(
        atoms_list, predictions[0], predictions[2]
    )
    predictions = (pred_charge, predictions[1], pred_quad)
    standard_deviations = tuple(
        np.sqrt(np.maximum(second / cumulative_weight, 0.0))
        for second in prediction_m2
    )

    if any(ref.shape != pred.shape for ref, pred in zip(references, predictions)):
        shapes = [(ref.shape, pred.shape) for ref, pred in zip(references, predictions)]
        raise RuntimeError(f"Reference/prediction shape mismatch: {shapes}")

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    metric_rows = make_figure(references, predictions, output_prefix)
    metrics_path = output_prefix.with_name(output_prefix.name + "_metrics.csv")
    uncertainty_path = output_prefix.with_name(
        output_prefix.name + "_uncertainty.csv"
    )
    save_metrics(metric_rows, metrics_path)
    save_uncertainty(standard_deviations, uncertainty_path)

    attach_predictions(atoms_list, references, predictions)
    attach_uncertainties(atoms_list, standard_deviations)
    model_names = ",".join(path.name for path in model_paths)
    weight_text = ",".join(f"{weight:.12g}" for weight in weights)
    for atoms in atoms_list:
        atoms.info["ensemble_size"] = len(model_paths)
        atoms.info["ensemble_models"] = model_names
        atoms.info["ensemble_weights"] = weight_text
    predicted_xyz_path = output_prefix.with_name(
        output_prefix.name + "_predicted.xyz"
    )
    write(predicted_xyz_path, atoms_list, format="extxyz")

    print("\nEnsemble test-set metrics")
    for row in metric_rows:
        print(
            f"{row['quantity']:<24} MAE={row['mae']:.6f}  "
            f"RMSE={row['rmse']:.6f}  R2={row['r2']:.6f}  "
            f"max|error|={row['max_abs_error']:.6f}"
        )
    print(f"\nFigure: {output_prefix}.png/.tiff/.pdf/.svg")
    print(f"Metrics: {metrics_path}")
    print(f"Uncertainty: {uncertainty_path}")
    print(f"Predicted extxyz: {predicted_xyz_path}")


if __name__ == "__main__":
    main()
