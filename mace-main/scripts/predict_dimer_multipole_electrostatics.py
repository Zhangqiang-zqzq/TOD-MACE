"""Predict dimer atomic multipoles and AP-Net-style electrostatic energies.

The two monomers are identified by the integer ``mol_ids`` array in an
extended XYZ file.  They are predicted separately so that each monomer sees
only intramolecular neighbours and satisfies its own total-charge constraint.

The electrostatic expansion follows ``apnet-sparse/apnet/multipoles.py``:

    E = E_qq + E_qmu + E_qQ + E_mumu + E_muQ + E_QQ

Coordinates are converted from angstrom to bohr.  MACE multipoles are assumed
to be in atomic units and the traceless MBIS quadrupoles use the same
convention as the AP-Net atom model.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from ase import Atoms
from ase.io import read, write

# Allow direct execution from a source checkout without installing MACE.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mace.calculators.mace import MACECalculator


# Keep the literal constants from apnet-sparse/apnet/multipoles.py so results
# reproduce that implementation rather than merely using equivalent units.
ANGSTROM_TO_BOHR = 1.88973
HARTREE_TO_KCAL_MOL = 627.5094737775374055927342256
ENERGY_COMPONENTS = ("qq", "qmu", "qQ", "mumu", "muQ", "QQ")


def quadrupole_6d_to_matrix(unique: np.ndarray) -> np.ndarray:
    """Convert [xx, xy, xz, yy, yz, zz] to a symmetric 3x3 matrix."""
    unique = np.asarray(unique, dtype=float)
    if unique.shape != (6,):
        raise ValueError(f"Expected a six-component quadrupole, got {unique.shape}")
    xx, xy, xz, yy, yz, zz = unique
    return np.array(
        [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]], dtype=float
    )


def interaction_tensors(
    position_a_bohr: np.ndarray, position_b_bohr: np.ndarray
) -> Tuple[np.ndarray, ...]:
    """Return AP-Net Cartesian interaction tensors T0 through T4."""
    displacement = position_b_bohr - position_a_bohr
    distance = np.linalg.norm(displacement)
    if distance <= 0.0:
        raise ValueError("Intermolecular atoms occupy the same position")

    delta = np.identity(3)
    t0 = np.asarray(distance**-1)
    t1 = distance**-3 * (-displacement)
    t2 = distance**-5 * (
        3.0 * np.outer(displacement, displacement) - distance**2 * delta
    )

    r_delta = np.multiply.outer(displacement, delta)
    t3 = -(distance**-7) * (
        15.0
        * np.multiply.outer(np.outer(displacement, displacement), displacement)
        - 3.0
        * distance**2
        * (
            r_delta
            + r_delta.transpose(1, 0, 2)
            + r_delta.transpose(2, 0, 1)
        )
    )

    rr_delta = np.multiply.outer(
        np.outer(displacement, displacement), delta
    )
    delta_delta = np.multiply.outer(delta, delta)
    t4 = distance**-9 * (
        105.0
        * np.multiply.outer(
            np.outer(displacement, displacement),
            np.outer(displacement, displacement),
        )
        - 15.0
        * distance**2
        * (
            rr_delta
            + rr_delta.transpose(0, 2, 1, 3)
            + rr_delta.transpose(0, 3, 2, 1)
            + rr_delta.transpose(2, 1, 0, 3)
            + rr_delta.transpose(3, 1, 2, 0)
            + rr_delta.transpose(2, 3, 0, 1)
        )
        + 3.0
        * distance**4
        * (
            delta_delta
            + delta_delta.transpose(0, 2, 1, 3)
            + delta_delta.transpose(0, 3, 2, 1)
        )
    )
    return t0, t1, t2, t3, t4


def evaluate_atomic_pair(
    position_a_bohr: np.ndarray,
    multipole_a: np.ndarray,
    position_b_bohr: np.ndarray,
    multipole_b: np.ndarray,
) -> Dict[str, float]:
    """Evaluate the six AP-Net multipole interaction terms in hartree."""
    t0, t1, t2, t3, t4 = interaction_tensors(
        position_a_bohr, position_b_bohr
    )
    charge_a, charge_b = multipole_a[0], multipole_b[0]
    dipole_a, dipole_b = multipole_a[1:4], multipole_b[1:4]

    # AP-Net converts its stored traceless MBIS second moments to the
    # quadrupoles used in the interaction formula with a factor of 3/2.
    quad_a = 1.5 * quadrupole_6d_to_matrix(multipole_a[4:10])
    quad_b = 1.5 * quadrupole_6d_to_matrix(multipole_b[4:10])

    return {
        "qq": float(np.sum(t0 * charge_a * charge_b)),
        "qmu": float(
            np.sum(t1 * (charge_a * dipole_b - charge_b * dipole_a))
        ),
        "qQ": float(
            np.sum(t2 * (charge_a * quad_b + charge_b * quad_a)) / 3.0
        ),
        "mumu": float(-np.sum(t2 * np.outer(dipole_a, dipole_b))),
        "muQ": float(
            -np.sum(
                t3
                * (
                    np.multiply.outer(dipole_a, quad_b)
                    - np.multiply.outer(dipole_b, quad_a)
                )
            )
            / 3.0
        ),
        "QQ": float(
            np.sum(t4 * np.multiply.outer(quad_a, quad_b)) / 9.0
        ),
    }


def evaluate_dimer(
    monomer_a: Atoms,
    multipoles_a: np.ndarray,
    monomer_b: Atoms,
    multipoles_b: np.ndarray,
    collect_pairs: bool = False,
) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    """Sum AP-Net-style intermolecular electrostatics in kcal/mol."""
    positions_a = monomer_a.positions * ANGSTROM_TO_BOHR
    positions_b = monomer_b.positions * ANGSTROM_TO_BOHR
    totals_hartree = {name: 0.0 for name in ENERGY_COMPONENTS}
    pair_rows: List[Dict[str, float]] = []

    for atom_a, (position_a, multipole_a) in enumerate(
        zip(positions_a, multipoles_a)
    ):
        for atom_b, (position_b, multipole_b) in enumerate(
            zip(positions_b, multipoles_b)
        ):
            terms = evaluate_atomic_pair(
                position_a, multipole_a, position_b, multipole_b
            )
            for name, value in terms.items():
                totals_hartree[name] += value
            if collect_pairs:
                row: Dict[str, float] = {
                    "atom_a": atom_a,
                    "atom_b": atom_b,
                    "distance_angstrom": float(
                        np.linalg.norm(position_b - position_a)
                        / ANGSTROM_TO_BOHR
                    ),
                }
                row.update(
                    {
                        f"e_{name}_kcal_mol": value * HARTREE_TO_KCAL_MOL
                        for name, value in terms.items()
                    }
                )
                row["e_total_kcal_mol"] = sum(terms.values()) * HARTREE_TO_KCAL_MOL
                pair_rows.append(row)

    terms = {
        name: value * HARTREE_TO_KCAL_MOL
        for name, value in totals_hartree.items()
    }
    terms["charge_order"] = terms["qq"]
    terms["dipole_order"] = terms["qmu"] + terms["mumu"]
    terms["quadrupole_order"] = terms["qQ"] + terms["muQ"] + terms["QQ"]
    terms["total"] = (
        terms["charge_order"]
        + terms["dipole_order"]
        + terms["quadrupole_order"]
    )
    return terms, pair_rows


def parse_monomer_charges(value: object, count: int) -> np.ndarray:
    """Parse an extxyz charge field such as array([0, -1]) or ``"0 -1"``."""
    if isinstance(value, str):
        cleaned = value.replace(",", " ").replace("[", " ").replace("]", " ")
        charges = np.fromstring(cleaned, sep=" ", dtype=float)
    else:
        charges = np.asarray(value, dtype=float).reshape(-1)
    if charges.size != count:
        raise ValueError(
            f"Expected {count} monomer charges, found {charges.size}: {value!r}"
        )
    return charges


def predict_monomer(
    atoms: Atoms, total_charge: float, calculator: MACECalculator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict one monomer while enforcing its specified net charge."""
    atoms = atoms.copy()
    atoms.info["charge"] = float(total_charge)
    atoms.info["total_charge"] = float(total_charge)
    calculator.calculate(atoms)
    charges = (
        np.asarray(calculator.results["mbis_charge"], dtype=float)
        .reshape(-1)
        .copy()
    )
    # The model already applies this AP-Net projection in float32.  Repeat it
    # in float64 to remove the few-microelectron roundoff left by accumulation.
    charges -= (charges.sum() - float(total_charge)) / len(charges)
    dipoles = np.asarray(calculator.results["mbis_dipole"]).reshape(-1, 3).copy()
    quadrupoles = (
        np.asarray(calculator.results["mbis_quadrupole"]).reshape(-1, 6).copy()
    )
    return charges, dipoles, quadrupoles


def normalize_index(index: str) -> object:
    """Accept ASE slice syntax as well as a single integer index."""
    try:
        return int(index)
    except ValueError:
        return index


def load_calculator(model_path: Path, device: str) -> MACECalculator:
    """Load a GPU- or CPU-saved model on the requested device."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = torch.load(
        model_path, map_location=device, weights_only=False
    )
    parameter = next(model.parameters())
    default_dtype = "float64" if parameter.dtype == torch.float64 else "float32"
    return MACECalculator(
        models=model,
        model_type="Atomic_Charge_Multipoles_MACE",
        device=device,
        default_dtype=default_dtype,
    )


def write_csv(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args: argparse.Namespace) -> None:
    calculator = load_calculator(args.model, args.device)
    loaded = read(args.input, index=normalize_index(args.index))
    dimers: Sequence[Atoms] = loaded if isinstance(loaded, list) else [loaded]
    total_dimers = len(dimers)

    output_dimers: List[Atoms] = []
    summary_rows: List[Dict[str, object]] = []
    all_pair_rows: List[Dict[str, object]] = []

    for frame_index, dimer in enumerate(dimers):
        if args.mol_id_key not in dimer.arrays:
            raise KeyError(
                f"Frame {frame_index} has no atomic array '{args.mol_id_key}'"
            )
        monomer_ids = np.unique(dimer.arrays[args.mol_id_key])
        if monomer_ids.size != 2:
            raise ValueError(
                f"Frame {frame_index} must contain exactly two monomer IDs; "
                f"found {monomer_ids.tolist()}"
            )
        if args.charge_key not in dimer.info:
            raise KeyError(
                f"Frame {frame_index} has no info field '{args.charge_key}'"
            )
        monomer_charges = parse_monomer_charges(
            dimer.info[args.charge_key], monomer_ids.size
        )

        charges_all = np.empty(len(dimer), dtype=float)
        dipoles_all = np.empty((len(dimer), 3), dtype=float)
        quadrupoles_all = np.empty((len(dimer), 6), dtype=float)
        monomers: List[Atoms] = []
        multipoles: List[np.ndarray] = []

        for monomer_id, total_charge in zip(monomer_ids, monomer_charges):
            mask = dimer.arrays[args.mol_id_key] == monomer_id
            monomer = dimer[mask]
            charge, dipole, quadrupole = predict_monomer(
                monomer, total_charge, calculator
            )
            charges_all[mask] = charge
            dipoles_all[mask] = dipole
            quadrupoles_all[mask] = quadrupole
            monomers.append(monomer)
            multipoles.append(
                np.concatenate(
                    [charge[:, None], dipole, quadrupole], axis=1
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
        result.arrays["pred_mbis_charge"] = charges_all
        result.arrays["pred_mbis_dipole"] = dipoles_all
        result.arrays["pred_mbis_quadrupole"] = quadrupoles_all
        result.info["pred_charge_A"] = float(charges_all[
            result.arrays[args.mol_id_key] == monomer_ids[0]
        ].sum())
        result.info["pred_charge_B"] = float(charges_all[
            result.arrays[args.mol_id_key] == monomer_ids[1]
        ].sum())
        for name, value in terms.items():
            result.info[f"pred_elst_{name}_kcal_mol"] = value
        if "ELST" in dimer.info:
            result.info["deta_pred_elst"] = (
                float(dimer.info["ELST"]) - terms["total"]
            )
        output_dimers.append(result)

        source_index = args.index if not isinstance(loaded, list) else frame_index
        if args.summary is not None:
            row: Dict[str, object] = {
                "frame": source_index,
                "config_name": dimer.info.get("config_name", ""),
                "monomer_A_id": int(monomer_ids[0]),
                "monomer_B_id": int(monomer_ids[1]),
                "requested_charge_A": float(monomer_charges[0]),
                "requested_charge_B": float(monomer_charges[1]),
                "predicted_charge_A": result.info["pred_charge_A"],
                "predicted_charge_B": result.info["pred_charge_B"],
            }
            row.update(
                {
                    f"e_{name}_kcal_mol": terms[name]
                    for name in ENERGY_COMPONENTS
                }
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
                row["deta_pred_elst"] = (
                    float(dimer.info["ELST"]) - terms["total"]
                )
                row["error_vs_sapt_elst_kcal_mol"] = (
                    terms["total"] - float(dimer.info["ELST"])
                )
            summary_rows.append(row)

        for pair_row in pair_rows:
            all_pair_rows.append({"frame": source_index, **pair_row})

        if args.verbose:
            print(
                f"frame {source_index}: "
                f"charges=({result.info['pred_charge_A']:.6f}, "
                f"{result.info['pred_charge_B']:.6f}), "
                f"E_elst={terms['total']:.6f} kcal/mol",
                flush=True,
            )

        processed = frame_index + 1
        if (
            not args.verbose
            and args.progress_every > 0
            and (
                processed % args.progress_every == 0
                or processed == total_dimers
            )
        ):
            percentage = 100.0 * processed / total_dimers
            print(
                f"Progress: {processed}/{total_dimers} "
                f"({percentage:.1f}%)",
                flush=True,
            )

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
        description=(
            "Predict two monomers separately and calculate AP-Net-style "
            "multipole electrostatic interaction energies."
        )
    )
    parser.add_argument(
        "--model", type=Path, default=Path("MACE_zhongxing_2.0.model")
    )
    parser.add_argument(
        "--input", type=Path, default=Path("100_999combined_SAPT0_results.xyz")
    )
    parser.add_argument(
        "--index",
        default="0",
        help="ASE index/slice syntax: 0 for one dimer, ':' for all dimers",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("predicted_dimer_multipoles.xyz")
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=None,
        help="Optional dimer-level electrostatic energy summary CSV",
    )
    parser.add_argument(
        "--pair-output",
        type=Path,
        default=None,
        help="Optional CSV containing all intermolecular atom-pair terms",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--mol-id-key", default="mol_ids")
    parser.add_argument("--charge-key", default="charge")
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print one charge/energy line for every processed dimer",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=1000,
        metavar="N",
        help=(
            "Print compact progress every N dimers (default: 1000); "
            "set to 0 to disable"
        ),
    )
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
