"""Run Atomic_Charge_Multipoles_MACE and verify charge/quadrupole constraints."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from ase.io import read, write

# Allow direct execution from a source checkout without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mace.calculators.mace import MACECalculator


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="MACE_MBIS_Multipoles.model")
    parser.add_argument("--input", default="MBIS.xyz")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--total-charge", type=float, default=None)
    parser.add_argument("--output", default="predicted_multipoles.xyz")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    atoms = read(args.input, index=args.index)
    total_charge = args.total_charge
    if total_charge is None:
        total_charge = atoms.info.get(
            "total_charge", atoms.info.get("charge", 0.0)
        )
    # MACECalculator's default key mapping reads molecular charge from "charge".
    atoms.info["charge"] = float(total_charge)

    model = torch.load(
        args.model, map_location=args.device, weights_only=False
    )
    calculator = MACECalculator(
        models=model,
        model_type="Atomic_Charge_Multipoles_MACE",
        device=args.device,
        default_dtype="float32",
    )
    calculator.calculate(atoms)

    charges = np.asarray(calculator.results["mbis_charge"]).reshape(-1)
    dipoles = np.asarray(calculator.results["mbis_dipole"])
    quadrupoles = np.asarray(calculator.results["mbis_quadrupole"])
    traces = quadrupoles[:, 0] + quadrupoles[:, 3] + quadrupoles[:, 5]

    atoms.arrays["pred_mbis_charge"] = charges
    atoms.arrays["pred_mbis_dipole"] = dipoles
    atoms.arrays["pred_mbis_quadrupole"] = quadrupoles
    write(args.output, atoms, format="extxyz")

    print(f"atoms: {len(atoms)}")
    print(f"requested total charge: {total_charge:.8f}")
    print(f"predicted total charge: {charges.sum():.8f}")
    print(f"charge error: {charges.sum() - total_charge:.3e}")
    print(f"maximum absolute quadrupole trace: {np.abs(traces).max():.3e}")
    print(f"prediction written to: {args.output}")


if __name__ == "__main__":
    main()
