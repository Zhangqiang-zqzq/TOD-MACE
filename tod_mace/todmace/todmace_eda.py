#!/usr/bin/env python3
"""Self-contained MACE-multipole + TOD-MACE + D3(BJ) EDA predictor.

This module combines the API, graph/prediction helpers, model validation, and
relative model configuration used by ``example_todmace_eda.py``. Keep the
``mace_zz`` directory tree together when moving the project.
"""

from __future__ import annotations

import argparse
import gc
import glob
import importlib
import importlib.util
import io
import math
import re
import sys
import warnings
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from types import SimpleNamespace
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union


TODMACE_REPO = Path(__file__).resolve().parent.parent
if str(TODMACE_REPO) not in sys.path:
    sys.path.insert(0, str(TODMACE_REPO))

warnings.filterwarnings(
    "ignore",
    message=r"Environment variable TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD detected.*",
    category=UserWarning,
)

# Optional acceleration packages may print notices during import. Keep this
# quiet so the model-loading progress bar remains readable.
with redirect_stdout(io.StringIO()):
    import numpy as np
    import torch
    from ase import Atoms
    from todmace.data import AtomicData, KeySpecification, config_from_atoms
    from todmace.tools import torch_geometric
    from todmace.tools.utils import AtomicNumberTable
    from todmace.modules.models import normalize_inter_types

    # Import TOD-MACE classes before torch.load deserializes full model objects.
    import todmace  # noqa: F401
_TORCHSCRIPT_LOAD_LOCK = RLock()


@contextmanager
def _map_nested_torchscript_loads(device: Union[str, torch.device]):
    """Map TorchScript modules embedded in checkpoints to the target device.

    e3nn checkpoints can contain serialized TorchScript modules. Their
    __setstate__ loader calls torch.jit.load without forwarding the outer
    torch.load(map_location=...) setting, so CUDA-tagged checkpoints fail on
    CPU-only hosts unless this nested load is mapped explicitly.
    """
    target_device = torch.device(device)
    with _TORCHSCRIPT_LOAD_LOCK:
        original_jit_load = torch.jit.load

        def mapped_jit_load(file, map_location=None, *args, **kwargs):
            if map_location is None:
                map_location = target_device
            return original_jit_load(file, map_location, *args, **kwargs)

        torch.jit.load = mapped_jit_load
        try:
            yield
        finally:
            torch.jit.load = original_jit_load


def as_float(value: object) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu().reshape(-1)[0])
    return float(value)


def model_cutoff(model: torch.nn.Module) -> float:
    values = []
    for name in ("r_max", "r_max_intra", "r_max_inter"):
        value = getattr(model, name, None)
        if value is not None:
            values.append(as_float(value))
    if not values:
        raise ValueError("Cannot determine the neighbor cutoff from the model.")
    return max(values)


def model_atomic_numbers(model: torch.nn.Module) -> List[int]:
    values = getattr(model, "atomic_numbers", None)
    if values is None:
        raise ValueError("The model does not contain atomic_numbers.")
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().reshape(-1).tolist()
    return [int(value) for value in values]


def charge_modes(model: torch.nn.Module) -> tuple[bool, bool]:
    use_atomic = bool(getattr(model, "use_atomic_charge", False))
    use_monomer = bool(
        getattr(model, "use_monomer_charge", getattr(model, "use_charge", False))
    )
    if use_atomic and use_monomer:
        raise ValueError("Invalid model: atomic and monomer charge modes are both enabled.")
    return use_atomic, use_monomer


def topology_decoupling_mode(model: torch.nn.Module) -> bool:
    """Return whether the saved model requires monomer membership labels."""
    # Models saved before this option existed were topology-decoupled models.
    return bool(getattr(model, "topology_decoupling", True))


def validate_frame(
    atoms: Atoms,
    index: int,
    args: argparse.Namespace,
    use_atomic_charge: bool,
    use_monomer_charge: bool,
    topology_decoupling: bool,
) -> None:
    requires_mol_ids = topology_decoupling or use_monomer_charge
    if requires_mol_ids:
        if args.mol_ids_key not in atoms.arrays:
            reason = (
                "topology-decoupled TODMACE"
                if topology_decoupling
                else "monomer-charge assignment"
            )
            raise KeyError(
                f"Frame {index}: missing per-atom array '{args.mol_ids_key}', "
                f"which is required for {reason}."
            )
        mol_ids = np.asarray(atoms.arrays[args.mol_ids_key]).reshape(-1)
        if len(mol_ids) != len(atoms):
            raise ValueError(
                f"Frame {index}: mol_ids length does not match atom count."
            )

    if use_atomic_charge:
        if args.atomic_charge_key not in atoms.arrays:
            raise KeyError(
                f"Frame {index}: atomic-charge model requires array "
                f"'{args.atomic_charge_key}'."
            )
        charges = np.asarray(atoms.arrays[args.atomic_charge_key]).reshape(-1)
        if len(charges) != len(atoms):
            raise ValueError(
                f"Frame {index}: atomic charge count does not match atom count."
            )
        if not np.isfinite(charges).all():
            raise ValueError(f"Frame {index}: atomic charges contain NaN or infinity.")

    if use_monomer_charge and args.monomer_charge_key not in atoms.info:
        raise KeyError(
            f"Frame {index}: monomer-charge model requires info key "
            f"'{args.monomer_charge_key}'."
        )


def build_graphs(
    frames: Sequence[Atoms],
    args: argparse.Namespace,
    model: torch.nn.Module,
    frame_offset: int = 0,
) -> List[AtomicData]:
    use_atomic_charge, use_monomer_charge = charge_modes(model)
    topology_decoupling = topology_decoupling_mode(model)
    arrays_keys = {}
    if topology_decoupling or use_monomer_charge:
        arrays_keys["mol_ids"] = args.mol_ids_key
    keys = KeySpecification(arrays_keys=arrays_keys, info_keys={})
    if use_atomic_charge:
        keys.arrays_keys["atomic_charge"] = args.atomic_charge_key
    if use_monomer_charge:
        keys.info_keys["charge"] = args.monomer_charge_key

    z_table = AtomicNumberTable(model_atomic_numbers(model))
    cutoff = model_cutoff(model)
    heads = getattr(model, "heads", None)
    graphs: List[AtomicData] = []
    for index, atoms in enumerate(frames):
        absolute_index = frame_offset + index
        validate_frame(
            atoms,
            absolute_index,
            args,
            use_atomic_charge,
            use_monomer_charge,
            topology_decoupling,
        )
        config = config_from_atoms(atoms, key_specification=keys)
        try:
            graph = AtomicData.from_config(
                config,
                z_table=z_table,
                cutoff=cutoff,
                heads=heads if heads is not None else ["Default"],
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to prepare XYZ frame {absolute_index}: {exc}"
            ) from exc
        graphs.append(graph)
    return graphs


def predict_graphs(
    model: torch.nn.Module,
    graphs: Sequence[AtomicData],
    device: torch.device,
    batch_size: int,
    num_workers: int,
    progress_offset: int = 0,
    progress_total: Optional[int] = None,
    show_progress: bool = False,
) -> np.ndarray:
    loader = torch_geometric.dataloader.DataLoader(
        graphs,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        # With a single worker, pinning is performed in the main process and
        # does not improve this inference path.  Disabling it also avoids
        # unnecessary file-descriptor/shared-memory pressure on clusters.
        pin_memory=device.type == "cuda" and num_workers > 0,
        persistent_workers=num_workers > 0,
    )
    predictions: List[np.ndarray] = []
    completed = 0
    with torch.inference_mode():
        for batch in loader:
            batch = batch.to(device, non_blocking=device.type == "cuda")
            output = model(batch.to_dict())
            energy = output.get("interaction_energy", output.get("energy"))
            if energy is None:
                raise KeyError("Model output contains neither interaction_energy nor energy.")
            values = energy.detach().cpu().reshape(-1).numpy()
            predictions.append(values)
            if show_progress:
                completed += len(values)
                total = progress_total if progress_total is not None else len(graphs)
                print(
                    f"Predicted {progress_offset + completed}/{total} structures",
                    end="\r",
                    flush=True,
                )
    result = np.concatenate(predictions) if predictions else np.empty(0)
    if len(result) != len(graphs):
        raise RuntimeError(
            f"Prediction count mismatch: received {len(result)} for {len(graphs)} frames."
        )
    return result


def scalar_tensor_value(value: object) -> object:
    if isinstance(value, torch.Tensor) and value.numel() == 1:
        return value.detach().cpu().item()
    return value


@dataclass(frozen=True)
class ComponentModel:
    label: str
    paths: Sequence[Path]
    expected_interaction_type: str
    xyz_output_key: str


def shared_model_signature(model: torch.nn.Module) -> dict:
    """Graph/input metadata that must agree across component models.

    The intermolecular radial family and radial-channel count are deliberately
    excluded: they are internal model choices and may differ between energy
    components without changing the graph or auxiliary input contract.
    """
    return {
        "class": model.__class__.__name__,
        "architecture_version": scalar_tensor_value(
            getattr(model, "todmace_architecture_version", None)
        ),
        "atomic_numbers": tuple(model_atomic_numbers(model)),
        "charge_modes": charge_modes(model),
        "r_max": model_cutoff(model),
        "r_max_intra": as_float(getattr(model, "r_max_intra", model_cutoff(model))),
        "r_max_inter": as_float(getattr(model, "r_max_inter", model_cutoff(model))),
        "num_interactions": scalar_tensor_value(
            getattr(model, "num_interactions", None)
        ),
        "use_atomic_charge": bool(getattr(model, "use_atomic_charge", False)),
        "use_monomer_charge": bool(
            getattr(model, "use_monomer_charge", False)
        ),
    }


def validate_model_set(
    components: Sequence[ComponentModel],
    model_cache: Optional[Dict[Path, torch.nn.Module]] = None,
) -> dict:
    """Validate model roles and optionally retain the loaded CPU models."""
    reference_signature = None
    for component in components:
        if not component.paths:
            raise ValueError(f"No models were supplied for {component.label}.")
        for model_path in component.paths:
            if not model_path.is_file():
                raise FileNotFoundError(f"Model not found: {model_path}")
            with redirect_stdout(io.StringIO()), _map_nested_torchscript_loads("cpu"):
                model = torch.load(
                    model_path, map_location="cpu", weights_only=False
                )
            if not isinstance(model, torch.nn.Module):
                raise TypeError(
                    f"Model file does not contain a torch module: {model_path}"
                )
            actual_interaction_type = getattr(model, "interaction_type", None)
            radial_family = getattr(model, "inter_types", None)
            if radial_family is not None:
                radial_family = normalize_inter_types(radial_family)
                model.inter_types = radial_family
            untyped_shared_basis = (
                str(radial_family).strip().lower() in {"baeb", "bessel"}
                and actual_interaction_type is None
            )
            if (
                actual_interaction_type != component.expected_interaction_type
                and not untyped_shared_basis
            ):
                raise ValueError(
                    f"Wrong model assigned to {component.label}: expected "
                    f"interaction_type={component.expected_interaction_type!r}, got "
                    f"{actual_interaction_type!r} with inter_types={radial_family!r} "
                    f"from {model_path}."
                )

            signature = shared_model_signature(model)
            if reference_signature is None:
                reference_signature = signature
            else:
                mismatches = []
                for field, reference_value in reference_signature.items():
                    candidate_value = signature[field]
                    if field in {"r_max", "r_max_intra", "r_max_inter"}:
                        matches = np.isclose(
                            float(reference_value),
                            float(candidate_value),
                            rtol=0.0,
                            atol=1.0e-8,
                        )
                    else:
                        matches = reference_value == candidate_value
                    if not matches:
                        mismatches.append(
                            f"{field}: first={reference_value!r}, "
                            f"candidate={candidate_value!r}"
                        )
                if mismatches:
                    raise ValueError(
                        f"Model assigned to {component.label} is incompatible "
                        "with the other component models:\n  - "
                        + "\n  - ".join(mismatches)
                    )
            if model_cache is not None:
                model.eval()
                model_cache[model_path] = model
            else:
                del model

    if reference_signature is None:
        raise RuntimeError("No component models were provided.")
    return reference_signature

PathLike = Union[str, Path]
BOHR_TO_ANGSTROM = 0.529177210903
ANGSTROM_TO_BOHR_D3 = 1.8897261246257702
HARTREE_TO_KCAL_MOL = 627.5094740631
MTP_TERMS = ("qq", "qmu", "qQ", "mumu", "muQ", "QQ")


class AtomicMultipoleResult(dict):
    """Mapping of atomic multipole arrays with a table-formatted string view."""

    def __init__(self, values: Mapping[str, np.ndarray], symbols: Sequence[str]):
        super().__init__(values)
        self.symbols = tuple(str(symbol) for symbol in symbols)

    def __str__(self) -> str:
        lines = [
            "Atomic multipoles (atomic units; ensemble mean)",
            " idx el      q          mux         muy         muz         "
            "Qxx         Qxy         Qxz         Qyy         Qyz         Qzz",
        ]
        for index, symbol in enumerate(self.symbols):
            values = np.concatenate(
                (
                    [self["charge"][index]],
                    self["dipole"][index],
                    self["quadrupole"][index],
                )
            )
            lines.append(
                f"{index:4d} {symbol:<2s} "
                + " ".join(f"{value:11.6f}" for value in values)
            )
        return "\n".join(lines)


class MultipolarElectrostaticResult(dict):
    """Mapping of MTP terms with a table-formatted string view."""

    def __str__(self) -> str:
        lines = ["Multipolar electrostatic terms (kcal/mol)"]
        for name in MTP_TERMS:
            if name in self:
                lines.append(f"  {name:>4s}: {self[name]: .8f}")
        if "MTP" in self:
            lines.append(f"  {'MTP':>4s}: {self['MTP']: .8f}")
        return "\n".join(lines)


@dataclass(frozen=True)
class ModelPaths:
    """Paths for the atomic-property and four DM-EDA model ensembles."""

    multipole: Sequence[PathLike]
    es_residual: Sequence[PathLike]
    exrep: Sequence[PathLike]
    pol: Sequence[PathLike]
    corr_minus_disp: Sequence[PathLike]


@dataclass(frozen=True)
class SAPT0ModelPaths:
    """Paths for the SAPT0 atomic-property and component model ensembles."""

    multipole: Sequence[PathLike]
    elst_residual: Sequence[PathLike]
    exch: Sequence[PathLike]
    ind: Sequence[PathLike]
    disp_residual: Sequence[PathLike]


def _expand_model_paths(entries: Sequence[PathLike], label: str) -> Tuple[Path, ...]:
    resolved = []
    seen = set()
    for entry in entries:
        text = str(Path(entry).expanduser())
        matches = sorted(glob.glob(text)) if glob.has_magic(text) else [text]
        if not matches:
            raise FileNotFoundError(f"No {label} models matched {entry!r}")
        for match in matches:
            path = Path(match).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(f"{label} model not found: {path}")
            if path not in seen:
                resolved.append(path)
                seen.add(path)
    if not resolved:
        raise ValueError(f"At least one {label} model is required")
    return tuple(resolved)


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device='cuda' was requested, but CUDA is unavailable")
    return device


def _weighted_mean_std(values: np.ndarray, weights: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = np.average(values, axis=0, weights=weights)
    variance = np.average((values - mean) ** 2, axis=0, weights=weights)
    return mean, np.sqrt(np.maximum(variance, 0.0))


def _normalised_weights(count: int, weights: Optional[Sequence[float]]) -> np.ndarray:
    if weights is None:
        return np.full(count, 1.0 / count, dtype=float)
    result = np.asarray(weights, dtype=float)
    if result.shape != (count,):
        raise ValueError(f"Expected {count} ensemble weights, received {result.size}")
    if not np.all(np.isfinite(result)) or np.any(result < 0.0) or result.sum() <= 0.0:
        raise ValueError("Ensemble weights must be finite, non-negative, and not all zero")
    return result / result.sum()


def _load_multipole_helpers(mace_root: PathLike):
    """Import the existing, convention-tested multipole implementation."""
    root = Path(mace_root).expanduser().resolve()
    # Accept either the MACE source checkout itself or its parent directory.
    # The latter is convenient for layouts such as ``mace_charge/mace-main``.
    candidates = (root, root / "mace-main")
    for candidate in candidates:
        if candidate.joinpath(
            "scripts", "predict_dimer_multipole_electrostatics.py"
        ).is_file():
            root = candidate
            break
    single_script = root / "scripts" / "predict_dimer_multipole_electrostatics.py"
    if not single_script.is_file():
        raise FileNotFoundError(
            "The MACE source directory must contain scripts/"
            "predict_dimer_multipole_electrostatics.py: "
            f"checked {candidates[0]} and {candidates[1]}"
        )
    root_text = str(root)
    # Always put the requested MACE checkout first. Importing through the
    # generic package name ``scripts`` is intentionally avoided because many
    # projects contain a different top-level package with that same name.
    if root_text in sys.path:
        sys.path.remove(root_text)
    sys.path.insert(0, root_text)
    module_name = "_todmace_external_multipole_electrostatics"
    spec = importlib.util.spec_from_file_location(module_name, single_script)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot construct an import specification for {single_script}")
    single = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = single
    with redirect_stdout(io.StringIO()):
        spec.loader.exec_module(single)

    def enforce_charge(charges: np.ndarray, total_charge: float) -> np.ndarray:
        result = np.asarray(charges, dtype=float).copy()
        result -= (result.sum() - float(total_charge)) / len(result)
        return result

    def make_quadrupoles_traceless(quadrupoles: np.ndarray) -> np.ndarray:
        result = np.asarray(quadrupoles, dtype=float).copy()
        trace_third = (result[:, 0] + result[:, 3] + result[:, 5]) / 3.0
        result[:, 0] -= trace_third
        result[:, 3] -= trace_third
        result[:, 5] -= trace_third
        return result

    return SimpleNamespace(
        load_calculator=single.load_calculator,
        predict_monomer=single.predict_monomer,
        evaluate_dimer=single.evaluate_dimer,
        parse_monomer_charges=single.parse_monomer_charges,
        enforce_charge=enforce_charge,
        make_quadrupoles_traceless=make_quadrupoles_traceless,
    )


def _qcel_to_ase(molecule: object, monomer_charges: Optional[Sequence[float]]) -> Atoms:
    """Convert a two-fragment QCElemental Molecule (stored in bohr) to ASE."""
    required = ("symbols", "geometry", "fragments")
    if not all(hasattr(molecule, field) for field in required):
        raise TypeError(
            "Input must be an ASE Atoms object or a QCElemental Molecule with "
            "symbols, geometry, and fragments"
        )
    fragments = getattr(molecule, "fragments")
    if fragments is None or len(fragments) != 2:
        raise ValueError("The QCElemental Molecule must contain exactly two fragments")
    symbols = [str(symbol) for symbol in molecule.symbols]
    positions = np.asarray(molecule.geometry, dtype=float).reshape(-1, 3)
    positions = positions * BOHR_TO_ANGSTROM
    if len(symbols) != len(positions):
        raise ValueError("QCElemental symbols and geometry have different lengths")

    mol_ids = np.full(len(symbols), -1, dtype=np.int64)
    for fragment_id, indices in enumerate(fragments):
        mol_ids[np.asarray(indices, dtype=int)] = fragment_id
    if np.any(mol_ids < 0):
        raise ValueError("QCElemental fragments do not cover every atom")

    if monomer_charges is None:
        monomer_charges = getattr(molecule, "fragment_charges", None)
    if monomer_charges is None or len(monomer_charges) != 2:
        raise ValueError(
            "Two monomer charges are required; set fragment charges in the "
            "QCElemental molecule or pass monomer_charges=(q_A, q_B)"
        )

    atoms = Atoms(symbols=symbols, positions=positions)
    atoms.arrays["mol_ids"] = mol_ids
    atoms.info["charge"] = np.asarray(monomer_charges, dtype=float)
    return atoms


def dimer_from_data(
    data: str,
    monomer_charges: Optional[Sequence[float]] = None,
    required_monomer_states: Optional[Sequence[Sequence[int]]] = None,
) -> Atoms:
    """Parse a two-fragment coordinate block without QCElemental.

    Each fragment may start with ``charge multiplicity`` and the two fragments
    must be separated by a line containing at least two hyphens. Coordinates
    are interpreted as angstrom unless the final line is ``units bohr``.
    Multiplicities are parsed for input compatibility but are not used by the
    present energy models.
    """
    if not isinstance(data, str) or not data.strip():
        raise ValueError("The dimer coordinate block is empty")

    units = "angstrom"
    retained_lines = []
    for raw_line in data.strip().splitlines():
        line = raw_line.strip()
        unit_match = re.fullmatch(r"units\s+(angstrom|ang|bohr|au)", line, re.I)
        if unit_match:
            units = unit_match.group(1).lower()
        else:
            retained_lines.append(raw_line)
    cleaned = "\n".join(retained_lines)
    fragments = re.split(r"(?m)^\s*-{2,}\s*$", cleaned)
    if len(fragments) != 2:
        raise ValueError(
            "The coordinate block must contain exactly two fragments separated "
            "by a line such as '--'"
        )

    symbols = []
    positions = []
    mol_ids = []
    parsed_charges = []
    parsed_multiplicities = []
    for fragment_id, fragment in enumerate(fragments):
        lines = [line.strip() for line in fragment.splitlines() if line.strip()]
        if not lines:
            raise ValueError(f"Fragment {fragment_id + 1} is empty")
        header = lines[0].split()
        has_header = (
            len(header) == 2
            and re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", header[0])
            and re.fullmatch(r"\d+", header[1])
        )
        if has_header:
            charge_value = float(header[0])
            if not charge_value.is_integer():
                raise ValueError(
                    f"Fragment {fragment_id + 1}: charge must be an integer, "
                    f"received {header[0]!r}"
                )
            parsed_charges.append(int(charge_value))
            parsed_multiplicities.append(int(header[1]))
            atom_lines = lines[1:]
        else:
            atom_lines = lines
        if not atom_lines:
            raise ValueError(f"Fragment {fragment_id + 1} contains no atoms")
        for line in atom_lines:
            fields = line.split()
            if len(fields) != 4:
                raise ValueError(
                    f"Invalid coordinate line in fragment {fragment_id + 1}: {line!r}"
                )
            symbols.append(fields[0])
            try:
                positions.append([float(value) for value in fields[1:4]])
            except ValueError as exc:
                raise ValueError(f"Invalid Cartesian coordinates: {line!r}") from exc
            mol_ids.append(fragment_id)

    if monomer_charges is None:
        if len(parsed_charges) != 2:
            raise ValueError(
                "Include a `charge multiplicity` header for each fragment or "
                "pass monomer_charges=(q_A, q_B)"
            )
        monomer_charges = parsed_charges
    charges = np.asarray(monomer_charges, dtype=float).reshape(-1)
    if (
        charges.size != 2
        or not np.all(np.isfinite(charges))
        or not np.all(charges == np.rint(charges))
    ):
        raise ValueError("monomer_charges must contain two finite integer values")

    if len(parsed_multiplicities) != 2:
        raise ValueError(
            "A `charge multiplicity` header is required for both fragments so "
            "that electronic-state consistency can be checked"
        )
    multiplicities = np.asarray(parsed_multiplicities, dtype=np.int64)
    if np.any(multiplicities < 1):
        raise ValueError("Spin multiplicities must be positive integers")

    positions_array = np.asarray(positions, dtype=float)
    if units in {"bohr", "au"}:
        positions_array *= BOHR_TO_ANGSTROM
    atoms = Atoms(symbols=symbols, positions=positions_array)
    atoms.arrays["mol_ids"] = np.asarray(mol_ids, dtype=np.int64)
    atoms.info["charge"] = charges
    atoms.info["multiplicity"] = multiplicities

    # A system with an even number of electrons must have an odd multiplicity;
    # a system with an odd number of electrons must have an even multiplicity.
    # This is a necessary electronic-state consistency check, although geometry
    # alone cannot determine the chemically correct formal charge.
    labels = atoms.arrays["mol_ids"]
    for fragment_id, (charge, multiplicity) in enumerate(
        zip(charges.astype(int), multiplicities), start=1
    ):
        mask = labels == (fragment_id - 1)
        nuclear_charge = int(np.sum(atoms.numbers[mask]))
        electron_count = nuclear_charge - int(charge)
        if electron_count < 1:
            raise ValueError(
                f"Fragment {fragment_id}: charge {charge:+d} gives the invalid "
                f"electron count {electron_count}"
            )
        if multiplicity > electron_count + 1:
            raise ValueError(
                f"Fragment {fragment_id}: multiplicity {multiplicity} exceeds "
                f"the maximum allowed by {electron_count} electrons"
            )
        if electron_count % 2 == multiplicity % 2:
            expected_parity = "odd" if electron_count % 2 == 0 else "even"
            raise ValueError(
                f"Fragment {fragment_id}: charge={charge:+d} gives "
                f"{electron_count} electrons, which requires an {expected_parity} "
                f"spin multiplicity; received multiplicity={multiplicity}"
            )

    if required_monomer_states is not None:
        required = np.asarray(required_monomer_states, dtype=int)
        if required.shape != (2, 2):
            raise ValueError(
                "required_monomer_states must have the form "
                "((charge_A, multiplicity_A), (charge_B, multiplicity_B))"
            )
        supplied = np.column_stack((charges.astype(int), multiplicities))
        if not np.array_equal(supplied, required):
            raise ValueError(
                "Supplied monomer states do not match the required states: "
                f"supplied={supplied.tolist()}, required={required.tolist()}"
            )
    return atoms


def _prepare_dimer(
    dimer: object,
    monomer_charges: Optional[Sequence[float]],
    required_monomer_states: Optional[Sequence[Sequence[int]]],
    mol_ids_key: str,
    charge_key: str,
    parse_charges,
) -> Tuple[Atoms, np.ndarray, np.ndarray]:
    if isinstance(dimer, str):
        atoms = dimer_from_data(
            dimer,
            monomer_charges,
            required_monomer_states=required_monomer_states,
        )
        if mol_ids_key != "mol_ids":
            atoms.arrays[mol_ids_key] = atoms.arrays.pop("mol_ids")
        if charge_key != "charge":
            atoms.info[charge_key] = atoms.info.pop("charge")
        monomer_ids = np.unique(np.asarray(atoms.arrays[mol_ids_key]).reshape(-1))
        monomer_charges = parse_charges(atoms.info[charge_key], 2)
    elif isinstance(dimer, Atoms):
        atoms = dimer.copy()
        if mol_ids_key not in atoms.arrays:
            raise KeyError(f"ASE dimer is missing its per-atom {mol_ids_key!r} array")
        monomer_ids = np.unique(np.asarray(atoms.arrays[mol_ids_key]).reshape(-1))
        if monomer_ids.size != 2:
            raise ValueError(f"Expected exactly two monomer IDs, found {monomer_ids.tolist()}")
        if monomer_charges is None:
            if charge_key not in atoms.info:
                raise KeyError(
                    f"ASE dimer has no {charge_key!r}; pass monomer_charges=(q_A, q_B)"
                )
            monomer_charges = parse_charges(atoms.info[charge_key], 2)
        else:
            monomer_charges = np.asarray(monomer_charges, dtype=float)
            atoms.info[charge_key] = monomer_charges
    else:
        atoms = _qcel_to_ase(dimer, monomer_charges)
        if mol_ids_key != "mol_ids":
            atoms.arrays[mol_ids_key] = atoms.arrays.pop("mol_ids")
        if charge_key != "charge":
            atoms.info[charge_key] = atoms.info.pop("charge")
        monomer_ids = np.unique(np.asarray(atoms.arrays[mol_ids_key]).reshape(-1))
        monomer_charges = parse_charges(atoms.info[charge_key], 2)

    charges = np.asarray(monomer_charges, dtype=float).reshape(-1)
    if charges.size != 2 or not np.all(np.isfinite(charges)):
        raise ValueError("monomer_charges must contain two finite values")
    return atoms, monomer_ids, charges


def _d3_energy(numbers: np.ndarray, positions_angstrom: np.ndarray, method: str) -> float:
    try:
        from dftd3.interface import DispersionModel, RationalDampingParam
    except ImportError as exc:
        raise ImportError(
            "D3(BJ) evaluation requires dftd3-python. Install it in the inference "
            "environment, for example with `conda install -c conda-forge dftd3-python`."
        ) from exc

    positions_bohr = np.ascontiguousarray(
        np.asarray(positions_angstrom, dtype=float) * ANGSTROM_TO_BOHR_D3
    )
    numbers = np.ascontiguousarray(np.asarray(numbers, dtype=np.int32))
    model = DispersionModel(numbers, positions_bohr)
    method_key = method.strip().lower().replace("_", "-")
    method_aliases = {
        "b3lyp-d3bj": "b3lyp",
        "b3lyp-d3(bj)": "b3lyp",
        "b3lyp-d3-bj": "b3lyp",
    }
    # RationalDampingParam already selects Becke--Johnson rational damping;
    # the underlying parameter database therefore expects the bare DFA name.
    parameter = RationalDampingParam(method=method_aliases.get(method_key, method))
    try:
        result = model.get_dispersion(parameter, grad=False)
    except TypeError:
        try:
            result = model.get_dispersion(parameter, False)
        except TypeError:
            result = model.get_dispersion(parameter, np.zeros_like(positions_bohr))
    if hasattr(result, "energy"):
        energy_hartree = result.energy
    elif isinstance(result, Mapping):
        energy_hartree = result["energy"]
    elif isinstance(result, (tuple, list, np.ndarray)):
        energy_hartree = result[0]
    else:
        energy_hartree = result
    return float(np.asarray(energy_hartree).reshape(-1)[0]) * HARTREE_TO_KCAL_MOL


def _d3_interaction(dimer: Atoms, mol_ids: np.ndarray, method: str) -> float:
    labels = np.asarray(dimer.arrays["mol_ids"]).reshape(-1)
    mask_a = labels == mol_ids[0]
    mask_b = labels == mol_ids[1]
    numbers = dimer.numbers
    positions = dimer.positions
    return (
        _d3_energy(numbers, positions, method)
        - _d3_energy(numbers[mask_a], positions[mask_a], method)
        - _d3_energy(numbers[mask_b], positions[mask_b], method)
    )


class _TODMACEInteractionPredictor:
    """Predict component-resolved DM-EDA or SAPT0 energies for one dimer."""

    def __init__(
        self,
        models: Union[ModelPaths, SAPT0ModelPaths],
        *,
        method: str = "DM-EDA",
        mace_root: PathLike = TODMACE_REPO.parent / "mace_charge",
        device: str = "auto",
        d3_method: str = "b3lyp-d3bj",
        multipole_weights: Optional[Sequence[float]] = None,
        es_weights: Optional[Sequence[float]] = None,
        exrep_weights: Optional[Sequence[float]] = None,
        pol_weights: Optional[Sequence[float]] = None,
        corr_weights: Optional[Sequence[float]] = None,
        mol_ids_key: str = "mol_ids",
        charge_key: str = "charge",
        atomic_charge_key: str = "pred_mbis_charge",
        batch_size: int = 1,
        num_workers: int = 0,
        cpu_threads: Optional[int] = None,
        cache_models: bool = True,
    ) -> None:
        self.method = method.strip().upper().replace("_", "-")
        if self.method not in {"DM-EDA", "SAPT0"}:
            raise ValueError("method must be 'DM-EDA' or 'SAPT0'")
        if self.method == "SAPT0":
            if not isinstance(models, SAPT0ModelPaths):
                raise TypeError("SAPT0 requires SAPT0ModelPaths")
            models = ModelPaths(
                multipole=models.multipole,
                es_residual=models.elst_residual,
                exrep=models.exch,
                pol=models.ind,
                corr_minus_disp=models.disp_residual,
            )
        elif not isinstance(models, ModelPaths):
            raise TypeError("DM-EDA requires ModelPaths")

        self.device = _resolve_device(device)
        self.cpu_threads = None if cpu_threads is None else int(cpu_threads)
        if self.cpu_threads is not None and self.cpu_threads < 1:
            raise ValueError("cpu_threads must be a positive integer")
        if self.device.type == "cpu" and self.cpu_threads is not None:
            # PyTorch uses these intra-op threads for CPU model operations.
            torch.set_num_threads(self.cpu_threads)
        self.cache_models = bool(cache_models)
        self._tod_model_cache: Dict[Path, torch.nn.Module] = {}
        self._multipole_calculator_cache: Dict[Path, object] = {}
        self.d3_method = d3_method
        self.mol_ids_key = mol_ids_key
        self.charge_key = charge_key
        self.atomic_charge_key = atomic_charge_key
        self.batch_size = int(batch_size)
        self.num_workers = int(num_workers)
        if self.batch_size < 1 or self.num_workers < 0:
            raise ValueError("batch_size must be positive and num_workers non-negative")

        electrostatic_label = (
            "ELE-residual" if self.method == "DM-EDA" else "ELST-residual"
        )
        exrep_label = "EXREP" if self.method == "DM-EDA" else "EXCH"
        pol_label = "POL" if self.method == "DM-EDA" else "IND"
        corr_label = "CORR-DISP" if self.method == "DM-EDA" else "DISP-residual"
        self.paths = ModelPaths(
            multipole=_expand_model_paths(models.multipole, "multipole"),
            es_residual=_expand_model_paths(models.es_residual, electrostatic_label),
            exrep=_expand_model_paths(models.exrep, exrep_label),
            pol=_expand_model_paths(models.pol, pol_label),
            corr_minus_disp=_expand_model_paths(models.corr_minus_disp, corr_label),
        )
        self.weights = {
            "multipole": _normalised_weights(len(self.paths.multipole), multipole_weights),
            "ES_residual": _normalised_weights(len(self.paths.es_residual), es_weights),
            "EXREP": _normalised_weights(len(self.paths.exrep), exrep_weights),
            "POL": _normalised_weights(len(self.paths.pol), pol_weights),
            "CORR-DISP": _normalised_weights(len(self.paths.corr_minus_disp), corr_weights),
        }
        self.mp = _load_multipole_helpers(mace_root)
        if self.method == "DM-EDA":
            self._tod_components = (
                ComponentModel("POL", self.paths.pol, "POL", "pred_POL_todmace"),
                ComponentModel("EXREP", self.paths.exrep, "EXREP", "pred_EXREP_todmace"),
                ComponentModel("ES_residual", self.paths.es_residual, "ES_CP", "pred_ES_residual"),
                ComponentModel(
                    "CORR-DISP",
                    self.paths.corr_minus_disp,
                    "CORR",
                    "pred_CORR_minus_DISP",
                ),
            )
        else:
            self._tod_components = (
                ComponentModel(
                    "ELST residual", self.paths.es_residual, "ELST_CP", "pred_ELST_residual"
                ),
                ComponentModel("EXCH", self.paths.exrep, "EXCH", "pred_EXCH"),
                ComponentModel("IND", self.paths.pol, "IND", "pred_IND"),
                ComponentModel(
                    "DISP residual",
                    self.paths.corr_minus_disp,
                    "DISP",
                    "pred_DISP_residual",
                ),
            )
        validate_model_set(
            self._tod_components,
            model_cache=self._tod_model_cache if self.cache_models else None,
        )

    def _predict_atomic_multipoles(
        self,
        dimer: Atoms,
        monomer_ids: np.ndarray,
        monomer_charges: np.ndarray,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, float], Dict[str, float]]:
        member_charge = []
        member_dipole = []
        member_quad = []
        member_terms = []

        for path in self.paths.multipole:
            calculator = (
                self._multipole_calculator_cache.get(path)
                if self.cache_models
                else None
            )
            if calculator is None:
                with redirect_stdout(io.StringIO()), _map_nested_torchscript_loads(self.device):
                    calculator = self.mp.load_calculator(path, str(self.device))
                if self.cache_models:
                    self._multipole_calculator_cache[path] = calculator
            charges = np.empty(len(dimer), dtype=float)
            dipoles = np.empty((len(dimer), 3), dtype=float)
            quadrupoles = np.empty((len(dimer), 6), dtype=float)
            monomers = []
            multipoles = []
            labels = np.asarray(dimer.arrays[self.mol_ids_key]).reshape(-1)
            for monomer_id, total_charge in zip(monomer_ids, monomer_charges):
                mask = labels == monomer_id
                monomer = dimer[mask]
                charge, dipole, quadrupole = self.mp.predict_monomer(
                    monomer, total_charge, calculator
                )
                charges[mask] = charge
                dipoles[mask] = dipole
                quadrupoles[mask] = quadrupole
                monomers.append(monomer)
                multipoles.append(
                    np.concatenate([charge[:, None], dipole, quadrupole], axis=1)
                )
            terms, _ = self.mp.evaluate_dimer(
                monomers[0], multipoles[0], monomers[1], multipoles[1], False
            )
            member_charge.append(charges)
            member_dipole.append(dipoles)
            member_quad.append(quadrupoles)
            member_terms.append([terms[name] for name in (*MTP_TERMS, "total")])
            if not self.cache_models:
                del calculator
                gc.collect()
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()

        weights = self.weights["multipole"]
        charge, charge_std = _weighted_mean_std(np.stack(member_charge), weights)
        dipole, dipole_std = _weighted_mean_std(np.stack(member_dipole), weights)
        quadrupole, quadrupole_std = _weighted_mean_std(np.stack(member_quad), weights)
        quadrupole = self.mp.make_quadrupoles_traceless(quadrupole)

        labels = np.asarray(dimer.arrays[self.mol_ids_key]).reshape(-1)
        for monomer_id, total_charge in zip(monomer_ids, monomer_charges):
            mask = labels == monomer_id
            charge[mask] = self.mp.enforce_charge(charge[mask], total_charge)

        monomers = []
        multipoles = []
        for monomer_id in monomer_ids:
            mask = labels == monomer_id
            monomers.append(dimer[mask])
            multipoles.append(
                np.concatenate(
                    [charge[mask, None], dipole[mask], quadrupole[mask]], axis=1
                )
            )
        mtp_terms, _ = self.mp.evaluate_dimer(
            monomers[0], multipoles[0], monomers[1], multipoles[1], False
        )
        _, term_std = _weighted_mean_std(np.asarray(member_terms), weights)
        mtp_uncertainty = {
            name: float(value)
            for name, value in zip((*MTP_TERMS, "total"), term_std)
        }
        atomic = {"charge": charge, "dipole": dipole, "quadrupole": quadrupole}
        atomic_std = {
            "charge": charge_std,
            "dipole": dipole_std,
            "quadrupole": quadrupole_std,
        }
        return atomic, atomic_std, mtp_terms, mtp_uncertainty

    def _predict_tod_component(self, label: str, paths: Sequence[Path], dimer: Atoms) -> Tuple[float, float]:
        member_values = []
        arguments = SimpleNamespace(
            atomic_charge_key=self.atomic_charge_key,
            monomer_charge_key=self.charge_key,
            mol_ids_key=self.mol_ids_key,
        )
        for path in paths:
            model = self._tod_model_cache.get(path) if self.cache_models else None
            if model is None:
                with redirect_stdout(io.StringIO()), _map_nested_torchscript_loads(self.device):
                    model = torch.load(path, map_location=self.device, weights_only=False)
            if not isinstance(model, torch.nn.Module):
                raise TypeError(f"TOD-MACE file does not contain a torch module: {path}")
            model = model.to(self.device)
            model.eval()
            try:
                torch.set_default_dtype(next(model.parameters()).dtype)
            except StopIteration:
                pass
            graphs = None
            try:
                graphs = build_graphs([dimer], arguments, model)
                values = predict_graphs(
                    model,
                    graphs,
                    self.device,
                    batch_size=self.batch_size,
                    num_workers=self.num_workers,
                )
                member_values.append(float(values[0]))
            finally:
                if graphs is not None:
                    del graphs
                if self.cache_models:
                    # Keep cached weights on CPU so GPU memory only holds one
                    # component model at a time.
                    if self.device.type == "cuda":
                        model.to("cpu")
                        torch.cuda.empty_cache()
                else:
                    del model
                    gc.collect()
                    if self.device.type == "cuda":
                        torch.cuda.empty_cache()
        mean, std = _weighted_mean_std(
            np.asarray(member_values, dtype=float), self.weights[label]
        )
        return float(mean), float(std)

    def predict(
        self,
        dimer: object,
        *,
        monomer_charges: Optional[Sequence[float]] = None,
        required_monomer_states: Optional[Sequence[Sequence[int]]] = None,
        print_atomic_multipoles: bool = False,
        print_multipole_terms: bool = False,
        print_multipole_uncertainty: bool = False,
        multipole_terms: Sequence[str] = MTP_TERMS,
        return_atomic_multipoles: bool = False,
        return_uncertainty: bool = False,
        return_details: bool = False,
    ) -> Union[
        Dict[str, object],
        Tuple[Dict[str, object], Dict[str, object]],
    ]:
        """Return method-specific component energies and their total.

        DM-EDA returns ELE, EXREP, POL, CORR, and Total. SAPT0 returns ELST,
        EXCH, IND, DISP, and Total, with DISP assembled from D3(BJ) and its
        learned residual. ``multipole_terms`` may select any subset of qq,
        qmu, qQ, mumu, muQ, and QQ. ``return_uncertainty=True`` additionally
        returns ensemble population standard deviations. ``return_details``
        adds the MTP, residual, and D3 contributions used in assembly.
        """
        unknown = sorted(set(multipole_terms) - set(MTP_TERMS))
        if unknown:
            raise ValueError(f"Unknown multipole terms: {unknown}; choose from {MTP_TERMS}")
        atoms, monomer_ids, charges = _prepare_dimer(
            dimer,
            monomer_charges,
            required_monomer_states,
            self.mol_ids_key,
            self.charge_key,
            self.mp.parse_monomer_charges,
        )
        if self.mol_ids_key != "mol_ids":
            atoms.arrays["mol_ids"] = np.asarray(atoms.arrays[self.mol_ids_key])

        atomic, atomic_std, mtp, mtp_std = self._predict_atomic_multipoles(
            atoms, monomer_ids, charges
        )
        atoms.arrays[self.atomic_charge_key] = atomic["charge"]
        if self.method == "SAPT0":
            return self._predict_sapt0(
                atoms,
                monomer_ids,
                mtp,
                mtp_std,
                atomic,
                atomic_std,
                multipole_terms=multipole_terms,
                print_atomic_multipoles=print_atomic_multipoles,
                print_multipole_terms=print_multipole_terms,
                print_multipole_uncertainty=print_multipole_uncertainty,
                return_atomic_multipoles=return_atomic_multipoles,
                return_uncertainty=return_uncertainty,
                return_details=return_details,
            )

        es_residual, es_residual_std = self._predict_tod_component(
            "ES_residual", self.paths.es_residual, atoms
        )
        exrep, exrep_std = self._predict_tod_component("EXREP", self.paths.exrep, atoms)
        pol, pol_std = self._predict_tod_component("POL", self.paths.pol, atoms)
        corr_minus_disp, corr_minus_disp_std = self._predict_tod_component(
            "CORR-DISP", self.paths.corr_minus_disp, atoms
        )
        disp = _d3_interaction(atoms, monomer_ids, self.d3_method)

        elst = float(mtp["total"] + es_residual)
        corr = float(corr_minus_disp + disp)
        total = float(elst + exrep + pol + corr)
        elst_std = math.hypot(mtp_std["total"], es_residual_std)
        total_std = math.sqrt(
            elst_std**2 + exrep_std**2 + pol_std**2 + corr_minus_disp_std**2
        )

        prediction: Dict[str, object] = {
            "ELE": elst,
            "EXREP": exrep,
            "POL": pol,
            "CORR": corr,
            "Total": total,
        }
        uncertainty: Dict[str, object] = {
            "ELE": elst_std,
            "EXREP": exrep_std,
            "POL": pol_std,
            "CORR": corr_minus_disp_std,
            "Total": total_std,
        }
        if return_details:
            prediction.update(
                {
                    "ELE_MTP": float(mtp["total"]),
                    "ELE_residual": es_residual,
                    "DISP": disp,
                    "CORR-DISP": corr_minus_disp,
                    "multipole_terms": {
                        name: float(mtp[name]) for name in multipole_terms
                    },
                    "energy_units": "kcal/mol",
                }
            )
            uncertainty.update(
                {
                    "ELE_MTP": float(mtp_std["total"]),
                    "ELE_residual": es_residual_std,
                    "DISP": 0.0,
                    "CORR-DISP": corr_minus_disp_std,
                    "multipole_terms": {
                        name: float(mtp_std[name]) for name in multipole_terms
                    },
                    "definition": (
                        "population standard deviation; total uses "
                        "independent-component RSS"
                    ),
                }
            )
        if return_atomic_multipoles:
            atomic_result = dict(atomic)
            atomic_result["symbols"] = tuple(atoms.get_chemical_symbols())
            prediction["atomic_multipoles"] = atomic_result
            if return_uncertainty:
                uncertainty["atomic_multipoles"] = atomic_std

        if print_atomic_multipoles:
            self._print_atomic_multipoles(atoms, atomic, atomic_std)
        if print_multipole_terms:
            self._print_multipole_terms(
                mtp,
                mtp_std,
                multipole_terms,
                show_uncertainty=print_multipole_uncertainty,
            )
        if return_uncertainty:
            return prediction, uncertainty
        return prediction

    def _predict_sapt0(
        self,
        atoms: Atoms,
        monomer_ids: np.ndarray,
        mtp: Mapping[str, float],
        mtp_std: Mapping[str, float],
        atomic: Mapping[str, np.ndarray],
        atomic_std: Mapping[str, np.ndarray],
        *,
        multipole_terms: Sequence[str],
        print_atomic_multipoles: bool,
        print_multipole_terms: bool,
        print_multipole_uncertainty: bool,
        return_atomic_multipoles: bool,
        return_uncertainty: bool,
        return_details: bool,
    ) -> Union[Dict[str, object], Tuple[Dict[str, object], Dict[str, object]]]:
        """Predict SAPT0 components using multipoles and D3(BJ) correction."""
        elst_residual, elst_residual_std = self._predict_tod_component(
            "ES_residual", self.paths.es_residual, atoms
        )
        exch, exch_std = self._predict_tod_component("EXREP", self.paths.exrep, atoms)
        ind, ind_std = self._predict_tod_component("POL", self.paths.pol, atoms)
        disp_residual, disp_residual_std = self._predict_tod_component(
            "CORR-DISP", self.paths.corr_minus_disp, atoms
        )
        disp_d3 = _d3_interaction(atoms, monomer_ids, self.d3_method)

        elst = float(mtp["total"] + elst_residual)
        disp = float(disp_d3 + disp_residual)
        total = float(elst + exch + ind + disp)
        elst_std = math.hypot(mtp_std["total"], elst_residual_std)
        total_std = math.sqrt(
            elst_std**2 + exch_std**2 + ind_std**2 + disp_residual_std**2
        )
        prediction: Dict[str, object] = {
            "ELST": elst,
            "EXCH": exch,
            "IND": ind,
            "DISP": disp,
            "Total": total,
        }
        uncertainty: Dict[str, object] = {
            "ELST": elst_std,
            "EXCH": exch_std,
            "IND": ind_std,
            "DISP": disp_residual_std,
            "Total": total_std,
        }
        if return_details:
            prediction.update(
                {
                    "ELST_MTP": float(mtp["total"]),
                    "ELST_residual": elst_residual,
                    "DISP_D3": disp_d3,
                    "DISP_residual": disp_residual,
                    "multipole_terms": {
                        name: float(mtp[name]) for name in multipole_terms
                    },
                    "energy_units": "kcal/mol",
                }
            )
            uncertainty.update(
                {
                    "ELST_MTP": float(mtp_std["total"]),
                    "ELST_residual": elst_residual_std,
                    "DISP_D3": 0.0,
                    "DISP_residual": disp_residual_std,
                    "multipole_terms": {
                        name: float(mtp_std[name]) for name in multipole_terms
                    },
                    "definition": (
                        "population standard deviation; total uses "
                        "independent-component RSS"
                    ),
                }
            )
        if return_atomic_multipoles:
            atomic_result = dict(atomic)
            atomic_result["symbols"] = tuple(atoms.get_chemical_symbols())
            prediction["atomic_multipoles"] = atomic_result
            if return_uncertainty:
                uncertainty["atomic_multipoles"] = atomic_std
        if print_atomic_multipoles:
            self._print_atomic_multipoles(atoms, atomic, atomic_std)
        if print_multipole_terms:
            self._print_multipole_terms(
                mtp,
                mtp_std,
                multipole_terms,
                show_uncertainty=print_multipole_uncertainty,
            )
        if return_uncertainty:
            return prediction, uncertainty
        return prediction

    @staticmethod
    def _print_atomic_multipoles(
        atoms: Atoms,
        atomic: Mapping[str, np.ndarray],
        atomic_std: Mapping[str, np.ndarray],
    ) -> None:
        print("\nAtomic multipoles (atomic units; ensemble mean)")
        print(
            " idx el      q          mux         muy         muz         "
            "Qxx         Qxy         Qxz         Qyy         Qyz         Qzz"
        )
        for index, symbol in enumerate(atoms.get_chemical_symbols()):
            values = np.concatenate(
                ([atomic["charge"][index]], atomic["dipole"][index], atomic["quadrupole"][index])
            )
            print(f"{index:4d} {symbol:<2s} " + " ".join(f"{value:11.6f}" for value in values))

    @staticmethod
    def _print_multipole_terms(
        terms: Mapping[str, float],
        term_std: Mapping[str, float],
        selected: Iterable[str],
        *,
        show_uncertainty: bool,
    ) -> None:
        print("\nMultipolar electrostatic terms (kcal/mol)")
        for name in selected:
            if show_uncertainty:
                print(f"  {name:>4s}: {terms[name]: .8f} ± {term_std[name]:.8f}")
            else:
                print(f"  {name:>4s}: {terms[name]: .8f}")
        if show_uncertainty:
            print(f"  {'MTP':>4s}: {terms['total']: .8f} ± {term_std['total']:.8f}")
        else:
            print(f"  {'MTP':>4s}: {terms['total']: .8f}")



# Portable model configuration, anchored to this module rather than the shell CWD.
PROJECT_ROOT = TODMACE_REPO.parent
TODMACE_MODEL_DIR = TODMACE_REPO / "tod_DMEDA_models"
SAPT0_MODEL_DIR = TODMACE_REPO / "tod_sapt0_models"
MACE_MULTIPOLE_ROOT = PROJECT_ROOT / "mace_charge"
MACE_MULTIPOLE_MODEL_DIR = (
    MACE_MULTIPOLE_ROOT / "atom_models" / "b3lyp_def2_tzvp_model"
)
SAPT0_MULTIPOLE_MODEL_DIR = (
    MACE_MULTIPOLE_ROOT / "atom_models" / "hf_cc_pvdz_model"
)


def _ensemble(directory: Path, prefix: str) -> Tuple[Path, ...]:
    """Return the three ensemble members named PREFIX_1.model to _3.model."""
    return tuple(directory / f"{prefix}_{index}.model" for index in range(1, 4))


MODELS = ModelPaths(
    multipole=_ensemble(MACE_MULTIPOLE_MODEL_DIR, "tzvp"),
    es_residual=_ensemble(TODMACE_MODEL_DIR, "ELE"),
    exrep=_ensemble(TODMACE_MODEL_DIR, "EXREP"),
    pol=_ensemble(TODMACE_MODEL_DIR, "POL"),
    corr_minus_disp=_ensemble(TODMACE_MODEL_DIR, "CORR"),
)
SAPT0_MODELS = SAPT0ModelPaths(
    multipole=_ensemble(SAPT0_MULTIPOLE_MODEL_DIR, "ccd"),
    elst_residual=_ensemble(SAPT0_MODEL_DIR, "ELST"),
    exch=_ensemble(SAPT0_MODEL_DIR, "EXCH"),
    ind=_ensemble(SAPT0_MODEL_DIR, "IND"),
    disp_residual=_ensemble(SAPT0_MODEL_DIR, "DISP"),
)


_DEFAULT_PREDICTORS: Dict[
    Tuple[str, str, Optional[int], bool], _TODMACEInteractionPredictor
] = {}


def TODMACEInteractionPredictor(
    dimer: object,
    method: str = "DM-EDA",
    *,
    print_atomic_multipoles: bool = False,
    print_multipole_terms: bool = False,
    device: str = "auto",
    cpu_threads: Optional[int] = None,
    cache_models: bool = True,
) -> Tuple[
    Dict[str, object],
    Dict[str, object],
    Dict[str, np.ndarray],
    Dict[str, float],
]:
    """Return energies, uncertainties, atomic multipoles, and MTP terms.

    Both methods return four values: component energies, energy uncertainties,
    per-atom charge/dipole/quadrupole arrays, and multipolar electrostatic terms
    (qq, qmu, qQ, mumu, muQ, QQ, and MTP total). The formatted atomic and MTP
    tables are silent by default; pass the corresponding ``print_*`` flag to
    display either table. ``device`` accepts ``"auto"``, ``"cpu"``, or
    ``"cuda"``. On CPU, ``cpu_threads`` sets PyTorch's intra-op thread count;
    small dimers may not benefit from many threads. ``cache_models=True``
    retains loaded models for reuse in this process and uses more memory;
    set it to ``False`` when memory is limited.
    """
    method_key = method.strip().upper().replace("_", "-")
    if method_key not in {"DM-EDA", "SAPT0"}:
        raise ValueError("method must be 'DM-EDA' or 'SAPT0'")
    predictor_key = (
        method_key,
        str(device),
        None if cpu_threads is None else int(cpu_threads),
        bool(cache_models),
    )
    if predictor_key not in _DEFAULT_PREDICTORS:
        models = MODELS if method_key == "DM-EDA" else SAPT0_MODELS
        _DEFAULT_PREDICTORS[predictor_key] = _TODMACEInteractionPredictor(
            models,
            method=method_key,
            mace_root=MACE_MULTIPOLE_ROOT,
            device=device,
            d3_method="b3lyp-d3bj",
            cpu_threads=cpu_threads,
            cache_models=cache_models,
        )

    full_prediction, full_uncertainty = _DEFAULT_PREDICTORS[predictor_key].predict(
        dimer,
        print_atomic_multipoles=print_atomic_multipoles,
        print_multipole_terms=print_multipole_terms,
        return_uncertainty=True,
        return_atomic_multipoles=True,
        return_details=True,
    )
    component_keys = (
        ("ELE", "EXREP", "POL", "CORR", "Total")
        if method_key == "DM-EDA"
        else ("ELST", "EXCH", "IND", "DISP", "Total")
    )
    prediction = {key: full_prediction[key] for key in component_keys}
    uncertainty = {key: full_uncertainty[key] for key in component_keys}
    atomic_data = full_prediction["atomic_multipoles"]
    atomic_values = {
        key: atomic_data[key] for key in ("charge", "dipole", "quadrupole")
    }
    atomic_multipoles = AtomicMultipoleResult(atomic_values, atomic_data["symbols"])
    mtp_total_key = "ELE_MTP" if method_key == "DM-EDA" else "ELST_MTP"
    mtp_values = dict(full_prediction["multipole_terms"])
    mtp_values["MTP"] = float(full_prediction[mtp_total_key])
    multipolar_electrostatic = MultipolarElectrostaticResult(mtp_values)
    return prediction, uncertainty, atomic_multipoles, multipolar_electrostatic
