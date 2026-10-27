from argparse import Namespace
import pytest
import torch
import numpy as np
from ase import Atoms
from ase.io import write

from mace import data
from mace.data import KeySpecification, update_keyspec_from_kwargs
from mace.tools import build_default_arg_parser
from mace.tools.scripts_utils import LRScheduler


def test_atomic_multipole_cli_names_and_keys():
    parser = build_default_arg_parser()
    args = parser.parse_args(
        [
            "--name",
            "test_multipoles",
            "--model",
            "Atomic_Charge_Multipoles_MACE",
            "--error_table",
            "Charge and Multipole",
            "--charge_key",
            "charge",
            "--dipole_key",
            "dipole",
            "--quadrupole_key",
            "quadrupole",
        ]
    )

    keyspec = update_keyspec_from_kwargs(KeySpecification(), vars(args))

    assert keyspec.arrays_keys["mbis_charge"] == "charge"
    assert keyspec.arrays_keys["mbis_dipole"] == "dipole"
    assert keyspec.arrays_keys["mbis_quadrupole"] == "quadrupole"


def test_reserved_extxyz_charge_and_dipole_fields_are_loaded_as_atomic_labels(
    tmp_path,
):
    parser = build_default_arg_parser()
    args = parser.parse_args(
        [
            "--name",
            "test_multipoles",
            "--charge_key",
            "charge",
            "--dipole_key",
            "dipole",
            "--quadrupole_key",
            "quadrupole",
        ]
    )
    keyspec = update_keyspec_from_kwargs(KeySpecification(), vars(args))
    xyz_path = tmp_path / "reserved_names.xyz"
    xyz_path.write_text(
        "2\n"
        "Properties=species:S:1:pos:R:3:charge:R:1:dipole:R:3:"
        "quadrupole:R:6 total_charge=0 pbc=\"F F F\"\n"
        "H 0 0 0 -0.1 0 0 0 0 0 0 0 0 0\n"
        "H 0 0 0.7 0.1 0 0 0 0 0 0 0 0 0\n",
        encoding="utf-8",
    )

    _, configs = data.load_from_xyz(
        file_path=str(xyz_path),
        key_specification=keyspec,
    )

    assert configs[0].properties["mbis_charge"].shape[1:] == (1,)
    assert configs[0].properties["mbis_dipole"].shape[1:] == (3,)
    assert configs[0].properties["mbis_quadrupole"].shape[1:] == (6,)


def test_arbitrary_external_multipole_key_names_are_mapped_to_internal_fields(
    tmp_path,
):
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.7]])
    atoms.info["total_charge"] = 0.0
    atoms.arrays["hirshfeld_charge"] = np.array([[-0.1], [0.1]])
    atoms.arrays["atomic_mu"] = np.zeros((2, 3))
    atoms.arrays["atomic_quad"] = np.zeros((2, 6))
    xyz_path = tmp_path / "custom_labels.xyz"
    write(xyz_path, atoms, format="extxyz")

    parser = build_default_arg_parser()
    args = parser.parse_args(
        [
            "--name",
            "custom_keys",
            "--charge_key",
            "hirshfeld_charge",
            "--dipole_key",
            "atomic_mu",
            "--quadrupole_key",
            "atomic_quad",
        ]
    )
    keyspec = update_keyspec_from_kwargs(KeySpecification(), vars(args))
    _, configs = data.load_from_xyz(
        file_path=str(xyz_path),
        key_specification=keyspec,
    )

    assert configs[0].properties["mbis_charge"].shape == (2, 1)
    assert configs[0].properties["mbis_dipole"].shape == (2, 3)
    assert configs[0].properties["mbis_quadrupole"].shape == (2, 6)


def test_cosine_scheduler_with_warmup_and_explicit_t_max():
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.AdamW([parameter], lr=5e-4, weight_decay=1e-4)
    args = Namespace(
        scheduler="cosine",
        optimizer="adamw",
        warmup_epochs=2,
        t_max=4,
        max_num_epochs=6,
        lr_scheduler_gamma=0.9,
        lr_factor=0.8,
        scheduler_patience=5,
    )

    scheduler = LRScheduler(optimizer, args)
    initial_lr = optimizer.param_groups[0]["lr"]
    optimizer.step()
    scheduler.step()
    warmup_lr = optimizer.param_groups[0]["lr"]
    optimizer.step()
    scheduler.step()
    peak_lr = optimizer.param_groups[0]["lr"]
    optimizer.step()
    scheduler.step()
    annealed_lr = optimizer.param_groups[0]["lr"]

    assert initial_lr == pytest.approx(5e-6)
    assert warmup_lr > initial_lr
    assert peak_lr == pytest.approx(5e-4)
    assert annealed_lr < peak_lr
