import torch

from mace.tools.multipole_utils import (
    enforce_charge_conservation,
    make_traceless_quadrupole,
)


def test_enforce_charge_conservation_for_batched_molecules():
    charges = torch.tensor([[0.2], [0.3], [-0.4], [0.1], [0.2]])
    batch = torch.tensor([0, 0, 1, 1, 1])
    total_charge = torch.tensor([1.0, -1.0])

    corrected = enforce_charge_conservation(charges, total_charge, batch)

    assert corrected.shape == charges.shape
    assert torch.allclose(corrected[:2].sum(), total_charge[0])
    assert torch.allclose(corrected[2:].sum(), total_charge[1])
    # AP-Net distributes one constant correction over all atoms in a molecule.
    assert torch.allclose(
        corrected[:2] - charges[:2],
        torch.full((2, 1), 0.25),
    )


def test_make_traceless_quadrupole_preserves_off_diagonal_components():
    quadrupoles = torch.tensor(
        [
            [3.0, 0.2, 0.3, 6.0, 0.4, 9.0],
            [1.0, -0.2, 0.5, 1.0, 0.7, 1.0],
        ]
    )

    traceless = make_traceless_quadrupole(quadrupoles)

    assert torch.allclose(
        traceless[:, 0] + traceless[:, 3] + traceless[:, 5],
        torch.zeros(2),
    )
    assert torch.allclose(traceless[:, [1, 2, 4]], quadrupoles[:, [1, 2, 4]])
