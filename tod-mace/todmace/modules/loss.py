###########################################################################################
# Implementation of different loss functions
# Modified for Pure Interaction Energy (EDA) Prediction
# ALL FORCES, STRESS, AND VIRIALS COMPLETELY REMOVED
###########################################################################################

from typing import Optional

import torch
import torch.distributed as dist

from todmace.tools import TensorDict
from todmace.tools.torch_geometric import Batch

# ------------------------------------------------------------------------------
# Helper function for loss reduction that handles DDP correction
# ------------------------------------------------------------------------------
def is_ddp_enabled():
    return dist.is_initialized() and dist.get_world_size() > 1

def reduce_loss(raw_loss: torch.Tensor, ddp: Optional[bool] = None) -> torch.Tensor:
    ddp = is_ddp_enabled() if ddp is None else ddp
    if ddp and dist.is_initialized():
        world_size = dist.get_world_size()
        n_local = raw_loss.numel()
        loss_sum = raw_loss.sum()
        total_samples = torch.tensor(
            n_local, device=raw_loss.device, dtype=raw_loss.dtype
        )
        dist.all_reduce(total_samples, op=dist.ReduceOp.SUM)
        return loss_sum * world_size / total_samples
    return raw_loss.mean()

# ------------------------------------------------------------------------------
# Energy Loss Functions (These are the only ones we keep active)
# ------------------------------------------------------------------------------

def mean_squared_error_energy(
    ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
) -> torch.Tensor:
    raw_loss = torch.square(ref["energy"] - pred["energy"])
    return reduce_loss(raw_loss, ddp)

def weighted_mean_squared_error_energy(
    ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
) -> torch.Tensor:
    num_atoms = ref.ptr[1:] - ref.ptr[:-1]
    raw_loss = (
        ref.weight
        * ref.energy_weight
        * torch.square((ref["energy"] - pred["energy"]) / num_atoms)
    )
    return reduce_loss(raw_loss, ddp)

def weighted_mean_absolute_error_energy(
    ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
) -> torch.Tensor:
    num_atoms = ref.ptr[1:] - ref.ptr[:-1]
    raw_loss = (
        ref.weight
        * ref.energy_weight
        * torch.abs((ref["energy"] - pred["energy"]) / num_atoms)
    )
    return reduce_loss(raw_loss, ddp)

# ------------------------------------------------------------------------------
# Dipole & Polarizability Loss Functions (Kept for safety, forces not involved)
# ------------------------------------------------------------------------------

def weighted_mean_squared_error_dipole(
    ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
) -> torch.Tensor:
    num_atoms = (ref.ptr[1:] - ref.ptr[:-1]).unsqueeze(-1)
    raw_loss = torch.square((ref["dipole"] - pred["dipole"]) / num_atoms)
    return reduce_loss(raw_loss, ddp)

def weighted_mean_squared_error_polarizability(
    ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
) -> torch.Tensor:
    num_atoms = (ref.ptr[1:] - ref.ptr[:-1]).view(-1, 1, 1)
    raw_loss = torch.square(
        (ref["polarizability"].view(-1, 3, 3) - pred["polarizability"]) / num_atoms
    )
    return reduce_loss(raw_loss, ddp)

# ------------------------------------------------------------------------------
# Loss Modules Combining Multiple Quantities (MODIFIED FOR PURE ENERGY)
# ------------------------------------------------------------------------------

class WeightedEnergyForcesLoss(torch.nn.Module):
    def __init__(self, energy_weight=1.0, forces_weight=1.0) -> None:
        super().__init__()
        self.register_buffer(
            "energy_weight", torch.tensor(energy_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "forces_weight", torch.tensor(0.0, dtype=torch.get_default_dtype()),
        )

    def forward(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> torch.Tensor:
        loss_energy = weighted_mean_squared_error_energy(ref, pred, ddp)

        return self.energy_weight * loss_energy

    def __repr__(self):
        return f"{self.__class__.__name__}(energy_weight={self.energy_weight:.3f}, forces_weight=0.0)"


class WeightedForcesLoss(torch.nn.Module):
    def __init__(self, forces_weight=1.0) -> None:
        super().__init__()
        self.register_buffer(
            "forces_weight", torch.tensor(0.0, dtype=torch.get_default_dtype()),
        )

    def forward(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> torch.Tensor:

        return torch.tensor(0.0, device=ref["energy"].device, requires_grad=True)


class WeightedEnergyForcesStressLoss(torch.nn.Module):
    def __init__(self, energy_weight=1.0, forces_weight=1.0, stress_weight=1.0) -> None:
        super().__init__()
        self.register_buffer("energy_weight", torch.tensor(energy_weight, dtype=torch.get_default_dtype()))
        self.register_buffer("forces_weight", torch.tensor(0.0, dtype=torch.get_default_dtype()))
        self.register_buffer("stress_weight", torch.tensor(0.0, dtype=torch.get_default_dtype()))

    def forward(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> torch.Tensor:
        loss_energy = weighted_mean_squared_error_energy(ref, pred, ddp)
        return self.energy_weight * loss_energy


class WeightedHuberEnergyForcesStressLoss(torch.nn.Module):
    def __init__(
            self, energy_weight=1.0, forces_weight=1.0, stress_weight=1.0, huber_delta=2.0
    ) -> None:
        super().__init__()
        self.huber_delta = huber_delta
        self.register_buffer("energy_weight", torch.tensor(energy_weight, dtype=torch.get_default_dtype()))
        self.register_buffer("forces_weight", torch.tensor(0.0, dtype=torch.get_default_dtype()))
        self.register_buffer("stress_weight", torch.tensor(0.0, dtype=torch.get_default_dtype()))

    def forward(
            self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> torch.Tensor:

        if ddp:
            loss_energy = torch.nn.functional.huber_loss(
                ref["energy"], pred["energy"], reduction="none", delta=self.huber_delta,
            )
            loss_energy = reduce_loss(loss_energy, ddp)
        else:
            loss_energy = torch.nn.functional.huber_loss(
                ref["energy"], pred["energy"], reduction="mean", delta=self.huber_delta,
            )
        return self.energy_weight * loss_energy


class UniversalLoss(torch.nn.Module):
    def __init__(
        self, energy_weight=1.0, forces_weight=1.0, stress_weight=1.0, huber_delta=0.01
    ) -> None:
        super().__init__()
        self.huber_delta = huber_delta
        self.register_buffer("energy_weight", torch.tensor(energy_weight, dtype=torch.get_default_dtype()))
        self.register_buffer("forces_weight", torch.tensor(0.0, dtype=torch.get_default_dtype()))
        self.register_buffer("stress_weight", torch.tensor(0.0, dtype=torch.get_default_dtype()))

    def forward(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> torch.Tensor:
        num_atoms = ref.ptr[1:] - ref.ptr[:-1]
        configs_energy_weight = ref.energy_weight
        if ddp:
            loss_energy = torch.nn.functional.huber_loss(
                configs_energy_weight * ref["energy"] / num_atoms,
                configs_energy_weight * pred["energy"] / num_atoms,
                reduction="none", delta=self.huber_delta,
            )
            loss_energy = reduce_loss(loss_energy, ddp)
        else:
            loss_energy = torch.nn.functional.huber_loss(
                configs_energy_weight * ref["energy"] / num_atoms,
                configs_energy_weight * pred["energy"] / num_atoms,
                reduction="mean", delta=self.huber_delta,
            )
        return self.energy_weight * loss_energy


class WeightedEnergyForcesVirialsLoss(torch.nn.Module):
    def __init__(
        self, energy_weight=1.0, forces_weight=1.0, virials_weight=1.0
    ) -> None:
        super().__init__()
        self.register_buffer("energy_weight", torch.tensor(energy_weight, dtype=torch.get_default_dtype()))
        self.register_buffer("forces_weight", torch.tensor(0.0, dtype=torch.get_default_dtype()))
        self.register_buffer("virials_weight", torch.tensor(0.0, dtype=torch.get_default_dtype()))

    def forward(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> torch.Tensor:
        loss_energy = weighted_mean_squared_error_energy(ref, pred, ddp)
        return self.energy_weight * loss_energy


class DipoleSingleLoss(torch.nn.Module):
    def __init__(self, dipole_weight=1.0) -> None:
        super().__init__()
        self.register_buffer("dipole_weight", torch.tensor(dipole_weight, dtype=torch.get_default_dtype()))

    def forward(self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None) -> torch.Tensor:
        loss = weighted_mean_squared_error_dipole(ref, pred, ddp) * 100.0
        return self.dipole_weight * loss


class DipolePolarLoss(torch.nn.Module):
    def __init__(self, dipole_weight=1.0, polarizability_weight=1.0) -> None:
        super().__init__()
        self.register_buffer("dipole_weight", torch.tensor(dipole_weight, dtype=torch.get_default_dtype()))
        self.register_buffer("polarizability_weight", torch.tensor(polarizability_weight, dtype=torch.get_default_dtype()))

    def forward(self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None) -> torch.Tensor:
        loss_dipole = weighted_mean_squared_error_dipole(ref, pred, ddp)
        loss_polarizability = weighted_mean_squared_error_polarizability(ref, pred, ddp)
        return self.dipole_weight * loss_dipole + self.polarizability_weight * loss_polarizability


class WeightedEnergyForcesDipoleLoss(torch.nn.Module):
    def __init__(self, energy_weight=1.0, forces_weight=1.0, dipole_weight=1.0) -> None:
        super().__init__()
        self.register_buffer("energy_weight", torch.tensor(energy_weight, dtype=torch.get_default_dtype()))
        self.register_buffer("forces_weight", torch.tensor(0.0, dtype=torch.get_default_dtype()))
        self.register_buffer("dipole_weight", torch.tensor(dipole_weight, dtype=torch.get_default_dtype()))

    def forward(self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None) -> torch.Tensor:
        loss_energy = weighted_mean_squared_error_energy(ref, pred, ddp)
        loss_dipole = weighted_mean_squared_error_dipole(ref, pred, ddp) * 100.0
        return self.energy_weight * loss_energy + self.dipole_weight * loss_dipole


class WeightedEnergyForcesL1L2Loss(torch.nn.Module):
    def __init__(self, energy_weight=1.0, forces_weight=1.0) -> None:
        super().__init__()
        self.register_buffer("energy_weight", torch.tensor(energy_weight, dtype=torch.get_default_dtype()))
        self.register_buffer("forces_weight", torch.tensor(0.0, dtype=torch.get_default_dtype()))

    def forward(self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None) -> torch.Tensor:
        loss_energy = weighted_mean_absolute_error_energy(ref, pred, ddp)
        return self.energy_weight * loss_energy