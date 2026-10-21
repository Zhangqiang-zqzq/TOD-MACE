import torch
from e3nn import io, o3

# Allow this safe built-in under the PyTorch 2.6+ serialization policy.
torch.serialization.add_safe_globals([slice])


def enforce_charge_conservation(
    charges: torch.Tensor,
    total_charge: torch.Tensor,
    batch: torch.Tensor,
) -> torch.Tensor:
    """Project atomic charges so every graph has the requested net charge.

    This is the PyTorch equivalent of the correction used by AP-Net:
    q_i <- q_i - (sum_j(q_j) - Q) / N.
    """
    original_shape = charges.shape
    flat_charges = charges.reshape(-1)
    graph_charge = total_charge.to(
        device=charges.device, dtype=charges.dtype
    ).reshape(-1)
    graph_index = batch.to(device=charges.device, dtype=torch.long)

    if flat_charges.numel() != graph_index.numel():
        raise ValueError("charges and batch must contain the same number of atoms")

    num_graphs = graph_charge.numel()
    predicted_total = torch.zeros(
        num_graphs, device=charges.device, dtype=charges.dtype
    )
    predicted_total.scatter_add_(0, graph_index, flat_charges)

    atoms_per_graph = torch.zeros_like(predicted_total)
    atoms_per_graph.scatter_add_(0, graph_index, torch.ones_like(flat_charges))
    correction = (predicted_total - graph_charge) / atoms_per_graph
    return (flat_charges - correction[graph_index]).reshape(original_shape)


def make_traceless_quadrupole(quad_6d: torch.Tensor) -> torch.Tensor:
    """Remove the trace from [xx, xy, xz, yy, yz, zz] quadrupoles."""
    if quad_6d.ndim < 1 or quad_6d.shape[-1] != 6:
        raise ValueError(
            "quadrupoles must use [..., 6] ordering [xx, xy, xz, yy, yz, zz]"
        )

    result = quad_6d.clone()
    trace_third = (
        quad_6d[..., 0] + quad_6d[..., 3] + quad_6d[..., 5]
    ) / 3.0
    result[..., 0] = result[..., 0] - trace_third
    result[..., 3] = result[..., 3] - trace_third
    result[..., 5] = result[..., 5] - trace_third
    return result


class MultipoleConverter:
    def __init__(self, device="cpu", dtype=torch.float32):
        self.device = device
        self.dtype = dtype
        # A symmetric rank-2 tensor (ij=ji) maps to 1x0e + 1x2e (6 components).
        self.ct_quad = io.CartesianTensor("ij=ji")

    def cartesian_6d_to_3x3(self, quad_6d: torch.Tensor) -> torch.Tensor:
        """
        Convert [xx, xy, xz, yy, yz, zz] components to a symmetric 3x3 matrix.
        """
        xx, xy, xz, yy, yz, zz = quad_6d.unbind(-1)
        mat = torch.stack([
            torch.stack([xx, xy, xz], dim=-1),
            torch.stack([xy, yy, yz], dim=-1),
            torch.stack([xz, yz, zz], dim=-1)
        ], dim=-2)
        return mat

    def cartesian_3x3_to_6d(self, mat: torch.Tensor) -> torch.Tensor:
        """
        Convert a symmetric 3x3 matrix to [xx, xy, xz, yy, yz, zz].
        """
        return torch.stack([
            mat[..., 0, 0], mat[..., 0, 1], mat[..., 0, 2],
            mat[..., 1, 1], mat[..., 1, 2], mat[..., 2, 2]
        ], dim=-1)

    def to_spherical_irreps(self, charge: torch.Tensor, dipole: torch.Tensor, quad_6d: torch.Tensor) -> torch.Tensor:
        """
        Combine charge (1), dipole (3), and quadrupole (6) into the
        MACE target 2x0e + 1x1o + 1x2e (10 dimensions).
        """
        # Convert the quadrupole to 1x0e + 1x2e (6 dimensions).
        quad_3x3 = self.cartesian_6d_to_3x3(quad_6d)
        quad_spherical = self.ct_quad.from_cartesian(quad_3x3)  # trace (0e) and traceless (2e)

        # Combine [charge(0e), Q trace(0e), dipole(1o), traceless Q(2e)].
        q_0e = charge.view(-1, 1)
        quad_0e = quad_spherical[..., :1]
        dipole_1o = dipole.view(-1, 3)
        quad_2e = quad_spherical[..., 1:]

        return torch.cat([q_0e, quad_0e, dipole_1o, quad_2e], dim=-1)

    def from_spherical_irreps(self, pred_10d: torch.Tensor):
        """
        Convert the model's 10 spherical outputs back to Cartesian quantities.
        """
        q_pred = pred_10d[..., 0:1]
        quad_spherical = torch.cat([pred_10d[..., 1:2], pred_10d[..., 5:10]], dim=-1)
        dipole_pred = pred_10d[..., 2:5]

        # Convert the quadrupole back to [xx, xy, xz, yy, yz, zz].
        quad_3x3_pred = self.ct_quad.to_cartesian(quad_spherical)
        quad_6d_pred = self.cartesian_3x3_to_6d(quad_3x3_pred)

        return q_pred, dipole_pred, quad_6d_pred
