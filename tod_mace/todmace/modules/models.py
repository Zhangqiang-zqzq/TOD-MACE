###########################################################################################
# Implementation of TODMACE models and other models based E(3)-Equivariant MPNNs
# Modified for Pure Interaction Energy (EDA) Prediction
###########################################################################################

from typing import Any, Callable, Dict, List, Optional, Type, Union

import numpy as np
import torch
from e3nn import o3
from e3nn.util.jit import compile_mode
from todmace.modules.embeddings import GenericJointEmbedding
from todmace.modules.radial import ZBLBasis
from todmace.tools.scatter import scatter_mean, scatter_sum
from todmace.tools.torch_tools import get_change_of_basis, spherical_to_cartesian
from .blocks import (
    AtomicEnergiesBlock,
    EquivariantProductBasisBlock,
    InteractionBlock,
    LinearDipolePolarReadoutBlock,
    LinearDipoleReadoutBlock,
    LinearNodeEmbeddingBlock,
    LinearReadoutBlock,
    NonLinearDipolePolarReadoutBlock,
    NonLinearDipoleReadoutBlock,
    NonLinearReadoutBlock,
    RadialEmbeddingBlock,
)
from .utils import (
    compute_fixed_charge_dipole,
    compute_fixed_charge_dipole_polar,
    get_edge_vectors_and_lengths,
    prepare_graph,
)
from .radial import BesselBasis, PhysicsInformedExponentialBasis, PolynomialCutoff


def normalize_inter_types(value: object) -> str:
    """Canonicalize current and legacy intermolecular basis labels."""
    normalized = str(value).strip()
    if normalized.upper() in {"BAEB", "PIEB"}:
        return "BAEB"
    if normalized.lower() == "bessel":
        return "Bessel"
    return normalized


@compile_mode("script")
class TODMACE(torch.nn.Module):
    def __init__(
            self,
            r_max: float,
            num_bessel: int,
            num_polynomial_cutoff: int,
            max_ell: int,
            interaction_cls: Type[InteractionBlock],
            interaction_cls_first: Type[InteractionBlock],
            num_interactions: int,
            num_elements: int,
            hidden_irreps: o3.Irreps,
            MLP_irreps: o3.Irreps,
            atomic_energies: Optional[np.ndarray],
            avg_num_neighbors: float,
            atomic_numbers: List[int],
            correlation: Union[int, List[int]],
            gate: Optional[Callable],
            pair_repulsion: bool = False,
            apply_cutoff: bool = True,
            use_reduced_cg: bool = True,
            use_so3: bool = False,
            use_agnostic_product: bool = False,
            use_last_readout_only: bool = False,
            use_embedding_readout: bool = False,
            distance_transform: str = "None",
            edge_irreps: Optional[o3.Irreps] = None,
            use_edge_irreps_first: bool = False,
            radial_MLP: Optional[List[int]] = None,
            radial_type: Optional[str] = "bessel",
            heads: Optional[List[str]] = None,
            cueq_config: Optional[Dict[str, Any]] = None,
            embedding_specs: Optional[Dict[str, Any]] = None,
            oeq_config: Optional[Dict[str, Any]] = None,
            lammps_mliap: Optional[bool] = False,
            readout_cls: Optional[Type[NonLinearReadoutBlock]] = NonLinearReadoutBlock,
            keep_last_layer_irreps: bool = False,
            r_max_intra: float = 5.0,
            r_max_inter: float = 8.0,
            inter_types: str = "BAEB",
            interaction_type: Optional[str] = None,
            use_monomer_charge: bool = False,
            use_atomic_charge: bool = False,
            topology_decoupling: bool = True,
    ):
        super().__init__()
        self.r_max_intra = r_max_intra
        self.r_max_inter = r_max_inter
        # This is deliberately a plain attribute rather than a parameter or
        # buffer, so enabling the ablation does not alter the state_dict.  In
        # forward(), missing values from older pickled models default to True.
        self.topology_decoupling = topology_decoupling
        inter_types = normalize_inter_types(inter_types)
        if inter_types not in ("BAEB", "Bessel"):
            raise ValueError(
                "inter_types must be either 'BAEB' or 'Bessel', "
                f"got {inter_types!r}."
            )
        self.inter_types = inter_types
        self.interaction_type = interaction_type
        if use_monomer_charge and use_atomic_charge:
            raise ValueError(
                "--use_monomer_charge and --use_atomic_charge cannot both be YES."
            )
        self.use_monomer_charge = use_monomer_charge
        self.use_atomic_charge = use_atomic_charge
        self.use_charge = use_monomer_charge or use_atomic_charge
        if num_interactions != 2:
            raise ValueError(
                "TODMACE requires exactly two interaction layers: "
                "one intramolecular layer and one intermolecular layer."
            )

        self.register_buffer(
            "atomic_numbers", torch.tensor(atomic_numbers, dtype=torch.int64)
        )
        self.register_buffer(
            "r_max", torch.tensor(r_max, dtype=torch.get_default_dtype())
        )
        self.register_buffer(
            "num_interactions", torch.tensor(num_interactions, dtype=torch.int64)
        )
        self.register_buffer(
            "todmace_architecture_version",
            torch.tensor(3, dtype=torch.int64),
        )
        if heads is None:
            heads = ["Default"]
        self.heads = heads
        if isinstance(correlation, int):
            correlation = [correlation] * num_interactions
        self.lammps_mliap = lammps_mliap
        self.apply_cutoff = apply_cutoff
        self.edge_irreps = edge_irreps
        self.use_reduced_cg = use_reduced_cg
        self.use_agnostic_product = use_agnostic_product
        self.use_so3 = use_so3
        self.use_last_readout_only = use_last_readout_only
        self.use_edge_irreps_first = use_edge_irreps_first

        # Embedding
        node_attr_irreps = o3.Irreps([(num_elements, (0, 1))])
        node_feats_irreps = o3.Irreps([(hidden_irreps.count(o3.Irrep(0, 1)), (0, 1))])
        self.node_embedding = LinearNodeEmbeddingBlock(
            irreps_in=node_attr_irreps,
            irreps_out=node_feats_irreps,
            atomic_numbers=atomic_numbers,
            use_monomer_charge=self.use_monomer_charge,
            use_atomic_charge=self.use_atomic_charge,
        )
        embedding_size = node_feats_irreps.count(o3.Irrep(0, 1))
        if embedding_specs is not None:
            self.embedding_specs = embedding_specs
            self.joint_embedding = GenericJointEmbedding(
                base_dim=embedding_size,
                embedding_specs=embedding_specs,
                out_dim=embedding_size,
            )
            if use_embedding_readout:
                self.embedding_readout = LinearReadoutBlock(
                    node_feats_irreps,
                    o3.Irreps(f"{len(heads)}x0e"),
                    cueq_config,
                    oeq_config,
                )

        self.radial_embedding = RadialEmbeddingBlock(
            r_max=r_max,
            num_bessel=num_bessel,
            num_polynomial_cutoff=num_polynomial_cutoff,
            radial_type=radial_type,
            distance_transform=distance_transform,
            apply_cutoff=apply_cutoff,
        )
        self.intra_cutoff = PolynomialCutoff(
            r_max=r_max_intra, p=num_polynomial_cutoff
        )
        self.inter_cutoff = PolynomialCutoff(
            r_max=r_max_inter, p=num_polynomial_cutoff
        )
        edge_feats_irreps = o3.Irreps(f"{self.radial_embedding.out_dim}x0e")
        if pair_repulsion:
            self.pair_repulsion_fn = ZBLBasis(p=num_polynomial_cutoff)
            self.pair_repulsion = True

        if not use_so3:
            sh_irreps = o3.Irreps.spherical_harmonics(max_ell)
        else:
            sh_irreps = o3.Irreps.spherical_harmonics(max_ell, p=1)
        num_features = hidden_irreps.count(o3.Irrep(0, 1))

        def generate_irreps(l):
            str_irrep = "+".join([f"1x{i}e+1x{i}o" for i in range(l + 1)])
            return o3.Irreps(str_irrep)

        sh_irreps_inter = sh_irreps
        if hidden_irreps.count(o3.Irrep(0, -1)) > 0:
            sh_irreps_inter = generate_irreps(max_ell)
        interaction_irreps = (sh_irreps_inter * num_features).sort()[0].simplify()
        interaction_irreps_first = (sh_irreps * num_features).sort()[0].simplify()

        self.spherical_harmonics = o3.SphericalHarmonics(
            sh_irreps, normalize=True, normalization="component"
        )
        if radial_MLP is None:
            radial_MLP = [64, 64, 64]

        # Interactions and readout
        if num_interactions == 1:
            hidden_irreps_out = str(hidden_irreps[0])
        else:
            hidden_irreps_out = hidden_irreps
        edge_irreps_first = None
        if use_edge_irreps_first and edge_irreps is not None:
            edge_irreps_first = o3.Irreps(f"{edge_irreps.count(o3.Irrep(0, 1))}x0e")

        inter = interaction_cls_first(
            node_attrs_irreps=node_attr_irreps,
            node_feats_irreps=node_feats_irreps,
            edge_attrs_irreps=sh_irreps,
            edge_feats_irreps=edge_feats_irreps,
            target_irreps=interaction_irreps_first,
            hidden_irreps=hidden_irreps_out,
            edge_irreps=edge_irreps_first,
            avg_num_neighbors=avg_num_neighbors,
            radial_MLP=radial_MLP,
            cueq_config=cueq_config,
            oeq_config=oeq_config,
        )
        inter.radial_basis = BesselBasis(r_max=self.r_max_intra, num_basis=num_bessel)
        self.interactions = torch.nn.ModuleList([inter])

        use_sc_first = False
        if "Residual" in str(interaction_cls_first):
            use_sc_first = True

        node_feats_irreps_out = inter.target_irreps
        prod = EquivariantProductBasisBlock(
            node_feats_irreps=node_feats_irreps_out,
            target_irreps=hidden_irreps_out,
            correlation=correlation[0],
            num_elements=num_elements,
            use_sc=use_sc_first,
            cueq_config=cueq_config,
            oeq_config=oeq_config,
            use_reduced_cg=use_reduced_cg,
            use_agnostic_product=use_agnostic_product,
        )
        self.products = torch.nn.ModuleList([prod])

        # Feature-aware projection layer
        self.monomer_bypass = o3.Linear(
            irreps_in=node_feats_irreps,
            irreps_out=o3.Irreps(hidden_irreps_out)
        )
        self.readouts = torch.nn.ModuleList()
        if not use_last_readout_only:
            self.readouts.append(
                LinearReadoutBlock(
                    hidden_irreps_out,
                    o3.Irreps(f"{len(heads)}x0e"),
                    cueq_config,
                    oeq_config,
                )
            )

        for i in range(num_interactions - 1):
            if i == num_interactions - 2 and not keep_last_layer_irreps:
                hidden_irreps_out = str(hidden_irreps[0])
            else:
                hidden_irreps_out = hidden_irreps

            if i == 0:
                if self.inter_types == "BAEB":
                    radial_basis_fn = PhysicsInformedExponentialBasis(
                        r_max=self.r_max_inter,
                        num_basis=num_bessel,
                        atomic_numbers=atomic_numbers,
                        interaction_type=self.interaction_type,
                    )
                else:
                    radial_basis_fn = BesselBasis(
                        r_max=self.r_max_inter,
                        num_basis=num_bessel,
                    )
            else:
                radial_basis_fn = BesselBasis(
                    r_max=self.r_max_intra,
                    num_basis=num_bessel
                )

            inter = interaction_cls(
                node_attrs_irreps=node_attr_irreps,
                node_feats_irreps=hidden_irreps,
                edge_attrs_irreps=sh_irreps,
                edge_feats_irreps=edge_feats_irreps,
                target_irreps=interaction_irreps,
                hidden_irreps=hidden_irreps_out,
                avg_num_neighbors=avg_num_neighbors,
                edge_irreps=edge_irreps,
                radial_MLP=radial_MLP,
                cueq_config=cueq_config,
                oeq_config=oeq_config,
            )
            inter.radial_basis = radial_basis_fn

            self.interactions.append(inter)
            prod = EquivariantProductBasisBlock(
                node_feats_irreps=interaction_irreps,
                target_irreps=hidden_irreps_out,
                correlation=correlation[i + 1],
                num_elements=num_elements,
                use_sc=True,
                cueq_config=cueq_config,
                oeq_config=oeq_config,
                use_reduced_cg=use_reduced_cg,
                use_agnostic_product=use_agnostic_product,
            )
            self.products.append(prod)
            if i == num_interactions - 2:
                self.readouts.append(
                    readout_cls(
                        hidden_irreps_out,
                        (len(heads) * MLP_irreps).simplify(),
                        gate,
                        o3.Irreps(f"{len(heads)}x0e"),
                        len(heads),
                        cueq_config,
                        oeq_config,
                    )
                )
            elif not use_last_readout_only:
                self.readouts.append(
                    LinearReadoutBlock(
                        hidden_irreps,
                        o3.Irreps(f"{len(heads)}x0e"),
                        cueq_config,
                        oeq_config,
                    )
                )

    def forward(
            self,
            data: Dict[str, torch.Tensor],
            training: bool = False,
            lammps_mliap: bool = False,
            **kwargs,
    ) -> Dict[str, Optional[torch.Tensor]]:

        ctx = prepare_graph(
            data,
            compute_virials=False,
            compute_stress=False,
            compute_displacement=False,
            lammps_mliap=lammps_mliap,
        )
        is_lammps = ctx.is_lammps
        num_atoms_arange = ctx.num_atoms_arange.to(torch.int64)
        num_graphs = ctx.num_graphs
        vectors = ctx.vectors
        lengths = ctx.lengths
        node_heads = ctx.node_heads.to(torch.int64)
        interaction_kwargs = ctx.interaction_kwargs
        lammps_natoms = interaction_kwargs.lammps_natoms
        lammps_class = interaction_kwargs.lammps_class

        # Embeddings charge
        if getattr(self, "use_atomic_charge", False):
            if "atomic_charge" not in data:
                raise ValueError(
                    "This model requires per-atom charges, but 'atomic_charge' "
                    "is missing from the batch."
                )
            node_feats = self.node_embedding(
                data["node_attrs"], node_charges=data["atomic_charge"]
            )
        elif getattr(self, "use_monomer_charge", self.use_charge):
            if "monomer_charge" not in data:
                raise ValueError(
                    "This model requires monomer charges, but 'monomer_charge' "
                    "is missing from the batch."
                )
            node_feats = self.node_embedding(
                data["node_attrs"], node_charges=data["monomer_charge"]
            )
        else:
            node_feats = self.node_embedding(data["node_attrs"])

        edge_attrs = self.spherical_harmonics(vectors)

        if hasattr(self, "joint_embedding"):
            embedding_features: Dict[str, torch.Tensor] = {}
            for name, _ in self.embedding_specs.items():
                embedding_features[name] = data[name]
            node_feats += self.joint_embedding(
                data["batch"],
                embedding_features,
            )

        # Preserve original features (carrying charge and elemental information)
        initial_node_feats = node_feats

        # Molecular Masking
        sender, receiver = data["edge_index"]
        mol_ids = data.get("mol_ids", None)
        # Models saved before this option was introduced represent the
        # original, topology-decoupled TOD-MACE architecture.
        topology_decoupling = getattr(self, "topology_decoupling", True)
        if topology_decoupling and mol_ids is None:
            raise ValueError(
                "TODMACE requires per-atom 'mol_ids' to separate intra- and "
                "intermolecular edges."
            )
        is_single_atom = torch.zeros(
            node_feats.shape[0], dtype=torch.bool, device=node_feats.device
        )
        intra_mask = torch.ones_like(lengths.view(-1), dtype=torch.bool)
        inter_mask = torch.ones_like(lengths.view(-1), dtype=torch.bool)

        if topology_decoupling:
            flat_mol_ids = mol_ids.view(-1).to(torch.int64)
            intra_mask = flat_mol_ids[sender] == flat_mol_ids[receiver]
            inter_mask = ~intra_mask

            # Make monomer IDs unique across graphs without a device sync.
            monomer_stride = flat_mol_ids.max() + 1
            global_mol_ids = (
                data["batch"].to(torch.int64) * monomer_stride + flat_mol_ids
            )
            monomer_counts = torch.bincount(global_mol_ids)
            is_single_atom = monomer_counts[global_mol_ids] == 1

        node_feats_concat: List[torch.Tensor] = []

        # Message Passing
        for i, (interaction, product) in enumerate(
                zip(self.interactions, self.products)
        ):
            layer_cutoff = self.r_max_intra if i == 0 else self.r_max_inter
            cutoff_mask = lengths.view(-1) <= layer_cutoff
            if topology_decoupling:
                topology_mask = intra_mask if i == 0 else inter_mask
                mask = topology_mask & cutoff_mask
            else:
                # Matched no-topology ablation: retain the same two layers,
                # radial bases and cutoffs, but expose both layers to all edges.
                mask = cutoff_mask

            curr_edge_index = data["edge_index"][:, mask]
            curr_edge_attrs = edge_attrs[mask]
            curr_lengths = lengths[mask]

            # Each topology uses its own radial basis and cutoff. The
            # physics-informed inter basis already includes its cutoff.
            if i == 0:
                if hasattr(self, "intra_cutoff"):
                    curr_edge_feats = interaction.radial_basis(curr_lengths)
                    if self.apply_cutoff:
                        curr_edge_feats = (
                            curr_edge_feats * self.intra_cutoff(curr_lengths)
                        )
                else:
                    # Preserve the numerical behavior of checkpoints trained
                    # before the layer-specific intra basis was introduced.
                    curr_edge_feats, _ = self.radial_embedding(
                        curr_lengths,
                        data["node_attrs"],
                        curr_edge_index,
                        self.atomic_numbers,
                    )
            else:
                inter_types = getattr(self, "inter_types", "BAEB")
                if inter_types == "BAEB" or inter_types == "PIEB":
                    curr_sender = curr_edge_index[0]
                    curr_receiver = curr_edge_index[1]
                    species_j = data["node_attrs"][curr_sender].argmax(dim=-1)
                    species_i = data["node_attrs"][curr_receiver].argmax(dim=-1)
                    curr_edge_feats = interaction.radial_basis(
                        curr_lengths, species_i, species_j
                    )
                else:
                    curr_edge_feats = interaction.radial_basis(curr_lengths)
                    if self.apply_cutoff:
                        curr_edge_feats = (
                            curr_edge_feats * self.inter_cutoff(curr_lengths)
                        )

            node_attrs_slice = data["node_attrs"]
            if is_lammps and i > 0:
                node_attrs_slice = node_attrs_slice[: lammps_natoms[0]]

            node_feats, sc = interaction(
                node_attrs=node_attrs_slice,
                node_feats=node_feats,
                edge_attrs=curr_edge_attrs,
                edge_feats=curr_edge_feats,
                edge_index=curr_edge_index,
                cutoff=None,
                first_layer=(i == 0),
                lammps_class=lammps_class,
                lammps_natoms=lammps_natoms,
                mol_ids=mol_ids,
                mode=None,
                lengths=None,
                r_max_intra=getattr(self, "r_max_intra", 5.0),
                r_max_inter=getattr(self, "r_max_inter", 7.5),
            )

            if is_lammps and i == 0:
                node_attrs_slice = node_attrs_slice[: lammps_natoms[0]]

            node_feats = product(
                node_feats=node_feats, sc=sc, node_attrs=node_attrs_slice
            )

            # Preserve the embedding of isolated one-atom monomers.
            if topology_decoupling and i == 0:
                bypassed_feats = self.monomer_bypass(initial_node_feats)
                node_feats = torch.where(
                    is_single_atom.unsqueeze(-1), bypassed_feats, node_feats
                )
            elif topology_decoupling and i == 1:
                has_inter_neighbors = torch.zeros(
                    node_feats.shape[0], dtype=torch.bool, device=node_feats.device
                )
                if curr_edge_index.numel() > 0:
                    has_inter_neighbors[curr_edge_index[1]] = True
                node_feats = torch.where(
                    has_inter_neighbors.unsqueeze(-1),
                    node_feats,
                    torch.zeros_like(node_feats),
                )

            node_feats_concat.append(node_feats)

        # Readout
        node_es_list = []
        for i, readout in enumerate(self.readouts):
            feat_idx = -1 if len(self.readouts) == 1 else i
            node_es_list.append(readout(node_feats_concat[feat_idx], node_heads)[num_atoms_arange, node_heads])

        if topology_decoupling and len(node_es_list) > 1:
            node_es_list[0] = torch.where(
                is_single_atom,
                torch.zeros_like(node_es_list[0]),
                node_es_list[0]
            )

        node_inter_es = torch.sum(torch.stack(node_es_list, dim=0), dim=0)

        if getattr(self, "scale_shift", None) is not None:
            node_inter_es = self.scale_shift(node_inter_es, node_heads)

        interaction_energy = scatter_sum(node_inter_es, data["batch"], dim=-1, dim_size=num_graphs)

        return {
            "energy": interaction_energy,
            "interaction_energy": interaction_energy,
            "forces": None,
            "virials": None,
            "stress": None,
            "edge_forces": None,
        }
