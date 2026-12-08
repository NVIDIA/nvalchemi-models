# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""UMA spectral model with tensor inputs.

Reimplementation of UMA, developed using FAIR Chemistry's
fairchem source as a reference: https://github.com/facebookresearch/fairchem.
Reference: Wood et al., UMA: A Family of Universal Models for Atoms (2025),
https://arxiv.org/abs/2506.23971.
See docs/model_families.md#uma-citations for checkpoint-specific references
and .licenses/Third_party_attr_source.txt for upstream source provenance and retained notices.
"""

from __future__ import annotations

__all__ = ("UMAModel", "make_spec")

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Literal

import torch
from torch import nn
from torch.fx._symbolic_trace import is_fx_symbolic_tracing
from torch.nn import functional as F

from nvalchemi_models._runtime.graph_inputs import (
    skip_eager_validation,
)
from nvalchemi_models._runtime.model import (
    NativeModelBase,
    resolve_default_device,
)
from nvalchemi_models.execution import DerivativeSupport, TransformSupport
from nvalchemi_models.models._coo import _validate_prepared_coo_inputs
from nvalchemi_models.models.uma._conditioning import (
    normalize_conditioning,
    validate_merge_conditioning_config,
    validate_original_values,
    validate_task_index,
)
from nvalchemi_models.models.uma._layers import (
    DatasetEnergyMLP,
    EdgeDegreeEmbedding,
    SpectralBlock,
)
from nvalchemi_models.models.uma.checkpoint import UMAConstruction
from nvalchemi_models.models.uma.config import UMAConfig, UMAMergeConditioning
from nvalchemi_models.nn._energy import AtomicEnergyHead
from nvalchemi_models.nn._graph import resolve_batch_ptr
from nvalchemi_models.nn._linear import ExpertMixtureLinear
from nvalchemi_models.nn._o3.nonlinear import SO3RMSNorm
from nvalchemi_models.nn._o3.rotation import SO3WignerRotation
from nvalchemi_models.nn._radial.basis import ShiftedGaussianBasis
from nvalchemi_models.nn._radial.cutoffs import PolynomialCutoff, polynomial_cutoff
from nvalchemi_models.nn._so2.layout import DegreeToOrderLayout
from nvalchemi_models.potentials import PotentialOutputs, PotentialRequest
from nvalchemi_models.registry import register_model_type
from nvalchemi_models.runners import make_predictor, make_training_runner
from nvalchemi_models.specs import (
    ConditioningSpec,
    DirectOutput,
    ForcesFromEnergy,
    ModelSpec,
    NeighborSpec,
    RepresentationSpec,
    StressFromEnergy,
    TensorSpec,
)


def _uses_stock_module_call(module: nn.Module) -> bool:
    """Check whether a module's normal call can be mirrored by the tangent path."""
    return not (
        "forward" in module.__dict__
        or module._compiled_call_impl is not None
        or module._forward_pre_hooks
        or module._forward_hooks
        or module._backward_pre_hooks
        or module._backward_hooks
    )


def _validate_structure_segments(
    atomic_numbers: torch.Tensor,
    batch_ptr: torch.Tensor,
    *,
    validate_values: bool,
) -> None:
    """Check that graph pointers can describe non-empty UMA structures.

    Shape checks are cheap and safe under compilation. Pointer value checks are
    opt-in and skipped while tracing, where reading tensor data would break the
    compiled graph.

    Parameters
    ----------
    atomic_numbers : torch.Tensor, shape (N,)
        Atomic numbers whose leading dimension determines the atom count.
    batch_ptr : torch.Tensor, shape (B + 1,)
        Cumulative atom boundaries for each structure.
    validate_values : bool
        Whether to check pointer values eagerly outside tracing.
    """
    if batch_ptr.ndim != 1 or batch_ptr.shape[0] < 2:
        raise ValueError("batch_ptr must have length at least 2")
    num_graphs = batch_ptr.shape[0] - 1
    num_nodes = atomic_numbers.shape[0]
    if isinstance(num_nodes, int) and isinstance(num_graphs, int) and num_nodes < num_graphs:
        raise ValueError("UMA requires at least one atom per structure")
    if (
        not validate_values
        or torch.compiler.is_compiling()
        or is_fx_symbolic_tracing()
        or not isinstance(num_graphs, int)
    ):
        return
    if int(batch_ptr[0].item()) != 0:
        raise ValueError("batch_ptr must start at 0")
    if int(batch_ptr[-1].item()) != num_nodes:
        raise ValueError("batch_ptr must end at num_atoms")
    if not bool(torch.all(batch_ptr[1:] > batch_ptr[:-1])):
        raise ValueError("batch_ptr must have strictly increasing structure boundaries")


def _build_spec(
    config: UMAConfig,
    merge_conditioning: UMAMergeConditioning | None,
) -> ModelSpec:
    """Describe the prepared UMA tensors and representation assumptions.

    Parameters
    ----------
    config : UMAConfig
        Validated dimensions, cutoff, task maps, and conditioning domains.
    merge_conditioning : UMAMergeConditioning or None
        Fixed task, charge, spin multiplicity, and composition assumptions for
        a dense merged model; ``None`` describes the ordinary routed model.

    Returns
    -------
    ModelSpec
        Immutable COO mapping contract with direct energy outputs and
        energy-derived force and stress recipes.
    """
    if merge_conditioning is None:
        representation = RepresentationSpec(
            name="unmerged",
            assumptions=(
                "task_index selects one public task for the full batch",
                "omitted charge and spin use task-indexed live defaults",
                "public spin is 2S and becomes spin multiplicity once",
                "unmerged edges are grouped by system in batch_ptr order",
            ),
        )
    else:
        fractions = tuple(
            (number, count / sum(merge_conditioning.counts))
            for number, count in zip(
                merge_conditioning.atomic_numbers, merge_conditioning.counts, strict=True
            )
        )
        representation = RepresentationSpec(
            name="merged",
            assumptions=(
                f"dense routing assumes task_index={merge_conditioning.task_index}",
                f"dense routing assumes charge={merge_conditioning.charge}",
                f"dense routing assumes spin multiplicity={merge_conditioning.spin_multiplicity}",
                f"dense routing assumes normalized element fractions={fractions!r}",
                "merged model parameters are frozen",
            ),
        )

    tensors = {
        "atomic_numbers": TensorSpec(
            shape="[N]",
            native_dtype=torch.int32,
            quantity="atomic_number",
            unit=None,
            convertible_dtypes=("int",),
        ),
        "batch_idx": TensorSpec(
            shape="[N]",
            native_dtype=torch.int32,
            quantity="system_index",
            unit=None,
            convertible_dtypes=("int",),
        ),
        "batch_ptr": TensorSpec(
            shape="[B+1]",
            native_dtype=torch.int32,
            quantity="atom_offset",
            unit=None,
            convertible_dtypes=("int",),
        ),
        "edge_index": TensorSpec(
            shape="[2,E]",
            native_dtype=torch.int32,
            quantity="atom_index",
            unit=None,
            convertible_dtypes=("int",),
        ),
        "edge_vectors": TensorSpec(
            shape="[E,3]",
            native_dtype=torch.float32,
            quantity="receiver_minus_sender",
            unit="Angstrom",
        ),
        "edge_distances": TensorSpec(
            shape="[E]", native_dtype=torch.float32, quantity="edge_distance", unit="Angstrom"
        ),
        "task_index": TensorSpec(
            shape="[]",
            native_dtype=torch.int32,
            quantity="task_index",
            unit=None,
            convertible_dtypes=("int",),
        ),
        "charge": TensorSpec(
            shape="[B]",
            native_dtype=torch.int32,
            quantity="total_charge",
            unit="e",
            convertible_shapes=("[B,1]",),
            convertible_dtypes=("int", "real"),
        ),
        "spin": TensorSpec(
            shape="[B]",
            native_dtype=torch.int32,
            quantity="twice_spin",
            unit=None,
            convertible_shapes=("[B,1]",),
            convertible_dtypes=("int", "real"),
        ),
    }
    return ModelSpec(
        representation=representation,
        neighbors=(
            NeighborSpec(
                name="main",
                layout="coo",
                cutoff=config.cutoff,
                direction="receiver_minus_sender",
                shifts="lattice_or_cartesian",
                padding="none",
            ),
        ),
        required_inputs=frozenset(
            {"atomic_numbers", "batch_idx", "batch_ptr", "edge_index", "edge_vectors", "task_index"}
        ),
        optional_inputs=frozenset({"edge_distances", "charge", "spin"}),
        tensors=tensors,
        conditioning={
            "charge": ConditioningSpec(
                meaning="total graph charge in elementary-charge units",
                omission="model_default",
                domain=f"integer values in [{config.charge_min}, {config.charge_max}]",
            ),
            "spin": ConditioningSpec(
                meaning="public 2S value converted once to spin multiplicity",
                omission="model_default",
                domain=(
                    "integer values in "
                    f"[{config.spin_multiplicity_min - 1}, {config.spin_multiplicity_max - 1}]"
                ),
            ),
        },
        outputs={
            "energy": DirectOutput(
                tensor=TensorSpec(
                    shape="[B,1]",
                    native_dtype=torch.float64,
                    quantity="energy",
                    unit="eV",
                )
            ),
            "atomic_energies": DirectOutput(
                tensor=TensorSpec(
                    shape="[N]",
                    native_dtype=torch.float64,
                    quantity="atomic_energy",
                    unit="eV",
                )
            ),
            "forces": ForcesFromEnergy(),
            "stress": StressFromEnergy(),
        },
    )


def _normalize_merge_conditioning(
    config: UMAConfig,
    conditioning: UMAMergeConditioning | None,
) -> UMAMergeConditioning | None:
    """Validate and copy the conditioning metadata for a merged UMA route."""
    if conditioning is None:
        return None
    if not isinstance(conditioning, UMAMergeConditioning):
        raise TypeError("merged UMA construction requires UMAMergeConditioning")
    conditioning = UMAMergeConditioning.model_validate(conditioning.model_dump(mode="python"))
    validate_merge_conditioning_config(conditioning, config)
    return conditioning


def make_spec(
    config: UMAConfig,
    merge_conditioning: UMAMergeConditioning | None = None,
) -> ModelSpec:
    """Build UMA's immutable prepared-input and output contract.

    Parameters
    ----------
    config : UMAConfig
        Validated dimensions, cutoff, task maps, and conditioning domains.
    merge_conditioning : UMAMergeConditioning or None, optional
        Fixed task, charge, spin multiplicity, and composition assumptions for
        a dense merged model. ``None`` describes the ordinary routed model.

    Returns
    -------
    ModelSpec
        Immutable COO mapping contract with direct energy outputs and
        energy-derived force and stress recipes for the requested representation.

    Notes
    -----
    Building a specification does not allocate a UMA model. The merged
    representation requires its exemplar conditioning because those values
    determine the dense model's supported task, charge, spin, and composition.
    """
    normalized_conditioning = _normalize_merge_conditioning(config, merge_conditioning)
    return _build_spec(config, normalized_conditioning)


class _ChargeSpinEmbedding(nn.Module):
    """Random learned charge/spin embedding with source-compatible key paths.

    Parameters
    ----------
    rows : int
        Number of supported indexed values.
    channels : int
        Embedding width.
    offset : int
        Index offset applied before embedding lookup.
    """

    def __init__(self, rows: int, channels: int, offset: int) -> None:
        super().__init__()
        self._index_offset = offset
        self.rand_emb = nn.Embedding(rows, channels)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Embed charge or spin indices after applying the configured offset.

        Parameters
        ----------
        values : torch.Tensor
            Charge or spin values to embed.

        Returns
        -------
        torch.Tensor
            Learned embedding vectors with a trailing ``channels`` dimension.
        """
        return self.rand_emb(values + self._index_offset)


class _UMABackbone(nn.Module):
    """Routing, radial initialization, and the configured spectral blocks.

    Parameters
    ----------
    config : UMAConfig
        Validated architecture, conditioning, and element-table settings.
    dense : bool, optional
        Whether to build dense layers for a merged representation. Defaults to
        ``False`` for routed expert layers.
    """

    def __init__(
        self,
        config: UMAConfig,
        *,
        dense: bool = False,
        validate_inputs: bool = True,
    ) -> None:
        super().__init__()
        self.config = config
        self.dense = dense
        self._fastf32_backend = None
        self._canonical_radial_tangent_enabled = False
        channels = config.sphere_channels
        self.mapping = DegreeToOrderLayout(config.lmax, config.mmax)
        self.wigner_rotation = SO3WignerRotation(config.lmax)

        self.register_buffer(
            "public_to_conditioning",
            torch.tensor(config.public_to_conditioning, dtype=torch.int32),
            persistent=False,
        )
        self.sphere_embedding = nn.Embedding(config.element_table_size, channels)
        self.charge_embedding = _ChargeSpinEmbedding(
            config.num_charge_embeddings, channels, config.charge_index_offset
        )
        self.spin_multiplicity_embedding = _ChargeSpinEmbedding(
            config.num_spin_multiplicity_embeddings,
            channels,
            config.spin_multiplicity_index_offset,
        )
        # The converter stacks the source's slot-wise embeddings into this one
        # table, so dataset selection stays tensor-only in the forward path.
        self.dataset_embedding = nn.Embedding(config.num_conditioning_slots, channels)
        self.mix_csd = nn.Linear(3 * channels, channels)

        self.distance_expansion = ShiftedGaussianBasis.from_uniform_interval(
            0.0,
            config.cutoff,
            config.num_radial_basis,
            endpoint=config.radial_endpoint,
            width_coefficient=config.radial_width_coefficient,
            persistent=False,
        )
        self.source_embedding = nn.Embedding(config.element_table_size, channels)
        self.target_embedding = nn.Embedding(config.element_table_size, channels)
        self.envelope = PolynomialCutoff(config.cutoff, order=config.cutoff_exponent, factored=True)

        edge_input_channels = config.num_radial_basis + 2 * channels
        self.edge_degree_embedding = EdgeDegreeEmbedding(
            sphere_channels=channels,
            lmax=config.lmax,
            edge_input_channels=edge_input_channels,
            radial_hidden_channels=config.radial_mlp_hidden_channels,
            rescale_factor=config.edge_degree_rescale,
        )
        self.blocks = nn.ModuleList(
            [
                SpectralBlock(
                    sphere_channels=channels,
                    hidden_channels=config.hidden_channels,
                    lmax=config.lmax,
                    mmax=config.mmax,
                    edge_input_channels=edge_input_channels,
                    radial_hidden_channels=config.radial_mlp_hidden_channels,
                    num_experts=config.num_experts,
                    normalization_eps=config.normalization_eps,
                    dense=dense,
                    validate_inputs=validate_inputs,
                )
                for _ in range(config.num_interactions)
            ]
        )
        self.norm = SO3RMSNorm(
            config.lmax,
            channels,
            eps=config.normalization_eps,
            affine=True,
            centering=True,
        )

        self.composition_embedding: nn.Embedding | None
        self.routing_mlp: nn.Sequential | None
        if dense:
            self.composition_embedding = None
            self.routing_mlp = None
        else:
            self.composition_embedding = nn.Embedding(config.element_table_size, channels)
            routing_hidden_channels = 2 * config.num_experts
            self.routing_mlp = nn.Sequential(
                nn.Linear(2 * channels, routing_hidden_channels),
                nn.SiLU(),
                nn.Linear(routing_hidden_channels, routing_hidden_channels),
                nn.SiLU(),
                nn.Linear(routing_hidden_channels, config.num_experts),
                nn.SiLU(),
            )

    def system_embedding(
        self,
        charge: torch.Tensor,
        spin_multiplicity: torch.Tensor,
        task_index: torch.Tensor,
    ) -> torch.Tensor:
        """Build graph conditioning from charge, spin, and public task index.

        Parameters
        ----------
        charge : torch.Tensor, shape (B,)
            Total charge for each structure.
        spin_multiplicity : torch.Tensor, shape (B,)
            Spin multiplicity for each structure.
        task_index : torch.Tensor, scalar int32
            Public task selector shared by the batch.

        Returns
        -------
        torch.Tensor, shape (B, C)
            Combined learned conditioning vectors.
        """
        conditioning_slot = self.public_to_conditioning.index_select(0, task_index.reshape(1))
        dataset = self.dataset_embedding.weight.index_select(0, conditioning_slot).expand(
            charge.shape[0], -1
        )
        conditioning = torch.cat(
            (
                self.charge_embedding(charge),
                self.spin_multiplicity_embedding(spin_multiplicity),
                dataset,
            ),
            dim=-1,
        )
        return F.silu(self.mix_csd(conditioning))

    def _route_from_composition(
        self,
        composition: torch.Tensor,
        system_embedding: torch.Tensor,
        *,
        training: bool | None = None,
    ) -> torch.Tensor:
        """Compute MoLE routes from composition and system conditioning.

        Parameters
        ----------
        composition : torch.Tensor, shape (B, C)
            Per-structure mean element embeddings.
        system_embedding : torch.Tensor, shape (B, C)
            Per-structure charge, spin, and task conditioning vectors.
        training : bool or None, optional
            Dropout mode override. ``None`` follows the module's current mode.

        Returns
        -------
        torch.Tensor, shape (B, num_experts)
            Expert routing weights with the configured coefficient floor.
        """
        if self.routing_mlp is None:
            raise RuntimeError("merged UMA models do not compute expert routes")
        active_training = self.training if training is None else training
        logits = self.routing_mlp(torch.cat((composition, system_embedding), dim=-1))
        logits = F.dropout(
            logits,
            p=self.config.mole_dropout,
            training=active_training,
        )
        # UMA adds the MoLE floor after softmax and does not renormalize it.
        return F.softmax(logits, dim=-1) + self.config.coefficient_floor

    def routing_coefficients(
        self,
        atomic_numbers: torch.Tensor,
        batch_idx: torch.Tensor,
        batch_ptr: torch.Tensor,
        system_embedding: torch.Tensor,
    ) -> torch.Tensor:
        """Compute call-local graph routes from mean element embeddings.

        Parameters
        ----------
        atomic_numbers : torch.Tensor, shape (N,)
            Atomic numbers for the graph nodes.
        batch_idx : torch.Tensor, shape (N,)
            Structure index for each node.
        batch_ptr : torch.Tensor, shape (B + 1,)
            Cumulative atom boundaries for each structure.
        system_embedding : torch.Tensor, shape (B, C)
            Per-structure conditioning vectors.

        Returns
        -------
        torch.Tensor, shape (B, num_experts)
            Per-structure expert routing coefficients.
        """
        if self.composition_embedding is None:
            raise RuntimeError("merged UMA models do not compute composition routes")
        dropout_active = self.training and self.config.composition_dropout > 0
        if dropout_active:
            keep = (
                torch.rand(atomic_numbers.shape[0], device=atomic_numbers.device)
                >= self.config.composition_dropout
            )
            kept_prefix = torch.cat(
                (
                    torch.zeros(1, dtype=torch.int32, device=keep.device),
                    torch.cumsum(keep.to(torch.int32), dim=0, dtype=torch.int32),
                )
            )
            denominator = (
                kept_prefix.index_select(0, batch_ptr[1:])
                - kept_prefix.index_select(0, batch_ptr[:-1])
            ).to(system_embedding.dtype)[:, None]
        else:
            denominator = (batch_ptr[1:] - batch_ptr[:-1]).to(system_embedding.dtype)[:, None]
        atom_composition = self.composition_embedding(atomic_numbers)
        if dropout_active:
            atom_composition = atom_composition * keep.to(system_embedding.dtype)[:, None]
        graph_count = system_embedding.shape[0]
        composition_sum = atom_composition.new_zeros((graph_count, atom_composition.shape[-1]))
        composition_sum = composition_sum.index_add(0, batch_idx, atom_composition)
        composition = composition_sum / denominator.clamp_min(1)
        return self._route_from_composition(composition, system_embedding)

    def merge_coefficients(
        self,
        atomic_numbers: torch.Tensor,
        charge: torch.Tensor,
        spin_multiplicity: torch.Tensor,
        task_index: torch.Tensor,
    ) -> torch.Tensor:
        """Compute deterministic eval routes for one exemplar composition.

        Parameters
        ----------
        atomic_numbers : torch.Tensor, shape (N,)
            Exemplar composition represented by atomic numbers.
        charge : torch.Tensor, scalar
            Exemplar total charge.
        spin_multiplicity : torch.Tensor, scalar
            Exemplar spin multiplicity.
        task_index : torch.Tensor, scalar int32
            Public task selector for the exemplar.

        Returns
        -------
        torch.Tensor, shape (1, num_experts)
            Deterministic expert routes evaluated without dropout.
        """
        if self.dense:
            raise ValueError("a dense UMA model has no MoLE routes to merge")
        system = self.system_embedding(charge.reshape(1), spin_multiplicity.reshape(1), task_index)
        atomic_composition = self.composition_embedding(atomic_numbers)
        composition = atomic_composition.new_zeros((1, atomic_composition.shape[1]))
        composition.index_reduce_(
            0,
            torch.zeros_like(atomic_numbers, dtype=torch.long),
            atomic_composition,
            reduce="mean",
            include_self=False,
        )
        return self._route_from_composition(composition, system, training=False)

    def forward(
        self,
        atomic_numbers: torch.Tensor,
        edge_index: torch.Tensor,
        batch_idx: torch.Tensor,
        batch_ptr: torch.Tensor,
        edge_vectors: torch.Tensor,
        edge_distances: torch.Tensor,
        charge: torch.Tensor,
        spin_multiplicity: torch.Tensor,
        task_index: torch.Tensor,
        *,
        canonical_radial_tangent: bool = False,
    ) -> torch.Tensor:
        """Run the node-sorted spectral backbone with call-local MoLE routes.

        Parameters
        ----------
        atomic_numbers : torch.Tensor, shape (N,)
            Atomic numbers for the nodes.
        edge_index : torch.Tensor, shape (2, E)
            Directed sender and receiver indices. Edges must be grouped by
            system in ``batch_ptr`` order; this is not checked.
        batch_idx : torch.Tensor, shape (N,)
            System index for each node, sorted ascending.
        batch_ptr : torch.Tensor, shape (B + 1,)
            Cumulative atom boundaries for each system.
        edge_vectors : torch.Tensor, shape (E, 3)
            Directed edge vectors in Cartesian coordinates.
        edge_distances : torch.Tensor, shape (E,)
            Edge lengths used by radial features and cutoff envelope.
        charge : torch.Tensor, shape (B,)
            Total charge for each structure.
        spin_multiplicity : torch.Tensor, shape (B,)
            Spin multiplicity for each structure.
        task_index : torch.Tensor, scalar int32
            Public task selector shared by the batch.

        Returns
        -------
        torch.Tensor, shape (N, (lmax + 1)**2, sphere_channels)
            Normalized spherical node features after all configured blocks.
        """
        num_nodes = atomic_numbers.shape[0]
        num_graphs = batch_ptr.shape[0] - 1
        atom_counts = batch_ptr[1:] - batch_ptr[:-1]
        fast_backend = self._fastf32_backend
        if fast_backend is not None:
            fast_backend.check_call(
                atomic_numbers, batch_idx, batch_ptr, charge, spin_multiplicity, task_index
            )
            order = torch.argsort(edge_index[1], stable=True)
            # Own these indices for this invocation and its saved adjoints.
            edge_index = edge_index.index_select(1, order).contiguous()
            edge_vectors = edge_vectors.index_select(0, order)
            edge_distances = edge_distances.index_select(0, order)
            torch._assert_async(
                torch.all(
                    batch_idx.index_select(0, edge_index[0])
                    == batch_idx.index_select(0, edge_index[1])
                ),
                "UMA FastF32 edges must not cross system boundaries",
            )

        system_embedding = self.system_embedding(charge, spin_multiplicity, task_index)
        if self.dense or fast_backend is not None:
            coefficients = edge_vectors.new_empty((0, 0))
            edge_ptr = torch.zeros((num_graphs + 1,), dtype=torch.int32, device=edge_vectors.device)
        else:
            coefficients = self.routing_coefficients(
                atomic_numbers, batch_idx, batch_ptr, system_embedding
            )
            # Edge rows are grouped by system in ``batch_ptr`` order, so the
            # system of each edge is non-decreasing and its boundaries follow
            # from a binary search over the sender atom's system.
            _, edge_ptr = resolve_batch_ptr(batch_idx.index_select(0, edge_index[0]), num_graphs)

        # The shared Wigner primitive returns full L-major rotations. UMA uses
        # receiver-to-sender directions and reduces those rotations into M order.
        uma_vectors = -edge_vectors
        if self.config.random_gamma and (self.training or fast_backend is not None):
            gamma = torch.rand(
                uma_vectors.shape[0], dtype=uma_vectors.dtype, device=uma_vectors.device
            ) * (2.0 * torch.pi)
        else:
            gamma = uma_vectors.new_zeros((uma_vectors.shape[0],))
        if fast_backend is None:
            envelope = self.envelope(edge_distances)
            wigner_full, wigner_inverse_full = self.wigner_rotation(uma_vectors, gamma)
            to_m = self.mapping.to_m.to(dtype=wigner_full.dtype)
            wigner = torch.matmul(to_m.unsqueeze(0), wigner_full)
            wigner_inverse = torch.matmul(wigner_inverse_full, to_m.mT)
            wigner_inverse_envelope = wigner_inverse * envelope.reshape(-1, 1, 1)
        else:
            # Preparation validates and guards the equivalent persistent buffers.
            envelope = polynomial_cutoff(
                edge_distances,
                self.envelope.cutoff,
                float(self.config.cutoff_exponent),
                factored=True,
            )
            compact_wigner, compact_inverse = self.wigner_rotation.compact(
                uma_vectors, gamma, mmax=self.config.mmax
            )
            compact_inverse = compact_inverse * envelope.reshape(-1, 1)
            wigner = wigner_inverse_envelope = None

        source_z = atomic_numbers.index_select(0, edge_index[0])
        target_z = atomic_numbers.index_select(0, edge_index[1])
        edge_features = None
        radial_pre_fc3: tuple[torch.Tensor, ...] | None = None
        fast_call = None
        if fast_backend is None:
            use_radial_tangent = canonical_radial_tangent
            if use_radial_tangent:
                from nvalchemi_models.models.uma._radial_tangent_experiment import (
                    pre_fc3_tangents,
                    supported_radial_tangent,
                )

                radial_branches = (
                    self.edge_degree_embedding.rad_func,
                    *(block.edge_wise.so2_conv_1.rad_func for block in self.blocks),
                )
                radial_consumers = (
                    self,
                    self.source_embedding,
                    self.target_embedding,
                    self.edge_degree_embedding,
                    *(
                        consumer
                        for block in self.blocks
                        for consumer in (block, block.edge_wise, block.edge_wise.so2_conv_1)
                    ),
                )
                use_radial_tangent = supported_radial_tangent(
                    edge_distances,
                    self.distance_expansion,
                    radial_branches,
                    radial_consumers,
                    self.config.num_radial_basis + 2 * self.config.sphere_channels,
                )
            if use_radial_tangent:
                radial_basis = self.distance_expansion(edge_distances.detach())
                source_features = self.source_embedding(source_z)
                target_features = self.target_embedding(target_z)
                edge_features = torch.cat((radial_basis, source_features, target_features), dim=-1)
                radial_pre_fc3 = pre_fc3_tangents(
                    edge_distances,
                    radial_basis,
                    edge_features,
                    self.distance_expansion,
                    radial_branches,
                )
            else:
                edge_features = torch.cat(
                    (
                        self.distance_expansion(edge_distances),
                        self.source_embedding(source_z),
                        self.target_embedding(target_z),
                    ),
                    dim=-1,
                )
        else:
            fast_call = fast_backend.prepare_call(
                self,
                edge_distances,
                source_z,
                target_z,
                compact_wigner,
                compact_inverse,
                edge_index,
                batch_ptr,
                num_nodes,
            )

        scalar = self.sphere_embedding(atomic_numbers)
        scalar = scalar + system_embedding.index_select(0, batch_idx)
        coefficient_count = (self.config.lmax + 1) ** 2
        values = torch.cat(
            (
                scalar[:, None, :],
                scalar.new_zeros((num_nodes, coefficient_count - 1, scalar.shape[-1])),
            ),
            dim=1,
        )
        if fast_call is None:
            if radial_pre_fc3 is None:
                values = self.edge_degree_embedding(
                    values,
                    edge_features,
                    edge_index[1],
                    wigner_inverse_envelope,
                )
            else:
                values = self.edge_degree_embedding(
                    values,
                    edge_features,
                    edge_index[1],
                    wigner_inverse_envelope,
                    radial_pre_fc3=radial_pre_fc3[0],
                )
        else:
            values = fast_call.edge_degree(values)

        for block_index, block in enumerate(self.blocks):
            block_arguments = (
                values,
                edge_features,
                edge_index,
                wigner,
                wigner_inverse_envelope,
                system_embedding,
                batch_idx,
                coefficients,
                edge_ptr,
            )
            if radial_pre_fc3 is None:
                values = block(
                    *block_arguments,
                    fastf32_call=fast_call,
                    fastf32_index=block_index,
                )
            else:
                values = block(
                    *block_arguments,
                    fastf32_call=fast_call,
                    fastf32_index=block_index,
                    canonical_radial_pre_fc3=radial_pre_fc3[block_index + 1],
                )
            scalar = values[:, 0]
            if self.config.charge_balanced_channels:
                channel_sum = scalar.new_zeros((num_graphs, 3)).index_add(
                    0, batch_idx, scalar[:, :3]
                )
                correction = (
                    channel_sum - charge.to(scalar.dtype).reshape(-1, 1)
                ) / atom_counts.to(scalar.dtype).reshape(-1, 1).clamp_min(1)
                balanced_scalar = torch.cat(
                    (scalar[:, :3] - correction.index_select(0, batch_idx), scalar[:, 3:]), dim=-1
                )
                values = torch.cat((balanced_scalar[:, None, :], values[:, 1:]), dim=1)
        return self.norm(values, inverse_power=fast_backend is not None)


class UMAModel(NativeModelBase):
    """UMA energy model over caller-built directed graphs.

    Parameters
    ----------
    config : UMAConfig
        Validated UMA architecture, task, calibration, and element-table settings.
    device : torch.device or str or None, optional
        Device for model parameters. ``None`` selects the current CUDA device.
    validate_inputs : bool, optional
        Whether raw forward calls enable optional eager value diagnostics.
        Structural shape, dtype, and device checks always run. Defaults to
        ``False``.

    Notes
    -----
    Prepared mapping calls return ``energy[B,1]`` and ``atomic_energies[N]`` in
    float64 eV.

    Atomic numbers, edge indices, batch labels, batch pointers, task index,
    charge, and public spin (2S) use int32. One scalar int32 task selector applies
    to the entire batch. Each structure must contain at least one atom;
    zero-edge structures are valid. Prepared unmerged inputs use directed
    ``edge_index[2,E]`` plus vectors, with edges grouped by system in
    ``batch_ptr`` order; UMA consumes that order without sorting.

    Optional charge and spin use ``[B]`` in the numerical core. Shared runners
    accept ``None`` as omission only when ``auto_convert_inputs=True``. That
    option enables only declared integer conversions for index inputs and
    integer/real dtypes plus ``[B,1]`` shape conversion for charge/spin, with
    exact finite, integral, and representability checks before narrowing. With
    ``validate_inputs=True``, eager calls also diagnose values outside the
    configured conditioning domains.

    The public constructor creates the unmerged model. Dense merged construction
    is available through :meth:`merge_mole` and checkpoint loading; its read-only
    metadata is exposed by ``representation`` and ``merge_conditioning``.
    """

    def __init__(
        self,
        config: UMAConfig,
        *,
        device: torch.device | str | None = None,
        validate_inputs: bool = False,
    ) -> None:
        self._initialize(
            config,
            device=device,
            validate_inputs=validate_inputs,
            merge_conditioning=None,
        )

    @classmethod
    def _build_representation(
        cls,
        config: UMAConfig,
        *,
        device: torch.device | str | None,
        validate_inputs: bool,
        merge_conditioning: UMAMergeConditioning | None,
    ) -> UMAModel:
        """Build unmerged or directly dense state for trusted internal paths.

        Parameters
        ----------
        config : UMAConfig
            Validated UMA architecture and conditioning configuration.
        device : torch.device or str or None, keyword-only
            Device for parameters; ``None`` selects the current CUDA device.
        validate_inputs : bool, keyword-only
            Whether raw forward calls enable optional eager value diagnostics.
            Structural shape, dtype, and device checks always run.
        merge_conditioning : UMAMergeConditioning or None, keyword-only
            Private exemplar metadata for dense merged construction.

        Returns
        -------
        UMAModel
            Model built in the requested representation.
        """
        model = cls.__new__(cls)
        model._initialize(
            config,
            device=device,
            validate_inputs=validate_inputs,
            merge_conditioning=merge_conditioning,
        )
        return model

    def _initialize(
        self,
        config: UMAConfig,
        *,
        device: torch.device | str | None,
        validate_inputs: bool,
        merge_conditioning: UMAMergeConditioning | None,
    ) -> None:
        """Initialize module state for an unmerged or merged UMA model.

        Parameters
        ----------
        config : UMAConfig
            Validated architecture and conditioning configuration.
        device : torch.device or str or None, keyword-only
            Parameter device; ``None`` selects the current CUDA device.
        validate_inputs : bool, keyword-only
            Whether raw forward calls enable optional eager value diagnostics.
            Structural shape, dtype, and device checks always run.
        merge_conditioning : UMAMergeConditioning or None, keyword-only
            Private exemplar metadata for dense merged construction.
        """
        super().__init__(
            validate_inputs=validate_inputs,
            family_name="UMA",
            forbid_cuda_autocast=False,
        )
        self._config = config
        self._merge_conditioning = self._validate_merge_conditioning(config, merge_conditioning)
        self._spec = make_spec(config, self._merge_conditioning)
        self._canonical_derivatives = DerivativeSupport(
            forward=True,
            input_adjoints=True,
            parameter_gradients=not self.is_merged,
            force_stress_parameter_gradients=not self.is_merged,
        )
        self._canonical_transforms = TransformSupport(
            dynamic_fx=True,
            compilation=True,
            halo=False,
            fullgraph_forward_required=True,
            fullgraph_derivatives_required=True,
        )
        self._source_provenance: dict[str, object] = {}
        self.register_buffer(
            "_public_to_readout",
            torch.tensor(config.public_to_readout, dtype=torch.int32),
            persistent=False,
        )
        self.register_buffer(
            "_default_charge",
            torch.tensor(config.default_charge, dtype=torch.int32),
            persistent=False,
        )
        self.register_buffer(
            "_default_spin_multiplicity",
            torch.tensor(config.default_spin_multiplicity, dtype=torch.int32),
            persistent=False,
        )
        previous_dtype = torch.get_default_dtype()
        try:
            if previous_dtype != torch.float32:
                torch.set_default_dtype(torch.float32)
            self.backbone = _UMABackbone(
                config,
                dense=self.is_merged,
                validate_inputs=self.validate_inputs,
            )
            self.energy_readout = DatasetEnergyMLP(
                config.sphere_channels, config.num_readout_slots, dense=self.is_merged
            )
            references = config.self_atomic_energies or None
            system_energy_offset = (
                config.system_energy_offset if any(config.system_energy_offset) else None
            )
            self.energy_head = AtomicEnergyHead(
                atomic_numbers=tuple(range(config.element_table_size)),
                num_tasks=config.num_public_tasks,
                scale=config.energy_scale or (1.0,) * config.num_public_tasks,
                scale_layout="task",
                bias=None,
                reference=references,
                reference_layout="task_atomic_number",
                graph_offset=system_energy_offset,
                graph_offset_layout="task",
                train_bias=False,
            )
        finally:
            if torch.get_default_dtype() != previous_dtype:
                torch.set_default_dtype(previous_dtype)
        if config.lmax < 2:
            self.backbone.wigner_rotation._rank2_basis = (
                self.backbone.wigner_rotation._rank2_basis.to(dtype=torch.float32)
            )
        build_device = resolve_default_device(device)
        self.to(device=build_device)
        if self.is_merged:
            self.eval()
            self.requires_grad_(False)
        self._validate_model_precision()

    @staticmethod
    def _validate_merge_conditioning(
        config: UMAConfig,
        conditioning: UMAMergeConditioning | None,
    ) -> UMAMergeConditioning | None:
        """Revalidate private representation metadata against its model config.

        Parameters
        ----------
        config : UMAConfig
            Architecture whose supported ranges constrain the metadata.
        conditioning : UMAMergeConditioning or None
            Private exemplar metadata, or ``None`` for an unmerged model.

        Returns
        -------
        UMAMergeConditioning or None
            Validated immutable metadata, or ``None`` for an unmerged model.
        """
        return _normalize_merge_conditioning(config, conditioning)

    @property
    def representation(self) -> Literal["unmerged", "merged"]:
        """Return the model representation derived from its conditioning metadata."""
        return "merged" if self._merge_conditioning is not None else "unmerged"

    @property
    def merge_conditioning(self) -> UMAMergeConditioning | None:
        """Read-only exemplar conditions for a dense merged representation."""
        return self._merge_conditioning

    @property
    def is_merged(self) -> bool:
        """Whether the model was constructed with a dense merged route."""
        return self._merge_conditioning is not None

    @property
    def model_dtype(self) -> torch.dtype:
        """Current neural dtype, based on the named learned sphere embedding."""
        return self.backbone.sphere_embedding.weight.dtype

    @property
    def spec(self) -> ModelSpec:
        """Return UMA's immutable prepared-input and output-recipe contract.

        Returns
        -------
        ModelSpec
            COO tensor mapping, task-conditioned defaults, and direct or
            energy-derived output declarations for this representation.
        """
        return self._spec

    @property
    def canonical_derivatives(self) -> DerivativeSupport:
        """Return derivative and parameter-gradient support for UMA.

        Returns
        -------
        DerivativeSupport
            Tested input adjoints and full force/stress parameter gradients for
            unmerged models; merged models retain input adjoints only.
        """
        return self._canonical_derivatives

    @property
    def canonical_transforms(self) -> TransformSupport:
        """Return UMA's dynamic tracing and required fullgraph capabilities.

        Returns
        -------
        TransformSupport
            Dynamic FX and compilation support with fullgraph forward and
            derivative requirements and no halo support.
        """
        return self._canonical_transforms

    def _prepare_optimized_execution(
        self, *, example_inputs: Mapping[str, torch.Tensor] | None
    ) -> nn.Module:
        """Prepare UMA-owned optimized operations from this captured snapshot."""
        from nvalchemi_models.models.uma._backends.fastf32.activation import (
            prepare_optimized_execution,
        )

        return prepare_optimized_execution(self, example_inputs=example_inputs)

    def _validate_model_precision(self) -> None:
        """Require FP32 neural state while retaining intentional FP64 buffers."""
        for name, parameter in self.named_parameters():
            if parameter.is_floating_point() and parameter.dtype != torch.float32:
                raise TypeError(
                    "UMA neural parameters require float32; "
                    f"{name} has unsupported dtype {parameter.dtype}"
                )

        buffers = dict(self.named_buffers())
        for name in ("energy_head.reference", "energy_head.graph_offset"):
            tensor = buffers.get(name)
            if tensor is not None and tensor.dtype != torch.float64:
                raise TypeError(f"UMA {name} calibration buffer must remain float64")

        for name, tensor in buffers.items():
            if not tensor.is_floating_point():
                continue
            if name in {"energy_head.reference", "energy_head.graph_offset"}:
                continue
            if name.startswith("backbone.wigner_rotation."):
                # Fixed rotation coefficients are stored in FP64 and cast to the
                # input vector dtype immediately before the rotation contraction.
                expected_dtype = torch.float64 if tensor.numel() else torch.float32
                if tensor.dtype != expected_dtype:
                    raise TypeError(
                        f"UMA fixed Wigner basis must use {expected_dtype}; found {tensor.dtype}"
                    )
                continue
            if tensor.dtype != torch.float32:
                raise TypeError(
                    "UMA neural buffers require float32; "
                    f"{name} has unsupported dtype {tensor.dtype}"
                )

    def _validate_execution(
        self,
        tensors: Mapping[str, torch.Tensor | None],
        *,
        validate_model_state: bool = True,
    ) -> None:
        """Check prepared UMA geometry and optionally scan model-state precision.

        Parameters
        ----------
        tensors : Mapping[str, torch.Tensor or None]
            Prepared core tensors checked against the model device and real
            floating-point geometry contract. Raw positions, cells, and shifts
            have already been converted by the shared geometry boundary.
        validate_model_state : bool, optional
            Whether to scan all parameters and buffers for UMA's required
            precision. Shared runner value diagnostics enable this scan; their
            registered-state metadata guard is independent of this setting.
        """
        if validate_model_state:
            self._validate_model_precision()
        super()._validate_execution(tensors)
        if torch.is_autocast_enabled(self.device.type):
            raise RuntimeError("UMA requires float32 execution and does not support autocast")

        for name in ("positions", "cell", "edge_vectors", "edge_distances"):
            tensor = tensors.get(name)
            if tensor is None:
                continue
            if not tensor.is_floating_point():
                raise ValueError(f"UMA {name} must be real floating point")

    def _enable_radial_tangent_for_experiment(self) -> None:
        """Opt one frozen, evaluation-mode model into the precision experiment.

        The flag is a plain, non-persistent module attribute. Enable it before
        constructing the compiled predictor; the normal canonical default and
        state-dict identity remain unchanged.
        """
        if self.training:
            raise RuntimeError("the canonical radial tangent is limited to eval-mode inference")
        if any(parameter.requires_grad for parameter in self.parameters()):
            raise RuntimeError("the canonical radial tangent requires all model parameters frozen")
        if type(self.backbone) is not _UMABackbone:
            raise TypeError("the canonical radial tangent requires the native UMA backbone")
        from nvalchemi_models.models.uma._radial_tangent_experiment import (  # noqa: PLC0415
            DistanceAdjoint,
        )

        if not issubclass(DistanceAdjoint, torch.autograd.Function):
            raise RuntimeError("the canonical radial tangent autograd helper is unavailable")
        self.backbone._canonical_radial_tangent_enabled = True

    def make_predictor(
        self,
        example_batch: Mapping[str, torch.Tensor | int | None],
        request: PotentialRequest,
        *,
        compile_derivatives: bool = False,
        freeze_parameters: bool = True,
        auto_convert_inputs: bool = False,
    ) -> Callable[[Mapping[str, torch.Tensor | int | None]], PotentialOutputs]:
        """Build a detached shared predictor for prepared UMA outputs.

        Parameters
        ----------
        example_batch : mapping of str to torch.Tensor, int, or None
            Raw COO batch used to select positions or independent-edge geometry.
            With ``auto_convert_inputs=True``, ``None`` for optional
            charge/spin means omission; ``num_systems`` may be a Python integer
            at the runner boundary.
        request : PotentialRequest
            Requested outputs among ``energy``, ``atomic_energies``, ``forces``,
            and ``stress``.
        compile_derivatives : bool, default=False
            Whether requested geometry derivatives are captured with the energy
            calculation. UMA requires fullgraph compilation for this route.
        freeze_parameters : bool, default=True
            Freeze parameters in place before preparing prediction. Pass ``False``
            to preserve current trainability. Module modes are preserved.
        auto_convert_inputs : bool, default=False
            Whether to apply declared input conversions before execution,
            including integer graph/task inputs and charge/spin dtype and
            ``[B,1]`` alternatives.

        Returns
        -------
        Callable
            Predictor accepting compatible raw COO batches and returning only
            requested outputs. Predictor outputs are detached and do not
            populate parameter ``.grad`` fields.

        Raises
        ------
        ValueError
            If the request or geometry route is unsupported, or supplied
            ``edge_distances`` accompany energy-derived forces or stress when
            ``compile_derivatives=True``.
        RuntimeError
            If a derivative request is used in ``torch.inference_mode()``.

        Notes
        -----
        The shared runner preserves module modes and freezes parameters in place
        by default. Pass ``freeze_parameters=False`` to preserve trainability.
        In-place parameter and default-buffer updates remain visible; compatible state replacement is rediscovered by the predictor.
        The default predictor preserves caller graph connections through
        supplied independent-edge distances. With ``compile_derivatives=True``,
        omit supplied distances for energy-derived derivatives or compute them
        inside the forward passed to
        :func:`nvalchemi_models.compilation.compile_calculation`.
        Construction and calls support ``torch.no_grad()``.
        """
        return make_predictor(
            self,
            example_batch,
            request,
            compile_derivatives=compile_derivatives,
            freeze_parameters=freeze_parameters,
            auto_convert_inputs=auto_convert_inputs,
        )

    def make_training_runner(
        self,
        example_batch: Mapping[str, torch.Tensor | int | None],
        request: PotentialRequest,
        *,
        auto_convert_inputs: bool = False,
    ) -> Callable[[Mapping[str, torch.Tensor | int | None]], PotentialOutputs]:
        """Build a shared runner that retains parameter-gradient graphs.

        Parameters
        ----------
        example_batch : mapping of str to torch.Tensor, int, or None
            Raw COO batch used to select its geometry representation. The
            optional charge/spin values may be ``None`` to select live defaults
            when ``auto_convert_inputs=True``; ``num_systems`` may be a Python
            integer.
        request : PotentialRequest
            Requested outputs among ``energy``, ``atomic_energies``, ``forces``,
            and ``stress``.
        auto_convert_inputs : bool, default=False
            Whether to apply declared input conversions before execution,
            including integer graph/task inputs and charge/spin dtype and
            ``[B,1]`` alternatives.

        Returns
        -------
        Callable
            Training callable returning only requested values. Energy has shape
            ``[B,1]`` and atomic energies ``[N]`` in float64 eV; forces have
            shape ``[N,3]`` in eV/Angstrom and stress ``[B,3,3]`` in
            eV/Angstrom cubed. Outputs retain parameter-gradient graphs.

        Raises
        ------
        RuntimeError
            If constructed or called inside ``torch.inference_mode()``, or if
            module modes or state metadata change after construction.
        ValueError
            If the request or geometry is unsupported, or supplied
            ``edge_distances`` accompany energy-derived derivatives.

        Notes
        -----
        Only requested geometry derivatives are computed. Nonperiodic energy/force
        training needs no cell; stress requires compatible cell geometry.
        Construction and calls support ``torch.no_grad()``. The runner does not
        change module modes or parameter trainability. In-place parameter and
        buffer updates remain live. Omit supplied distances for energy-derived
        forces or stress, or compute them inside the forward passed to
        :func:`nvalchemi_models.compilation.compile_calculation`.
        """
        return make_training_runner(
            self,
            example_batch,
            request,
            auto_convert_inputs=auto_convert_inputs,
        )

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        device: torch.device | str | None = None,
        validate_inputs: bool = False,
    ) -> UMAModel:
        """Restore one native UMA checkpoint in evaluation mode.

        Parameters
        ----------
        path : str or pathlib.Path
            Native safetensors checkpoint with a UMA construction record.
        device : torch.device or str or None, optional
            Device for model parameters. ``None`` selects the current CUDA device.
        validate_inputs : bool, optional
            Whether prepared-mapping calls enable optional eager value
            diagnostics. Structural shape, dtype, and device checks always run.
            Defaults to ``False``.

        Returns
        -------
        UMAModel
            Restored model in evaluation mode.
        """
        from nvalchemi_models.registry import _load_registered_model

        return _load_registered_model(
            path,
            device=device,
            validate_inputs=validate_inputs,
            expected_model_type=cls,
        )

    def save_checkpoint(self, path: str | Path) -> None:
        """Save this model through the shared native checkpoint codec.

        Parameters
        ----------
        path : str or pathlib.Path
            Destination path for the native safetensors checkpoint.

        Returns
        -------
        None
        """
        from nvalchemi_models.registry import save_model

        save_model(self, path)

    def export_construction(self) -> UMAConstruction:
        """Return the versioned construction for this live UMA representation.

        Returns
        -------
        UMAConstruction
            Immutable architecture, current charge/spin defaults, representation,
            and merged composition/conditioning when applicable. Tensor weights
            remain in the model state and are not included.

        Notes
        -----
        Charge and spin defaults are nonpersistent semantic buffers. This method
        copies their current values into the exported config rather than reusing
        a potentially stale original config. It does not mutate ``self.config``.
        """
        config = self.config.model_copy(
            update={
                "default_charge": tuple(
                    int(value) for value in self._default_charge.detach().cpu().tolist()
                ),
                "default_spin_multiplicity": tuple(
                    int(value) for value in self._default_spin_multiplicity.detach().cpu().tolist()
                ),
            }
        )
        return UMAConstruction(
            config=config,
            representation=self.representation,
            merge_conditioning=self.merge_conditioning,
        )

    @classmethod
    def from_construction(
        cls,
        construction: UMAConstruction,
        *,
        device: torch.device | str | None = None,
        validate_inputs: bool = False,
    ) -> UMAModel:
        """Initialize the saved unmerged or merged UMA representation.

        Parameters
        ----------
        construction : UMAConstruction
            Versioned immutable configuration, representation, and merged
            conditioning if the representation is merged.
        device : torch.device or str or None, optional
            Supported UMA construction device; ``None`` uses UMA's current
            default-device policy.
        validate_inputs : bool, default=False
            Enable optional eager data-dependent input diagnostics. Structural
            tensor checks remain active when this is false.

        Returns
        -------
        UMAModel
            Fresh model in the selected representation and configuration.

        Raises
        ------
        TypeError
            If ``construction`` is not a :class:`UMAConstruction` record.
        ValueError
            If merged conditioning is missing, inconsistent, or outside the
            configured task/charge/spin domain.

        Notes
        -----
        Merged UMA is constructed directly from its dense representation and
        saved conditioning. This method initializes state; use
        :func:`nvalchemi_models.load_model` to restore checkpoint tensors.
        """
        if type(construction) is not UMAConstruction:
            raise TypeError("UMA construction must be a UMAConstruction record")
        return cls._build_representation(
            construction.config,
            device=device,
            validate_inputs=validate_inputs,
            merge_conditioning=construction.merge_conditioning,
        )

    def validate_prepared_inputs(
        self, inputs: Mapping[str, torch.Tensor], *, check_values: bool = False
    ) -> None:
        """Validate the tensor mapping consumed by the UMA numerical core.

        Parameters
        ----------
        inputs : mapping of str to torch.Tensor
            Required integer tensors are int32 ``atomic_numbers[N]``,
            ``batch_idx[N]``, ``batch_ptr[B+1]``, ``edge_index[2,E]``, and
            ``task_index[]``; ``edge_vectors[E,3]`` is float32. Optional
            ``edge_distances[E]`` is float32; optional ``charge`` and public
            ``spin`` are int32 ``[B]``.
        check_values : bool, default=False
            Whether to run optional eager value diagnostics for graph grouping,
            edge bounds, finite geometry, distance agreement, task range, and
            original charge/spin domains. These data-dependent checks are
            skipped during symbolic capture. Key, shape, dtype, device, and
            basic structure checks always run.

        Raises
        ------
        TypeError
            If the input is not a mapping or a value is not a tensor.
        ValueError
            If keys, shapes, dtypes, devices, graph relationships, geometry,
            task index, or checked conditioning values violate the UMA contract.

        Notes
        -----
        Structural checks always run. Value diagnostics do not extract tensor
        scalars while tracing and are enabled by ``check_values``. Shared raw
        preparation can apply declared integer graph/task conversions and
        charge/spin dtype or ``[B,1]`` conversions before this native boundary.
        Scientific domain checks remain model-owned.
        """

        def validate_family_execution() -> None:
            atomic_numbers = inputs["atomic_numbers"]
            batch_ptr = inputs["batch_ptr"]
            validate_task_index(
                inputs["task_index"],
                num_tasks=self.config.num_public_tasks,
                device=self.device,
                validate_values=check_values,
            )
            batch_size = batch_ptr.shape[0] - 1
            for name in ("charge", "spin"):
                value = inputs.get(name)
                if value is not None and (
                    value.shape != (batch_size,) or value.dtype != torch.int32
                ):
                    raise ValueError(f"{name} must be int32 [B]")
                if value is not None and value.device != self.device:
                    raise ValueError(f"{name} must be on the same device as the model")
            self._validate_execution(
                inputs,
                validate_model_state=check_values and not skip_eager_validation(),
            )
            _validate_structure_segments(atomic_numbers, batch_ptr, validate_values=False)
            if check_values and not skip_eager_validation():
                _validate_structure_segments(atomic_numbers, batch_ptr, validate_values=True)

        _validate_prepared_coo_inputs(
            inputs,
            family="UMA",
            required_inputs=self.spec.required_inputs,
            optional_inputs=self.spec.optional_inputs,
            check_values=check_values,
            validate_execution=validate_family_execution,
        )

        if check_values and not skip_eager_validation():
            batch_ptr = inputs["batch_ptr"]
            num_graphs = batch_ptr.shape[0] - 1
            validate_original_values(
                inputs.get("charge"),
                inputs.get("spin"),
                batch_size=num_graphs,
                device=self.device,
                config=self.config,
                validate_values=True,
            )

    def forward(
        self, inputs: Mapping[str, torch.Tensor], *, halo: object | None = None
    ) -> PotentialOutputs:
        """Evaluate a prepared COO mapping and return UMA's direct energy outputs.

        Parameters
        ----------
        inputs : mapping of str to torch.Tensor
            Prepared UMA tensors accepted by :meth:`validate_prepared_inputs`.
            The mapping contains no raw positions, cells, or shifts.
        halo : object or None, keyword-only
            Shared runner argument. UMA accepts only ``None`` because its
            canonical execution route does not support halo contexts.

        Returns
        -------
        PotentialOutputs
            Insertion-ordered ``energy`` float64 ``[B,1]`` and ``atomic_energies``
            float64 ``[N]`` in eV. Shared runners form force and stress outputs
            from the declared energy recipes.

        Raises
        ------
        TypeError
            If ``inputs`` is not a tensor mapping.
        ValueError
            If a halo context is provided, or the mapping violates the prepared
            UMA contract or checked value diagnostics.

        Notes
        -----
        ``edge_index[0]`` contains sender atoms and ``edge_index[1]`` receiver
        atoms; ``edge_vectors`` are receiver minus sender in Angstrom. The core
        expects unmerged edges grouped by system in the node order described by
        ``batch_ptr``. It consumes those edge segments as supplied and does not
        sort them. The core also preserves conditioning embeddings, spectral
        message passing, and float64 energy calibration. Raw geometry and
        derivatives are prepared by the shared runners or
        :func:`nvalchemi_models.geometry.coo_geometry`.
        """
        if halo is not None:
            raise ValueError("UMA canonical execution does not support halo contexts")
        self.validate_prepared_inputs(inputs, check_values=self.validate_inputs)
        atomic_numbers = inputs["atomic_numbers"]
        batch_idx = inputs["batch_idx"]
        batch_ptr = inputs["batch_ptr"]
        edge_index = inputs["edge_index"]
        edge_vectors = inputs["edge_vectors"]
        edge_distances = inputs.get("edge_distances")
        if edge_distances is None:
            edge_distances = torch.linalg.vector_norm(edge_vectors, dim=1)
        task_index = inputs["task_index"]
        num_graphs = batch_ptr.shape[0] - 1
        charge, spin_multiplicity = normalize_conditioning(
            inputs.get("charge"),
            inputs.get("spin"),
            task_index,
            batch_size=num_graphs,
            device=self.device,
            config=self.config,
            default_charge=self._default_charge,
            default_spin_multiplicity=self._default_spin_multiplicity,
            validate_values=self.validate_inputs,
        )
        use_radial_tangent = (
            self.backbone._canonical_radial_tangent_enabled
            and not self.training
            and not any(parameter.requires_grad for parameter in self.parameters())
            and _uses_stock_module_call(self)
            and _uses_stock_module_call(self.backbone)
            and self.backbone._fastf32_backend is None
        )
        backbone_arguments = (
            atomic_numbers,
            edge_index,
            batch_idx,
            batch_ptr,
            edge_vectors,
            edge_distances,
            charge,
            spin_multiplicity,
            task_index,
        )
        if use_radial_tangent:
            neural_spherical = self.backbone(*backbone_arguments, canonical_radial_tangent=True)
        else:
            neural_spherical = self.backbone(*backbone_arguments)
        if self.is_merged:
            readout_slot = task_index
        else:
            readout_slot = torch.index_select(
                self._public_to_readout,
                0,
                task_index.reshape(1),
            ).reshape(())
        neural_atomic = self.energy_readout(neural_spherical[:, 0], readout_slot)
        if self.energy_readout._fastf32_backend is None:
            atomic_energy, total_energy = self.energy_head.atomic_and_total_energy(
                neural_atomic,
                atomic_numbers,
                batch_idx,
                num_graphs,
                batch_ptr=batch_ptr,
                task_index=task_index,
            )
        else:
            atomic_energy, total_energy = self._pool_optimized_energy(
                neural_atomic, atomic_numbers, batch_idx, batch_ptr, task_index
            )
        return {"energy": total_energy.unsqueeze(-1), "atomic_energies": atomic_energy}

    def _inference_derivative_scale(self, task: int | None = None) -> torch.Tensor | None:
        """Return the fixed normalizer for the prepared UMA task."""
        if self.is_merged:
            task = self.merge_conditioning.task_index
        if task is None:
            return None
        head = self.energy_head
        if head.scale_layout == "scalar":
            return head.scale
        if head.scale_layout == "task":
            return head.scale[task]
        raise ValueError("UMA task calibration requires a scalar or task scale")

    def _pool_optimized_energy(self, neural_atomic, atomic_numbers, batch_idx, batch_ptr, task):
        """Pool neural, bias and reference energies separately before reporting."""
        head = self.energy_head
        if head.scale_layout not in {"scalar", "task"}:
            raise ValueError("UMA task calibration requires a scalar or task scale")
        num_graphs = batch_ptr.shape[0] - 1
        scale = head._select(head.scale, head.scale_layout, atomic_numbers, task)
        total = neural_atomic.new_zeros(num_graphs, dtype=torch.float64)
        total.index_add_(0, batch_idx, neural_atomic.double())
        total = total * scale.double()
        if head.bias is not None:
            bias = head._select(head.bias, head.bias_layout, atomic_numbers, task)
            total = total + torch.zeros_like(total).index_add_(
                0, batch_idx, bias.expand_as(neural_atomic).double()
            )
        if head.reference is not None:
            reference = head._select(head.reference, head.reference_layout, atomic_numbers, task)
            total = total + torch.zeros_like(total).index_add_(
                0, batch_idx, reference.expand_as(neural_atomic).double()
            )
        atomic = head._calibrated_atomic_energy(neural_atomic, atomic_numbers, task, None)
        graph_offset = head._graph_offset_values(task, num_graphs)
        if graph_offset is not None:
            total = total + graph_offset
            counts = (batch_ptr[1:] - batch_ptr[:-1]).double().clamp_min(1)
            atomic = atomic + graph_offset[batch_idx] / counts[batch_idx]
        return atomic, total

    @torch.no_grad()
    def merge_mole(
        self,
        *,
        atomic_numbers: torch.Tensor,
        charge: torch.Tensor,
        spin: torch.Tensor,
        task_index: torch.Tensor,
    ) -> UMAModel:
        """Return an independent dense copy specialized to one route.

        Parameters
        ----------
        atomic_numbers : torch.Tensor, shape (N,), non-empty
            One-dimensional int32 atomic numbers on the model device defining the
            fixed composition. Their normalized element ratios determine the
            composition route; later callers are responsible for using those same
            ratios, along with the exemplar charge, spin, and task. The atom count
            may differ.
        charge : torch.Tensor, scalar integer or floating-point
            Total charge conditioning for the exemplar graph.
        spin : torch.Tensor, scalar integer or floating-point
            Public spin ``2S`` for the exemplar graph; the stored merge metadata
            contains the normalized spin multiplicity ``2S + 1``.
        task_index : torch.Tensor, scalar int32
            Public task selector for the exemplar graph.

        Returns
        -------
        UMAModel
            Independent dense copy with read-only merged-conditioning metadata.
            It is in evaluation mode and its parameters are frozen.

        Notes
        -----
        The caller must use the same normalized element fractions, charge,
        spin, and task for later calls. Atom, edge, graph, and geometry sizes
        may vary. The exemplar is one graph; edges and positions are not used.
        The count values in the metadata encode ratios, not required atom counts.
        """
        if self.is_merged:
            raise ValueError("the model is already a dense MoLE merge")
        if atomic_numbers.ndim != 1 or atomic_numbers.numel() == 0:
            raise ValueError("atomic_numbers must describe a non-empty exemplar graph")
        if atomic_numbers.dtype != torch.int32:
            raise ValueError("atomic_numbers must be int32 [N]")
        if atomic_numbers.device != self.device:
            raise ValueError("atomic_numbers must be on the same device as the model")
        if not isinstance(charge, torch.Tensor) or not isinstance(spin, torch.Tensor):
            raise TypeError("merge_mole charge and spin must be scalar tensors")
        if charge.ndim != 0 or spin.ndim != 0:
            raise ValueError("merge_mole charge and spin must be scalar tensors")
        charge_values, spin_multiplicity = normalize_conditioning(
            charge,
            spin,
            task_index,
            batch_size=1,
            device=self.device,
            config=self.config,
            default_charge=self._default_charge,
            default_spin_multiplicity=self._default_spin_multiplicity,
            validate_values=self.validate_inputs,
            allow_scalar=True,
            output_dtype=torch.int64,
        )

        unique_atomic_numbers, positive_counts = torch.unique(
            atomic_numbers, sorted=True, return_counts=True
        )
        merge_conditioning = UMAMergeConditioning(
            atomic_numbers=tuple(int(value) for value in unique_atomic_numbers.tolist()),
            counts=tuple(int(value) for value in positive_counts.tolist()),
            charge=int(charge_values[0]),
            spin_multiplicity=int(spin_multiplicity[0]),
            task_index=int(task_index),
        )
        self._validate_merge_conditioning(self.config, merge_conditioning)
        charge_values = charge_values.to(torch.int32)
        spin_multiplicity = spin_multiplicity.to(torch.int32)
        coefficients = self.backbone.merge_coefficients(
            atomic_numbers, charge_values, spin_multiplicity, task_index
        ).squeeze(0)
        dense = UMAModel._build_representation(
            self.config,
            device=self.device,
            validate_inputs=self.validate_inputs,
            merge_conditioning=merge_conditioning,
        )
        dense._source_provenance = dict(self._source_provenance)

        with torch.no_grad():
            readout_slot = self._public_to_readout.index_select(0, task_index.reshape(1)).squeeze(0)
            transformed_parameters = {
                f"energy_readout.{name}": value
                for name, value in self.energy_readout.specialize_to(
                    dense.energy_readout, readout_slot
                ).items()
            }

            dense_modules = dict(dense.named_modules())
            for name, source_module in self.named_modules():
                if not isinstance(source_module, ExpertMixtureLinear):
                    continue
                target_module = dense_modules.get(name)
                if not isinstance(target_module, nn.Linear):
                    raise RuntimeError(f"merged UMA module {name!r} must be a dense linear layer")
                # Contract the FP32 expert bank in the route-major order used by UMA.
                transformed_parameters[f"{name}.weight"] = (
                    torch.einsum(
                        "eoi,re->roi",
                        source_module.weight.float(),
                        coefficients.float().unsqueeze(0),
                    )
                    .squeeze(0)
                    .contiguous()
                )
                if (source_module.bias is None) != (target_module.bias is None):
                    raise RuntimeError(f"merged UMA module {name!r} has incompatible bias")
                if source_module.bias is not None:
                    transformed_parameters[f"{name}.bias"] = source_module.bias

            source_parameters = dict(self.named_parameters())
            dense_parameters = dict(dense.named_parameters())
            unexpected_transforms = transformed_parameters.keys() - dense_parameters.keys()
            if unexpected_transforms:
                raise RuntimeError(
                    "UMA merge produced unexpected transformed parameters: "
                    f"{sorted(unexpected_transforms)}"
                )
            for name, parameter in dense_parameters.items():
                transformed = transformed_parameters.get(name)
                if transformed is not None:
                    source = transformed
                else:
                    source = source_parameters.get(name)
                    if source is None:
                        raise RuntimeError(
                            f"merged UMA parameter {name!r} has no source or typed transform"
                        )
                if source.shape != parameter.shape or source.dtype != parameter.dtype:
                    raise RuntimeError(
                        f"merged UMA parameter {name!r} has incompatible source state: "
                        f"{tuple(source.shape)} {source.dtype} vs "
                        f"{tuple(parameter.shape)} {parameter.dtype}"
                    )
                parameter.copy_(source)

            source_buffers = dict(self.named_buffers())
            for name, buffer in dense.named_buffers():
                source = source_buffers.get(name)
                if source is None:
                    raise RuntimeError(f"merged UMA buffer {name!r} has no source state")
                if source.shape != buffer.shape or source.dtype != buffer.dtype:
                    raise RuntimeError(
                        f"merged UMA buffer {name!r} has incompatible source state: "
                        f"{tuple(source.shape)} {source.dtype} vs "
                        f"{tuple(buffer.shape)} {buffer.dtype}"
                    )
                buffer.copy_(source)

        dense.eval()
        dense.requires_grad_(False)
        return dense


register_model_type(
    "uma",
    model_class=UMAModel,
    construction_type=UMAConstruction,
    construction_version=1,
)
