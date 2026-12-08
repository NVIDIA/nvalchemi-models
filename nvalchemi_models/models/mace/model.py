# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MACE-MPA-0 mapping core.

This module assembles the MACE-MPA-0 runtime exposed as :class:`MACEModel`.

The prepared core consumes canonical COO mappings and returns graph and atomic
energy mappings. Raw geometry and derivative execution use shared interfaces.

Reimplementation of MACE, developed using ACEsuit/mace source
as a reference: https://github.com/ACEsuit/mace.
Reference: Batatia et al., MACE: Higher Order Equivariant Message Passing
Neural Networks for Fast and Accurate Force Fields (2022),
https://arxiv.org/abs/2206.07697.
See docs/model_families.md#mace-citations for checkpoint-specific references
and .licenses/Third_party_attr_source.txt for upstream source provenance and retained notices.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import cuequivariance_torch as cuet
import torch
from torch import nn

from nvalchemi_models._runtime.graph_inputs import (
    skip_eager_validation,
)
from nvalchemi_models._runtime.model import (
    NativeModelBase,
    resolve_default_device,
)
from nvalchemi_models.execution import DerivativeSupport, TransformSupport, _OperationBinding
from nvalchemi_models.models._coo import _validate_prepared_coo_inputs
from nvalchemi_models.models.mace._layers import (
    EquivariantProductBasisBlock,
    RealAgnosticDensityInteractionBlock,
    RealAgnosticDensityResidualInteractionBlock,
    scalar_irreps,
)
from nvalchemi_models.models.mace._pair_potentials import CovalentRadiiPolynomialEnvelope
from nvalchemi_models.models.mace._readout import LinearReadoutBlock, NonLinearReadoutBlock
from nvalchemi_models.models.mace.checkpoint import (
    MACEConstruction,
)
from nvalchemi_models.models.mace.config import MACEConfig
from nvalchemi_models.nn._cueq.config import make_cueq_config
from nvalchemi_models.nn._embedding import SpeciesEmbedding
from nvalchemi_models.nn._energy import AtomicEnergyHead
from nvalchemi_models.nn._o3.irreps import Irrep, Irreps, spherical_harmonics_irreps
from nvalchemi_models.nn._pair_potentials import ZBLRepulsion
from nvalchemi_models.nn._radial.basis import BesselBasis
from nvalchemi_models.nn._radial.cutoffs import PolynomialCutoff
from nvalchemi_models.nn._radial.embedding import RadialEmbedding
from nvalchemi_models.nn._radial.transforms import AgnesiTransform
from nvalchemi_models.nn._species import SpeciesLookup
from nvalchemi_models.potentials import PotentialOutputs, PotentialRequest
from nvalchemi_models.registry import register_model_type
from nvalchemi_models.runners import make_predictor, make_training_runner
from nvalchemi_models.specs import (
    DirectOutput,
    ForcesFromEnergy,
    ModelSpec,
    NeighborSpec,
    RepresentationSpec,
    StressFromEnergy,
    TensorSpec,
)

__all__ = ("MACEModel", "make_spec")


@dataclass(frozen=True)
class _PreparedInputs:
    """Species and graph metadata shared by the MACE interaction stack.

    Attributes
    ----------
    atomic_numbers, species_index, product_species_index : torch.Tensor
        Atomic numbers and compact int32 indices used by the runtime.
    batch_idx : torch.Tensor
        Atom-to-system index for each node.
    num_graphs : int
        Number of graphs in the batch.
    """

    atomic_numbers: torch.Tensor
    species_index: torch.Tensor
    product_species_index: torch.Tensor
    batch_idx: torch.Tensor
    num_graphs: int


def make_spec(config: MACEConfig) -> ModelSpec:
    """Build the canonical prepared-input and output contract for MACE.

    Parameters
    ----------
    config : MACEConfig
        Configuration supplying the cutoff and species-order assumptions.

    Returns
    -------
    ModelSpec
        COO tensor contract with direct graph and atomic energies and
        energy-derived force and stress recipes.
    """
    tensors = {
        "atomic_numbers": TensorSpec(
            shape="[N]",
            native_dtype=torch.int32,
            convertible_dtypes=("int",),
            quantity="atomic_number",
            unit=None,
        ),
        "batch_idx": TensorSpec(
            shape="[N]",
            native_dtype=torch.int32,
            convertible_dtypes=("int",),
            quantity="system_index",
            unit=None,
        ),
        "batch_ptr": TensorSpec(
            shape="[B+1]",
            native_dtype=torch.int32,
            convertible_dtypes=("int",),
            quantity="atom_offset",
            unit=None,
        ),
        "edge_index": TensorSpec(
            shape="[2,E]",
            native_dtype=torch.int32,
            convertible_dtypes=("int",),
            quantity="atom_index",
            unit=None,
        ),
        "edge_vectors": TensorSpec(
            shape="[E,3]",
            native_dtype=torch.float32,
            quantity="receiver_minus_sender",
            unit="Angstrom",
        ),
        "edge_distances": TensorSpec(
            shape="[E]",
            native_dtype=torch.float32,
            quantity="edge_distance",
            unit="Angstrom",
        ),
    }
    return ModelSpec(
        representation=RepresentationSpec(
            name="ordinary",
            assumptions=("configured atomic-number order defines MACE species indexing",),
        ),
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
            {"atomic_numbers", "batch_idx", "batch_ptr", "edge_index", "edge_vectors"}
        ),
        optional_inputs=frozenset({"edge_distances"}),
        tensors=tensors,
        conditioning={},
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


class MACEModel(NativeModelBase):
    """MACE-MPA-0 model with a prepared COO mapping boundary.

    Its ordinary ``forward`` consumes ``atomic_numbers``, ``batch_idx``,
    ``batch_ptr``, ``edge_index[2,E]`` and ``edge_vectors[E,3]``; optional
    ``edge_distances[E]`` can supply cached norms. Raw geometry and derivatives
    use the shared runner factories.

    Parameters
    ----------
    config : MACEConfig
        The model configuration.
    device : torch.device or str or None, optional
        Target CUDA device; ``None`` selects the current CUDA device.
    validate_inputs : bool, optional
        Whether prepared-mapping calls enable optional eager value diagnostics.
        Shape, dtype, and device checks always run. Runners independently guard
        module modes and state metadata.

    """

    def __init__(
        self,
        config: MACEConfig,
        *,
        device: torch.device | str | None = None,
        validate_inputs: bool = False,
    ) -> None:
        """Build one MACE-MPA-0 model from a frozen configuration."""
        super().__init__(validate_inputs=validate_inputs, family_name="MACE")
        self._config = config
        self.model_dtype = torch.float32
        self._spec = make_spec(config)
        self._canonical_derivatives = DerivativeSupport(
            forward=True,
            input_adjoints=True,
            parameter_gradients=True,
            force_stress_parameter_gradients=True,
        )
        self._canonical_transforms = TransformSupport(
            dynamic_fx=True,
            compilation=True,
            halo=False,
            fullgraph_forward_required=True,
            fullgraph_derivatives_required=False,
        )
        build_device = resolve_default_device(device)
        if build_device.type != "cuda":
            raise RuntimeError("nvalchemi_models requires CUDA")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but torch.cuda.is_available() is false")
        self.cueq_config = make_cueq_config(dtype=self.model_dtype)
        self._build_modules(build_device)
        self.to(device=build_device, dtype=self.model_dtype)

    @property
    def spec(self) -> ModelSpec:
        """Return the immutable prepared-input and output-recipe contract.

        Returns
        -------
        ModelSpec
            MACE's prepared tensor mapping and direct/derived output contract.
        """
        return self._spec

    @property
    def canonical_derivatives(self) -> DerivativeSupport:
        """Return the canonical MACE derivative guarantees.

        Returns
        -------
        DerivativeSupport
            Declared support for input adjoints and parameter gradients through
            energy-derived forces and stress.
        """
        return self._canonical_derivatives

    @property
    def canonical_transforms(self) -> TransformSupport:
        """Return the canonical MACE execution-transform guarantees.

        Returns
        -------
        TransformSupport
            Declared FX, compilation, halo, and fullgraph capabilities.
        """
        return self._canonical_transforms

    def _build_execution_operations(
        self,
        *,
        mode: str,
        state: str,
        example_inputs: Mapping[str, torch.Tensor] | None,
    ) -> tuple[_OperationBinding, ...]:
        """Report the existing fused operations at the private binding paths.

        Parameters
        ----------
        mode : str
            Validated execution mode requested by prepared execution.
        state : str
            Live or specialized state ownership selected by prepared execution.
        example_inputs : mapping of str to torch.Tensor or None
            Optional examples available to private shape-dependent builders.

        Returns
        -------
        tuple of _OperationBinding
            One binding for each interaction ``conv_tp`` and product
            ``symmetric_contractions`` operation, preserving module paths and
            the original fused callable.

        Notes
        -----
        The canonical route selects each module unchanged. This builder does
        not choose or construct another numerical backend and does not mutate
        modules, operation layouts, or checkpoint state.
        """
        del mode, state, example_inputs
        bindings = []
        for index, interaction in enumerate(self.interactions):
            operation = interaction.conv_tp
            bindings.append(
                _OperationBinding(
                    path=f"interactions.{index}.conv_tp",
                    canonical_name=(f"{type(operation).__module__}.{type(operation).__qualname__}"),
                    canonical=operation,
                )
            )
        for index, product in enumerate(self.products):
            operation = product.symmetric_contractions
            bindings.append(
                _OperationBinding(
                    path=f"products.{index}.symmetric_contractions",
                    canonical_name=(f"{type(operation).__module__}.{type(operation).__qualname__}"),
                    canonical=operation,
                )
            )
        return tuple(bindings)

    def _prepare_optimized_execution(
        self, *, example_inputs: Mapping[str, torch.Tensor] | None
    ) -> nn.Module:
        """Prepare MACE packs on the runtime-owned captured snapshot only.

        Parameters
        ----------
        example_inputs : mapping of str to torch.Tensor or None
            Optional model-shape evidence. Atom-specific schedules are prepared
            later by each predictor, never installed globally on this snapshot.

        Returns
        -------
        torch.nn.Module
            Private owner of immutable MACE numerical packs.
        """
        from nvalchemi_models.models.mace._backends.fastf32.execution import (
            prepare_optimized_mace,
        )

        return prepare_optimized_mace(self, example_inputs=example_inputs)

    def make_predictor(
        self,
        example_batch: Mapping[str, torch.Tensor | int],
        request: PotentialRequest,
        *,
        compile_derivatives: bool = False,
        freeze_parameters: bool = True,
        auto_convert_inputs: bool = False,
    ) -> Callable[[Mapping[str, torch.Tensor | int]], PotentialOutputs]:
        """Build an inference callable for this model and request.

        Parameters
        ----------
        example_batch : mapping of str to torch.Tensor or int
            MACE graph inputs used to select the geometry mode. Raw runner input
            may provide ``num_systems`` as a Python integer.
        request : PotentialRequest
            Requested outputs: ``energy``, ``atomic_energies``, ``forces``,
            and/or ``stress``.
        compile_derivatives : bool, default=False
            Whether to compile requested geometry-derivative calculations.
        freeze_parameters : bool, default=True
            Freeze parameters in place before preparing prediction. Pass ``False``
            to preserve current trainability. Module modes are preserved.
        auto_convert_inputs : bool, default=False
            Whether to enable explicitly declared input shape and dtype
            conversions before prediction.

        Returns
        -------
        Callable
            Predictor accepting compatible geometry inputs and returning only
            requested outputs: energy ``[B,1]`` and atomic energies ``[N]`` in
            float64 eV, forces ``[N,3]`` in eV/Angstrom, and stress ``[B,3,3]`` in
            eV/Angstrom^3. Predictor outputs are detached and do not populate
            parameter ``.grad`` fields.

        Raises
        ------
        ValueError
            If supplied ``edge_distances`` accompany energy-derived forces or
            stress when ``compile_derivatives=True``.
        RuntimeError
            If derivative prediction is attempted in ``torch.inference_mode()``,
            or guarded module modes or state metadata become incompatible.

        Notes
        -----
        Structural, geometry, mode, and state-metadata guards run on every call;
        ``validate_inputs=True`` additionally enables value diagnostics. The
        factory preserves module modes and freezes parameters in place by default.
        Pass ``freeze_parameters=False`` to preserve trainability. Choose
        those, the device, model structure, and geometry mode before construction.
        Compatible parameter or buffer identity replacement rebuilds this
        predictor against the current model; in-place numeric updates and
        supported batch sizes remain live.

        The default independent-COO route uses supplied ``edge_distances`` as
        provided and preserves a caller graph connected to ``edge_vectors`` for
        repeated calls. Complete derivative capture rejects supplied distances
        for energy-derived forces or stress. Form those distances inside the
        ``forward`` passed to :func:`nvalchemi_models.compilation.compile_calculation`.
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
        example_batch: Mapping[str, torch.Tensor | int],
        request: PotentialRequest,
        *,
        auto_convert_inputs: bool = False,
    ) -> Callable[[Mapping[str, torch.Tensor | int]], PotentialOutputs]:
        """Build a compiled runner for requested parameter-training outputs.

        Parameters
        ----------
        example_batch : mapping of str to torch.Tensor or int
            MACE graph inputs used to select geometry mode and compile the runner.
            Raw runner input may provide ``num_systems`` as a Python integer.
        request : PotentialRequest
            Requested outputs: ``energy``, ``atomic_energies``, ``forces``,
            and/or ``stress``.
        auto_convert_inputs : bool, default=False
            Whether to enable explicitly declared input shape and dtype
            conversions before training calls.

        Returns
        -------
        Callable
            Training runner returning only requested outputs: energy ``[B,1]``
            and atomic energies ``[N]`` in float64 eV, forces ``[N,3]`` in
            eV/Angstrom, and stress ``[B,3,3]`` in eV/Angstrom^3. Outputs retain
            parameter-gradient graphs.

        Raises
        ------
        RuntimeError
            If constructed or called inside ``torch.inference_mode()``, or if a
            guarded module mode or state metadata changes before the callable
            is used.
        ValueError
            If supplied ``edge_distances`` accompany energy-derived forces or
            stress in this complete geometry/model/derivative calculation.

        Notes
        -----
        The runner does not change module modes or parameter trainability. Choose
        them, the device, model structure, and geometry mode before construction.
        Module-mode and state-metadata guards run on every call;
        ``validate_inputs=True`` additionally enables value diagnostics. In-place
        parameter and buffer updates and supported batch sizes remain live.
        Omit supplied ``edge_distances`` for energy-derived forces or stress;
        instead form them inside the ``forward`` passed to
        :func:`nvalchemi_models.compilation.compile_calculation`. Energy-only
        requests may use supplied distances. Geometry preparation does not
        mutate caller inputs. Construction and calls support ``torch.no_grad()``.
        """
        return make_training_runner(
            self,
            example_batch,
            request,
            auto_convert_inputs=auto_convert_inputs,
        )

    def save_checkpoint(self, path: str | Path) -> None:
        """Save this model through the shared native checkpoint codec.

        Parameters
        ----------
        path : str or pathlib.Path
            Destination for the native safetensors checkpoint.

        Returns
        -------
        None
        """
        from nvalchemi_models.registry import save_model

        save_model(self, path)

    def export_construction(self) -> MACEConstruction:
        """Return the typed construction record for this model configuration.

        Returns
        -------
        MACEConstruction
            Immutable, versioned construction data sufficient to rebuild this
            model before its registered parameter and buffer values are loaded.
        """
        return MACEConstruction(config=self.config)

    @classmethod
    def from_construction(
        cls,
        construction: MACEConstruction,
        *,
        device: torch.device | str | None = None,
        validate_inputs: bool = False,
    ) -> MACEModel:
        """Construct a MACE model from its typed native construction record.

        Parameters
        ----------
        construction : MACEConstruction
            Validated versioned configuration used to create the model modules
            and their default buffers.
        device : torch.device, str, or None, default=None
            Device for model construction. ``None`` preserves the model's
            default construction device.
        validate_inputs : bool, default=False
            Whether optional eager input-value diagnostics are enabled.

        Returns
        -------
        MACEModel
            Newly initialized model with the supplied construction semantics.
            Checkpoint or specialized-execution state copying is performed by the
            caller after construction.

        Raises
        ------
        TypeError
            If ``construction`` is not a ``MACEConstruction`` record.
        """
        if type(construction) is not MACEConstruction:
            raise TypeError("MACE construction must be a MACEConstruction record")
        return cls(construction.config, device=device, validate_inputs=validate_inputs)

    def _build_modules(self, device: torch.device) -> None:
        """Construct all submodules and buffers from ``self.config``.

        Parameters
        ----------
        device : torch.device
            CUDA device used for model buffers and cuEquivariance module setup.
        """
        config = self.config
        elements = config.atomic_numbers
        num_elements = len(elements)
        hidden = Irreps.parse(config.hidden_irreps)
        scalar_count = hidden.count(Irrep(ell=0, p=1))
        node_feats_irreps = scalar_irreps(scalar_count)
        # MACE-MPA-0 fixes its edge spherical-harmonic expansion at l=3.
        # It is independent of the channels retained in ``hidden_irreps``;
        # deriving it from the latter silently changes the radial tensor-product
        # topology (for example MPA-0's 128x0e+128x1o checkpoint still has l=3
        # edge features).
        edge_lmax = 3
        sh_irreps = spherical_harmonics_irreps(edge_lmax)
        num_features = scalar_count
        interaction_irreps = (sh_irreps * scalar_irreps(num_features)).simplify()
        radial_mlp = list(config.radial_mlp_hidden_channels)
        correlation_value = int(config.correlation)
        correlations = [correlation_value] * int(config.num_interactions)

        self.species_lookup = SpeciesLookup(elements, validate_inputs=self.validate_inputs).to(
            device=device
        )
        self.register_buffer(
            "atomic_numbers",
            torch.tensor(elements, dtype=torch.int32, device=device),
        )
        self.register_buffer(
            "cutoff",
            torch.tensor(float(config.cutoff), dtype=self.model_dtype, device=device),
        )

        self.node_embedding = SpeciesEmbedding(
            num_species=num_elements, output_width=node_feats_irreps.dim
        )
        self.energy_head = AtomicEnergyHead(
            atomic_numbers=elements,
            scale=config.energy_scale,
            bias=(config.atomic_energy_bias,) * num_elements,
            bias_layout="atomic_number",
            reference=(tuple(config.self_atomic_energies) if config.self_atomic_energies else None),
            reference_layout="atomic_number",
        )
        if config.pair_repulsion:
            self.pair_repulsion_fn = ZBLRepulsion(
                envelope=CovalentRadiiPolynomialEnvelope(
                    config.cutoff_exponent, dtype=self.model_dtype
                ),
                scale=1.0,
                dtype=self.model_dtype,
            )

        cutoff_order = config.cutoff_exponent
        self.radial_embedding = RadialEmbedding(
            BesselBasis(
                cutoff=float(config.cutoff),
                num_basis=int(config.num_radial_basis),
                dtype=self.model_dtype,
            ),
            PolynomialCutoff(
                cutoff=float(config.cutoff), order=cutoff_order, dtype=self.model_dtype
            ),
            transform=(
                AgnesiTransform(dtype=self.model_dtype)
                if config.distance_transform == "Agnesi"
                else None
            ),
            apply_cutoff=True,
        )
        self.spherical_harmonics = cuet.SphericalHarmonics(
            list(range(edge_lmax + 1)),
            normalize=True,
            device=device,
            method=self.cueq_config.spherical_harmonics_method,
        )

        readout_mlp_irreps = Irreps.parse("16x0e")
        edge_feats_irreps = Irreps.parse(f"{config.num_radial_basis}x0e")

        def _make_final_readout(in_irreps: Irreps) -> nn.Module:
            """Create MPA-0's fixed non-linear scalar readout.

            Parameters
            ----------
            in_irreps : Irreps
                Input feature irreducible representations.

            Returns
            -------
            torch.nn.Module
                Final one-channel MACE readout block.
            """
            return NonLinearReadoutBlock(
                in_irreps,
                readout_mlp_irreps,
                "silu",
                Irreps.parse("1x0e"),
                self.cueq_config,
            )

        self.interactions = nn.ModuleList()
        self.products = nn.ModuleList()
        self.readouts = nn.ModuleList()

        for layer_idx in range(config.num_interactions):
            is_first = layer_idx == 0
            is_final = layer_idx == config.num_interactions - 1
            if is_final:
                hidden_irreps_out = scalar_irreps(scalar_count)
            elif is_first and config.num_interactions == 1:
                mul, ir = hidden.items[0]
                hidden_irreps_out = Irreps([(mul, ir)])
            else:
                hidden_irreps_out = hidden

            input_irreps = node_feats_irreps if is_first else hidden
            target_irreps = interaction_irreps
            interaction_type = (
                RealAgnosticDensityInteractionBlock
                if is_first
                else RealAgnosticDensityResidualInteractionBlock
            )
            interaction = interaction_type(
                Irreps.parse(f"{num_elements}x0e"),
                input_irreps,
                sh_irreps,
                edge_feats_irreps,
                target_irreps,
                hidden_irreps_out,
                float(config.avg_num_neighbors),
                None,
                radial_mlp,
                self.cueq_config,
            )
            self.interactions.append(interaction)
            self.products.append(
                EquivariantProductBasisBlock(
                    target_irreps,
                    hidden_irreps_out,
                    correlations[layer_idx],
                    True,
                    num_elements,
                    False,
                    self.cueq_config,
                )
            )
            if is_final:
                self.readouts.append(_make_final_readout(hidden_irreps_out))
            else:
                self.readouts.append(
                    LinearReadoutBlock(
                        hidden_irreps_out,
                        Irreps.parse("1x0e"),
                        self.cueq_config,
                    )
                )

    def _prepare_inputs(
        self,
        atomic_numbers: torch.Tensor,
        batch_idx: torch.Tensor,
        num_graphs: int,
    ) -> _PreparedInputs:
        """Build compact species indices and retain graph reduction metadata.

        Parameters
        ----------
        atomic_numbers : torch.Tensor, shape (N,)
            Atomic numbers used to select each node's configured species row.
        batch_idx : torch.Tensor, shape (N,)
            System assignment for each atom.
        num_graphs : int
            Number of graph energy outputs in this batch.

        Returns
        -------
        _PreparedInputs
            Compact species indices and the graph assignments used by layers and
            the atomic-energy reduction.
        """
        species_index = self.species_lookup(atomic_numbers)
        product_species_index = species_index
        return _PreparedInputs(
            atomic_numbers=atomic_numbers,
            species_index=species_index,
            product_species_index=product_species_index,
            batch_idx=batch_idx,
            num_graphs=num_graphs,
        )

    def _forward_impl(
        self,
        edge_index: torch.Tensor,
        prepared: _PreparedInputs,
        edge_vectors: torch.Tensor,
        edge_distances: torch.Tensor | None = None,
        operation_table: Mapping[str, Callable[..., torch.Tensor]] | None = None,
        *,
        _fastf32_system_plan: object | None = None,
        _fastf32_exact_rows: int | None = None,
        _fastf32_pair_features: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the full message-passing forward pass and energy assembly.

        Parameters
        ----------
        edge_index : torch.Tensor
            Edge index of shape ``(2, num_edges)``.
        prepared : _PreparedInputs
            Species indices and graph metadata prepared by :meth:`_prepare_inputs`.
        edge_vectors : torch.Tensor
            Edge displacement vectors of shape ``(num_edges, 3)``.
        edge_distances : torch.Tensor or None, optional
            Edge lengths; computed from ``edge_vectors`` when ``None``.
        operation_table : mapping of str to callable or None, optional
            Invocation-local replacements keyed by private MACE operation path.
            Missing paths preserve the original fused operation.
        _fastf32_system_plan : object or None, optional
            Private indexed-skip schedules owned by the calling predictor.
        _fastf32_exact_rows : int or None, optional
            Fixed atom extent authenticated by that system plan.
        _fastf32_pair_features : bool, default False
            Compute features only on the representative half of authenticated
            reciprocal edges. Canonical callers never set this private option.

        Returns
        -------
        node_energy : torch.Tensor
            Per-node energy of shape ``(num_nodes,)``.
        total_energy : torch.Tensor
            Per-graph energy of shape ``(num_graphs,)``.

        Notes
        -----
        The table is forwarded explicitly to interaction and product blocks. It
        is never assigned to model state, and all canonical layouts and
        checkpoint keys remain unchanged.
        """
        if _fastf32_system_plan is None:
            if _fastf32_exact_rows is not None or _fastf32_pair_features:
                raise RuntimeError("optimized features require an authenticated system plan")
            skip_plans = (None,) * len(self.interactions)
        else:
            if _fastf32_exact_rows != _fastf32_system_plan.rows:
                raise RuntimeError("optimized row extent does not match the system plan")
            skip_plans = _fastf32_system_plan.bound_skips
            if len(skip_plans) != len(self.interactions):
                raise RuntimeError("the optimized predictor has an incomplete indexed-skip plan")
        feature_edges = edge_index
        feature_vectors = edge_vectors
        feature_distances = edge_distances
        if _fastf32_pair_features:
            pairs = edge_index.shape[1] // 2
            feature_edges = edge_index[:, :pairs]
            feature_vectors = edge_vectors[:pairs]
            if edge_distances is not None:
                feature_distances = edge_distances[:pairs]
        if feature_distances is None:
            feature_distances = torch.linalg.vector_norm(feature_vectors, dim=1)
        lengths = feature_distances.unsqueeze(-1).to(dtype=self.model_dtype)
        edge_attrs = self.spherical_harmonics(feature_vectors)
        edge_feats, cutoff = self.radial_embedding(lengths, prepared.atomic_numbers, feature_edges)
        node_feats = self.node_embedding(prepared.species_index)

        node_es_list: list[torch.Tensor] = []
        node_feats_list: list[torch.Tensor] = []
        for index, (interaction, product, skip_plan) in enumerate(
            zip(self.interactions, self.products, skip_plans, strict=True)
        ):
            optimized_options = {}
            if _fastf32_system_plan is not None:
                optimized_options = {
                    "_fastf32_skip_plan": skip_plan,
                    "_fastf32_exact_rows": _fastf32_exact_rows,
                    "_fastf32_pair_features": _fastf32_pair_features,
                }
            node_feats, sc = interaction(
                species_index=prepared.species_index,
                node_feats=node_feats,
                edge_attrs=edge_attrs,
                edge_feats=edge_feats,
                edge_index=edge_index,
                cutoff=cutoff,
                operation_table=operation_table,
                operation_path=f"interactions.{index}.conv_tp",
                **optimized_options,
            )
            node_feats = product(
                node_feats=node_feats,
                sc=sc,
                species_index=prepared.product_species_index,
                operation_table=operation_table,
                operation_path=f"products.{index}.symmetric_contractions",
            )
            node_feats_list.append(node_feats)

        for readout_idx, readout in enumerate(self.readouts):
            feat_idx = -1 if len(self.readouts) == 1 else readout_idx
            node_es = readout(node_feats_list[feat_idx])
            if node_es.ndim == 1:
                node_es = node_es.unsqueeze(-1)
            node_es_list.append(node_es.squeeze(-1))

        network_node_energy = torch.sum(torch.stack(node_es_list, dim=0), dim=0)
        pair_lengths = (
            torch.cat((lengths, lengths), dim=0)
            if _fastf32_pair_features and self.config.pair_repulsion
            else lengths
        )
        pair_node_energy = (
            self.pair_repulsion_fn(pair_lengths.squeeze(-1), prepared.atomic_numbers, edge_index)
            if self.config.pair_repulsion
            else None
        )
        return self.energy_head.atomic_and_total_energy(
            network_node_energy,
            prepared.atomic_numbers,
            prepared.batch_idx,
            prepared.num_graphs,
            atomic_energy_offset=pair_node_energy,
        )

    def validate_prepared_inputs(
        self, inputs: Mapping[str, torch.Tensor], *, check_values: bool = False
    ) -> None:
        """Validate a canonical prepared mapping before the MACE core runs.

        Parameters
        ----------
        inputs : mapping of str to torch.Tensor
            Required fields are ``atomic_numbers`` ``int32 [N]``, ``batch_idx``
            ``int32 [N]``, ``batch_ptr`` ``int32 [B+1]``, ``edge_index``
            ``int32 [2,E]``, and ``edge_vectors`` ``float32 [E,3]``. Optional
            ``edge_distances`` is ``float32 [E]``.
        check_values : bool, default=False
            Whether to validate atom membership, graph grouping, edge bounds,
            finite geometry, and optional distance agreement outside tracing.

        Raises
        ------
        TypeError
            If ``inputs`` is not a mapping or one of its values is not a tensor.
        ValueError
            If declared keys, shapes, dtypes, devices, or enabled value checks
            violate the prepared MACE contract.

        Notes
        -----
        Structural checks are unconditional. Value diagnostics do not extract
        tensor scalars during symbolic capture and remain opt-in through
        ``check_values``.
        """

        def validate_family_execution() -> None:
            self._validate_execution(inputs)
            if check_values and not skip_eager_validation():
                atomic_numbers = inputs["atomic_numbers"]
                if atomic_numbers.numel() and bool((atomic_numbers <= 0).any()):
                    raise ValueError("atomic_numbers must contain positive atomic numbers")
                allowed_atomic_numbers = torch.tensor(
                    self.config.atomic_numbers,
                    dtype=torch.int32,
                    device=atomic_numbers.device,
                )
                if atomic_numbers.numel() and not bool(
                    torch.isin(atomic_numbers, allowed_atomic_numbers).all()
                ):
                    raise ValueError("atomic number is not present in config.atomic_numbers")

        _validate_prepared_coo_inputs(
            inputs,
            family="MACE",
            required_inputs=self.spec.required_inputs,
            optional_inputs=self.spec.optional_inputs,
            check_values=check_values,
            validate_execution=validate_family_execution,
        )

    def forward(
        self,
        inputs: Mapping[str, torch.Tensor],
        *,
        halo: object | None = None,
    ) -> PotentialOutputs:
        """Evaluate prepared COO tensors and return direct MACE energy outputs.

        Parameters
        ----------
        inputs : mapping of str to torch.Tensor
            Canonical prepared tensors accepted by :meth:`validate_prepared_inputs`.
        halo : object or None, keyword-only
            Optional distributed execution context. MACE does not support halo
            execution and rejects non-``None`` values.

        Returns
        -------
        PotentialOutputs
            Insertion-ordered ``energy`` ``float64 [B,1]`` and
            ``atomic_energies`` ``float64 [N]`` in eV. These are direct values;
            shared runners derive forces and stress from energy.

        Raises
        ------
        TypeError
            If ``inputs`` is not a tensor mapping.
        ValueError
            If the mapping violates the MACE contract or ``halo`` is provided.

        Notes
        -----
        ``edge_index[0]`` is the sender and ``edge_index[1]`` the receiver.
        ``edge_vectors`` are receiver minus sender in Angstrom. No raw positions,
        cell or image shifts are accepted by this prepared core; use a shared
        runner or :func:`nvalchemi_models.geometry.coo_geometry` to prepare them.
        """
        return self._forward_with_operations(inputs, operation_table=None, halo=halo)

    def _forward_with_operations(
        self,
        inputs: Mapping[str, torch.Tensor],
        *,
        operation_table: Mapping[str, Callable[..., torch.Tensor]] | None,
        halo: object | None = None,
    ) -> PotentialOutputs:
        """Evaluate prepared tensors with an invocation-local operation table.

        Parameters
        ----------
        inputs : mapping of str to torch.Tensor
            Canonical prepared tensors for atomic numbers, graph indices,
            graph pointers, COO edges and edge vectors; optional edge distances
            are recomputed from vectors when absent.
        operation_table : mapping of str to callable or None
            Prepared execution's path-to-operation bindings. The table is
            invocation-local and is not installed on this model. ``None`` uses
            each original fused operation.
        halo : object or None, keyword-only
            Optional distributed context. MACE rejects non-``None`` values.

        Returns
        -------
        PotentialOutputs
            Ordered ``energy`` with shape ``[B,1]`` and ``atomic_energies``
            with shape ``[N]``, both in eV and the model's canonical dtype.

        Raises
        ------
        TypeError
            If ``inputs`` is not a tensor mapping.
        ValueError
            If prepared inputs violate the MACE contract or ``halo`` is not
            ``None``.

        Notes
        -----
        Missing operation paths use the original fused methods. Passing this
        table does not replace modules, alter layouts, or change checkpoint
        keys.
        """
        if halo is not None:
            raise ValueError("MACE canonical execution does not support halo contexts")
        self.validate_prepared_inputs(inputs, check_values=self.validate_inputs)
        atomic_numbers = inputs["atomic_numbers"]
        batch_idx = inputs["batch_idx"]
        batch_ptr = inputs["batch_ptr"]
        edge_index = inputs["edge_index"]
        edge_vectors = inputs["edge_vectors"]
        edge_distances = inputs.get("edge_distances")
        if edge_distances is None:
            edge_distances = torch.linalg.vector_norm(edge_vectors, dim=1)
        prepared = self._prepare_inputs(atomic_numbers, batch_idx, batch_ptr.shape[0] - 1)
        atomic_energy, total_energy = self._forward_impl(
            edge_index,
            prepared,
            edge_vectors,
            edge_distances,
            operation_table=operation_table,
        )
        return {"energy": total_energy.unsqueeze(-1), "atomic_energies": atomic_energy}

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        device: torch.device | str | None = None,
        validate_inputs: bool = False,
    ) -> MACEModel:
        """Load a native nvalchemi_models checkpoint into a ready-to-use model.

        Parameters
        ----------
        path : str or pathlib.Path
            Path to a ``.safetensors`` native checkpoint.
        device : torch.device or str or None, optional
            Target device; ``None`` selects the current CUDA device.
        validate_inputs : bool, optional
            Whether prepared-mapping calls enable optional eager value
            diagnostics. Structural and execution guards remain unconditional.

        Returns
        -------
        MACEModel
            The loaded model in eval mode.

        """
        from nvalchemi_models.registry import _load_registered_model

        return _load_registered_model(
            path,
            device=device,
            validate_inputs=validate_inputs,
            expected_model_type=cls,
        )


register_model_type(
    "mace",
    model_class=MACEModel,
    construction_type=MACEConstruction,
    construction_version=1,
)
