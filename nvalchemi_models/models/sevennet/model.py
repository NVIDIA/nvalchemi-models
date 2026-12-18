# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SevenNet energy model with shared equivariant components.

Reimplementation of SevenNet, developed using the upstream
source from MDIL, Seoul National University, as a reference:
https://github.com/MDIL-SNU/SevenNet.
Reference: Park et al., Scalable Parallel Algorithm for Graph Neural Network
Interatomic Potentials in Molecular Dynamics Simulations (2024),
https://doi.org/10.1021/acs.jctc.4c00190.
See docs/model_families.md#sevennet-citations for variant-specific references
and .licenses/Third_party_attr_source.txt for upstream source provenance and retained notices.
"""

from __future__ import annotations

__all__ = ("SevenNetModel", "make_spec")

from collections.abc import Callable, Mapping
from pathlib import Path

import cuequivariance as cue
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
from nvalchemi_models.execution import DerivativeSupport, TransformSupport
from nvalchemi_models.models._coo import _validate_prepared_coo_inputs
from nvalchemi_models.models.sevennet._conditioning import modal_one_hot
from nvalchemi_models.models.sevennet._cueq import SevenNetO3
from nvalchemi_models.models.sevennet._layers import SevenNetInteractionBlock
from nvalchemi_models.models.sevennet.checkpoint import (
    SevenNetConstruction,
)
from nvalchemi_models.models.sevennet.config import SevenNetConfig
from nvalchemi_models.nn._cueq.config import make_cueq_config
from nvalchemi_models.nn._cueq.ops import make_equivariant_linear
from nvalchemi_models.nn._embedding import SpeciesEmbedding
from nvalchemi_models.nn._energy import AtomicEnergyHead
from nvalchemi_models.nn._o3.irreps import Irrep, Irreps
from nvalchemi_models.nn._radial.basis import BesselBasis
from nvalchemi_models.nn._radial.cutoffs import make_cutoff
from nvalchemi_models.nn._radial.embedding import RadialEmbedding
from nvalchemi_models.nn._species import SpeciesLookup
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


def make_spec(config: SevenNetConfig) -> ModelSpec:
    """Build the canonical raw-to-prepared SevenNet tensor and output contract.

    Parameters
    ----------
    config : SevenNetConfig
        Configuration determining the single-task or scalar task-selector route.

    Returns
    -------
    ModelSpec
        Required canonical COO inputs, optional precomputed distances, direct
        energy outputs, and energy-derived force/stress recipes.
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
    required = {
        "atomic_numbers",
        "batch_idx",
        "batch_ptr",
        "edge_index",
        "edge_vectors",
    }
    conditioning: dict[str, ConditioningSpec] = {}
    if config.is_multimodal:
        tensors["task_index"] = TensorSpec(
            shape="[]",
            native_dtype=torch.int32,
            convertible_dtypes=("int",),
            quantity="task_selector",
            unit=None,
        )
        required.add("task_index")
        conditioning["task_index"] = ConditioningSpec(
            meaning="SevenNet scalar task selector",
            omission="forbidden",
            domain=f"integer task index in [0, {config.num_tasks})",
        )
    return ModelSpec(
        representation=RepresentationSpec(
            name="multimodal" if config.is_multimodal else "ordinary",
            assumptions=(
                ("one live scalar task selector per invocation",)
                if config.is_multimodal
                else ("single-task model",)
            ),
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
        required_inputs=frozenset(required),
        optional_inputs=frozenset({"edge_distances"}),
        tensors=tensors,
        conditioning=conditioning,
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


class SevenNetModel(NativeModelBase):
    """SevenNet potential over a prepared COO graph.

    Parameters
    ----------
    config : SevenNetConfig
        Validated architecture, species, and task settings.
    device : torch.device or str, optional
        Device for model construction. ``None`` selects current CUDA; explicit
        CPU, CUDA, or meta devices are supported.
    validate_inputs : bool, optional
        Whether raw forward calls perform eager structural and value validation.
        Defaults to ``False``.
    """

    def __init__(
        self,
        config: SevenNetConfig,
        *,
        device: torch.device | str | None = None,
        validate_inputs: bool = False,
    ) -> None:
        """Initialize SevenNet from ``config`` on the current CUDA device by default.

        Pass an explicit CPU, CUDA, or meta device to select another supported
        construction target.
        """
        super().__init__(validate_inputs=validate_inputs, family_name="SevenNet")
        requested_device = resolve_default_device(device)
        if requested_device.type not in {"cpu", "cuda", "meta"}:
            raise ValueError("SevenNetModel device must be CPU, CUDA, or meta")

        self._config = config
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
        self.cueq_config = make_cueq_config(
            torch.float32,
            layout="mul_ir",
            group=SevenNetO3 if config.is_parity else cue.SO3,
        )
        self.species_lookup = SpeciesLookup(
            config.atomic_numbers,
            reserve_zero=0 in config.atomic_numbers,
            validate_inputs=self.validate_inputs,
        )
        hidden_irreps = Irreps.parse(config.hidden_irreps)
        if config.manual_irreps:
            stage_irreps = tuple(Irreps.parse(irrep) for irrep in config.manual_irreps)
        else:
            scalar_irreps = Irreps.parse(f"{config.hidden_channels}x0e")
            stage_irreps = (
                scalar_irreps,
                *((hidden_irreps,) * (config.num_interactions - 1)),
                scalar_irreps,
            )
        input_irreps = stage_irreps[0]
        if any(irrep.ell != 0 for _, irrep in input_irreps.items):
            raise ValueError("SevenNet node embedding requires scalar input irreps")
        self.node_embedding = SpeciesEmbedding(
            num_species=len(config.atomic_numbers), output_width=input_irreps.dim
        )
        if config.lmax_edge < 0:
            raise ValueError("max_ell must be non-negative")
        self.spherical_harmonics = cuet.SphericalHarmonics(
            list(range(config.lmax_edge + 1)),
            normalize=True,
            device=requested_device,
            method=self.cueq_config.spherical_harmonics_method,
        )
        self.radial_embedding = RadialEmbedding(
            BesselBasis(
                config.cutoff,
                config.num_radial_basis,
                trainable=True,
                prefactor=2.0 / config.cutoff,
            ),
            make_cutoff(config.cutoff_function, config.cutoff),
        )
        interactions: list[nn.Module] = []
        layer_input = input_irreps
        edge_irreps = Irreps(
            [
                (
                    1,
                    Irrep(
                        ell,
                        1 if not config.is_parity or ell % 2 == 0 else -1,
                    ),
                )
                for ell in range(config.lmax_edge + 1)
            ]
        )
        for interaction_index in range(config.num_interactions):
            layer_output = stage_irreps[interaction_index + 1]
            interactions.append(
                SevenNetInteractionBlock(
                    layer_input,
                    edge_irreps,
                    layer_output,
                    radial_channels=config.num_radial_basis,
                    num_species=len(config.atomic_numbers),
                    self_connection_type=config.self_connection_types[interaction_index],
                    cueq_config=self.cueq_config,
                    denominator=config.conv_denominators[interaction_index],
                    train_denominator=config.train_denominator,
                    num_tasks=config.num_tasks,
                    use_modal_self_inter_intro=config.use_modal_self_inter_intro,
                    use_modal_self_inter_outro=config.use_modal_self_inter_outro,
                )
            )
            layer_input = layer_output
        self.interactions = nn.ModuleList(interactions)
        readout_hidden_irreps = Irreps([(layer_input.dim // 2, Irrep(0, 1))])
        task_irreps = Irreps([(config.num_tasks, Irrep(0, 1))])
        energy_readout_hidden_input = (
            Irreps([*layer_input.items, *task_irreps.items])
            if config.use_modal_output_block
            else layer_input
        )
        self.energy_readout_hidden = make_equivariant_linear(
            energy_readout_hidden_input,
            readout_hidden_irreps,
            cueq_config=self.cueq_config,
        )
        self.energy_readout = make_equivariant_linear(
            readout_hidden_irreps,
            Irreps.parse("1x0e"),
            cueq_config=self.cueq_config,
        )
        bias_values = torch.as_tensor(config.atomic_energy_bias, dtype=torch.float32)
        bias = (
            config.atomic_energy_bias
            if config.train_atomic_energy_bias or bool(torch.any(bias_values != 0))
            else None
        )
        self.energy_head = AtomicEnergyHead(
            atomic_numbers=config.atomic_numbers,
            num_tasks=config.num_tasks,
            scale=config.energy_scale,
            scale_layout=config.energy_scale_layout,
            bias=bias,
            bias_layout=config.atomic_energy_bias_layout,
            train_scale=config.train_energy_scale,
            train_bias=config.train_atomic_energy_bias,
        )
        self.to(device=requested_device, dtype=torch.float32)

    @property
    def spec(self) -> ModelSpec:
        """Return the immutable canonical prepared-input and output contract."""
        return self._spec

    @property
    def canonical_derivatives(self) -> DerivativeSupport:
        """Return tested derivative support for the canonical SevenNet route."""
        return self._canonical_derivatives

    @property
    def canonical_transforms(self) -> TransformSupport:
        """Return tested transform support for the canonical SevenNet route."""
        return self._canonical_transforms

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
            Canonical graph tensors used to select geometry and task modes. The
            optional ``num_systems`` sizing value may be a Python integer.
        request : PotentialRequest
            Requested outputs: ``energy``, ``atomic_energies``, ``forces``,
            and/or ``stress``.
        compile_derivatives : bool, default=False
            Whether to compile requested geometry-derivative calculations.
        freeze_parameters : bool, default=True
            Freeze parameters in place before preparing prediction. Pass ``False``
            to preserve current trainability. Module modes are preserved.
        auto_convert_inputs : bool, default=False
            Enable only input conversions declared by the model specification.

        Returns
        -------
        Callable
            Callable accepting compatible canonical SevenNet batches and
            returning only requested outputs: energy ``float64 [B,1]`` and
            atomic energies ``float64 [N]`` in eV, forces ``[N,3]`` in
            eV/Angstrom, and stress ``[B,3,3]`` in eV/Angstrom^3.

        Raises
        ------
        ValueError
            If supplied distances accompany energy-derived forces or stress
            when ``compile_derivatives=True``.

        Notes
        -----
        Model weights and geometry calculations use float32. Choose module
        modes, device, model structure, and geometry representation before
        construction. The factory preserves module modes and freezes parameters
        by default; pass ``freeze_parameters=False`` to preserve trainability.
        Rebuild after changing them. On the default independent
        COO route, supplied ``edge_distances`` are used as provided, and a
        caller graph connected to ``edge_vectors`` is retained across calls.
        A predictor with ``compile_derivatives=True`` rejects supplied
        distances when forces or stress are derived from energy; omit them so
        the ``forward`` passed to ``compile_calculation`` forms distances from
        its live vectors. Calls always reject incompatible geometry and stress
        inputs, and check task selector presence, type, shape, and device. Mode
        and state-metadata changes are rejected on every call. Replacing
        parameter or buffer tensor
        identities with compatible state metadata rebuilds the compiled runner
        against the live model before the next call. With
        ``validate_inputs=True``, task-range/value diagnostics are also enabled.
        In-place numeric updates, task values, and supported batch sizes remain
        live.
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
            Canonical graph tensors used to select geometry and task modes. The
            optional ``num_systems`` sizing value may be a Python integer.
        request : PotentialRequest
            Requested outputs: ``energy``, ``atomic_energies``, ``forces``,
            and/or ``stress``.

        auto_convert_inputs : bool, default=False
            Enable only input conversions declared by the model specification.

        Returns
        -------
        Callable
            Callable accepting canonical SevenNet batches. Its mapping
            contains only requested values: energy ``[B, 1]`` and atomic
            energies ``[N]`` in float64 eV, forces ``[N, 3]`` in eV/Angstrom,
            and stress ``[B, 3, 3]`` in eV/Angstrom^3. Outputs retain
            parameter-gradient graphs.

        Raises
        ------
        ValueError
            If supplied ``edge_distances`` accompany energy-derived forces or
            stress in this complete geometry/model/derivative route.

        RuntimeError
            If constructed or called inside ``torch.inference_mode()``, or if a
            guarded module mode or state metadata changes before the callable
            is used.

        Notes
        -----
        Training uses a complete geometry/model/derivative calculation.
        Omit supplied ``edge_distances`` for energy-derived forces or stress;
        the ``forward`` passed to ``compile_calculation`` computes them from
        live edge vectors. Energy-only requests may use supplied distances.
        The factory does not change module modes or parameter trainability.
        Only requested geometry derivatives are computed. Nonperiodic energy/force
        training needs no cell; stress requires compatible cell geometry.
        Construction and calls support ``torch.no_grad()``. Choose module
        modes, device, model structure, and geometry representation before construction;
        rebuild after changing them. Calls always reject incompatible geometry
        and stress inputs, and check task selector presence, type, shape, and
        device. Module-mode and state-metadata checks run on every call.
        ``validate_inputs=True`` additionally enables task-range/value
        diagnostics. In-place numeric parameter and buffer updates, task values,
        and supported batch sizes remain live. Geometry preparation does not
        mutate caller inputs.
        """
        return make_training_runner(
            self, example_batch, request, auto_convert_inputs=auto_convert_inputs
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

    def export_construction(self) -> SevenNetConstruction:
        """Return the versioned data used to construct a fresh SevenNet model.

        Returns
        -------
        SevenNetConstruction
            Immutable architecture and semantic defaults. Parameter and buffer
            values remain in the model state and are not included.
        """
        return SevenNetConstruction(config=self.config)

    @classmethod
    def from_construction(
        cls,
        construction: SevenNetConstruction,
        *,
        device: torch.device | str | None = None,
        validate_inputs: bool = False,
    ) -> SevenNetModel:
        """Initialize a fresh SevenNet model from its versioned construction.

        Parameters
        ----------
        construction : SevenNetConstruction
            Immutable architecture and semantic defaults.
        device : torch.device or str or None, optional
            Supported construction device. ``None`` uses the configured default;
            ``"meta"`` preserves the public CPU materialization behavior.
        validate_inputs : bool, default=False
            Enable optional eager data-dependent input diagnostics. Structural
            tensor checks remain active when this is false.

        Returns
        -------
        SevenNetModel
            Newly initialized model with the requested configuration.

        Raises
        ------
        TypeError
            If ``construction`` is not a :class:`SevenNetConstruction` record.

        Notes
        -----
        This method creates fresh neural weights. Use
        :func:`nvalchemi_models.load_model` to restore saved checkpoint tensors.
        """
        if type(construction) is not SevenNetConstruction:
            raise TypeError("SevenNet construction must be a SevenNetConstruction record")
        requested = resolve_default_device(device)
        construction_device = "cpu" if requested.type == "meta" else requested
        return cls(
            construction.config,
            device=construction_device,
            validate_inputs=validate_inputs,
        )

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        device: torch.device | str | None = None,
        validate_inputs: bool = False,
    ) -> SevenNetModel:
        """Restore one native SevenNet checkpoint in evaluation mode.

        Parameters
        ----------
        path : str or pathlib.Path
            Native safetensors checkpoint with a SevenNet construction record.
        device : torch.device or str, optional
            Device on which to construct the model; defaults to the current CUDA device.
            Passing ``device="meta"`` materializes the checkpoint and
            configuration-derived state on CPU.
        validate_inputs : bool, optional
            Whether prepared-mapping calls run optional eager value diagnostics.
            Structural checks always run. Defaults to ``False``.

        Returns
        -------
        SevenNetModel
            Restored model in evaluation mode.
        """
        from nvalchemi_models.registry import _load_registered_model

        return _load_registered_model(
            path,
            device=device,
            validate_inputs=validate_inputs,
            expected_model_type=cls,
        )

    def validate_prepared_inputs(
        self, inputs: Mapping[str, torch.Tensor], *, check_values: bool = False
    ) -> None:
        """Validate the canonical prepared mapping consumed by SevenNet.

        Parameters
        ----------
        inputs : mapping of str to torch.Tensor
            Mapping containing ``atomic_numbers`` ``int32 [N]``, ``batch_idx``
            ``int32 [N]``, ``batch_ptr`` ``int32 [B+1]``, ``edge_index``
            ``int32 [2,E]``, and ``edge_vectors`` ``float32 [E,3]``. Optional
            ``edge_distances`` is ``float32 [E]``. Multimodal models also
            require an ``int32`` scalar ``task_index``.
        check_values : bool, default=False
            Whether to check atomic numbers, exact graph grouping, edge bounds,
            finite geometry, and supplied distance agreement in eager
            execution. Structural checks always run; data-dependent checks are
            skipped during symbolic tracing.

        Raises
        ------
        TypeError
            If ``inputs`` is not a mapping or one of its values is not a tensor.
        ValueError
            If keys, tensor shapes, dtypes, devices, values, graph grouping,
            edge endpoints, task selector, or supplied distances violate the
            SevenNet contract.

        Notes
        -----
        ``edge_index[0]`` contains sender atoms and ``edge_index[1]`` receiver
        atoms. ``edge_vectors`` are receiver-minus-sender vectors in Angstrom.
        ``batch_ptr`` defines contiguous atom ranges and may describe empty
        systems, including trailing empty systems. ``edge_distances`` must
        equal vector norms within ``rtol=1e-5`` and ``atol=1e-6`` when value
        checks are enabled. The mapping is checked without mutation.
        """

        def validate_family_execution() -> None:
            self._validate_task_index(inputs.get("task_index"), check_values=check_values)
            self._validate_execution(inputs)
            if check_values and not skip_eager_validation():
                atomic_numbers = inputs["atomic_numbers"]
                if atomic_numbers.numel() and bool((atomic_numbers <= 0).any()):
                    raise ValueError("atomic_numbers must contain positive atomic numbers")

        _validate_prepared_coo_inputs(
            inputs,
            family="SevenNet",
            required_inputs=self.spec.required_inputs,
            optional_inputs=self.spec.optional_inputs,
            check_values=check_values,
            validate_execution=validate_family_execution,
        )

    def _validate_task_index(
        self, task_index: torch.Tensor | None, *, check_values: bool = True
    ) -> torch.Tensor | None:
        """Validate the optional scalar task selector for the configured model.

        Parameters
        ----------
        task_index : torch.Tensor or None
            Scalar ``int32`` selector required by multimodal configurations.
        check_values : bool, default=True
            Whether to check the selector's task range outside symbolic tracing.

        Returns
        -------
        torch.Tensor or None
            The validated selector, or ``None`` for a single-task model.

        Raises
        ------
        ValueError
            If selector presence, dtype, rank, device, or checked value is invalid.
        """
        if not self.config.is_multimodal:
            if task_index is not None:
                raise ValueError("single-task SevenNetModel rejects task_index")
            return None
        if task_index is None:
            raise ValueError("multimodal SevenNetModel requires task_index")
        if not isinstance(task_index, torch.Tensor) or (
            task_index.dtype != torch.int32 or task_index.ndim != 0
        ):
            raise ValueError("task_index must be an int32 scalar tensor")
        if task_index.device != self.device:
            raise ValueError("task_index must share the model device")
        if check_values and not skip_eager_validation():
            task_value = int(task_index.item())
            if task_value < 0 or task_value >= self.config.num_tasks:
                raise ValueError("task_index must be in [0, num_tasks)")
        return task_index

    def forward(
        self,
        inputs: Mapping[str, torch.Tensor],
        *,
        halo: object | None = None,
    ) -> PotentialOutputs:
        """Evaluate a prepared COO mapping and return direct SevenNet outputs.

        Parameters
        ----------
        inputs : mapping of str to torch.Tensor
            Prepared tensors ``atomic_numbers`` ``int32 [N]``, ``batch_idx``
            ``int32 [N]``, ``batch_ptr`` ``int32 [B+1]``, ``edge_index``
            ``int32 [2,E]``, and ``edge_vectors`` ``float32 [E,3]``. Optional
            ``edge_distances`` has shape ``[E]``; multimodal models require an
            ``int32`` scalar ``task_index``.
        halo : object or None, keyword-only
            Reserved for compatible model routes. SevenNet rejects non-None
            values.

        Returns
        -------
        PotentialOutputs
            Insertion-ordered mapping with ``energy`` ``float64 [B,1]`` and
            ``atomic_energies`` ``float64 [N]``, both in eV. These are direct
            outputs; force and stress outputs are formed by the shared runner
            from the declared energy derivative recipes.

        Raises
        ------
        TypeError
            If the input is not a tensor mapping.
        ValueError
            If required or optional inputs violate their declared keys, shapes,
            dtypes, devices, graph relationships, or value constraints, or if
            ``halo`` is not ``None``.

        Notes
        -----
        COO ``edge_index`` row 0 is sender and row 1 is receiver. Each
        ``edge_vectors`` row is receiver minus sender in Angstrom. ``batch_ptr``
        specifies contiguous per-system atom ranges; repeated pointers are
        valid and represent empty systems. The precomputed mapping has no
        position tensor: geometry formation and force/stress differentiation
        belong to the shared execution runner.
        """
        if halo is not None:
            raise ValueError("SevenNet canonical execution does not support halo contexts")
        self.validate_prepared_inputs(inputs, check_values=self.validate_inputs)
        atomic_numbers = inputs["atomic_numbers"]
        batch_idx = inputs["batch_idx"]
        batch_ptr = inputs["batch_ptr"]
        edge_index = inputs["edge_index"]
        edge_vectors = inputs["edge_vectors"]
        edge_distances = inputs.get("edge_distances")
        if edge_distances is None:
            edge_distances = torch.linalg.vector_norm(edge_vectors, dim=1)
        task_index = inputs.get("task_index")
        node_energy = self._forward_internal(
            atomic_numbers,
            edge_index,
            batch_idx,
            batch_ptr,
            edge_vectors,
            edge_distances,
            task_index=task_index,
        )
        atomic_energy, _ = self.energy_head.atomic_and_total_energy(
            node_energy,
            atomic_numbers,
            batch_idx,
            batch_ptr=batch_ptr,
            task_index=task_index,
        )
        total_energy = self.energy_head.total_energy(
            node_energy,
            atomic_numbers,
            batch_idx,
            batch_ptr=batch_ptr,
            task_index=task_index,
        )
        return {"energy": total_energy.unsqueeze(-1), "atomic_energies": atomic_energy}

    def _prepare_optimized_execution(
        self, *, example_inputs: Mapping[str, torch.Tensor] | None
    ) -> nn.Module:
        """Prepare the CuTe engine owner on the runtime-owned captured snapshot.

        Parameters
        ----------
        example_inputs : mapping of str to torch.Tensor or None
            Optional model-shape evidence; not used.

        Returns
        -------
        torch.nn.Module
            Private owner that evaluates this frozen snapshot through the CuTe
            kernels. The canonical forward of this model is unchanged.
        """
        from nvalchemi_models.models.sevennet._backends.cute.execution import (
            prepare_optimized_sevennet,
        )

        return prepare_optimized_sevennet(self, example_inputs=example_inputs)

    def _forward_internal(
        self,
        atomic_numbers: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        batch_ptr: torch.Tensor,
        edge_vectors: torch.Tensor,
        edge_distances: torch.Tensor,
        *,
        task_index: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate the SevenNet neural core on prepared COO edge geometry.

        Parameters
        ----------
        atomic_numbers : torch.Tensor
            Atomic numbers as ``int32 [N]``.
        edge_index : torch.Tensor
            Sender/receiver connectivity as ``int32 [2,E]``.
        batch : torch.Tensor
            Atom-to-system indices as ``int32 [N]``.
        batch_ptr : torch.Tensor
            Contiguous system boundaries as ``int32 [B+1]``.
        edge_vectors : torch.Tensor
            Receiver-minus-sender vectors, float32 ``[E,3]`` Angstrom.
        edge_distances : torch.Tensor
            Vector norms, float32 ``[E]`` Angstrom.
        task_index : torch.Tensor or None, keyword-only
            Scalar multimodal task selector when configured.

        Returns
        -------
        torch.Tensor
            Per-atom network energy before atomic calibration, shape ``[N]``.

        Raises
        ------
        ValueError
            If enabled task validation rejects the task selector.

        Notes
        -----
        This private core assumes the public mapping validator has checked the
        canonical shapes and devices. It does not prepare geometry or apply the
        atomic-energy calibration and graph reduction.
        """
        if self.validate_inputs:
            task_index = self._validate_task_index(task_index)
        species_index = self.species_lookup(atomic_numbers)
        node_features = self.node_embedding(species_index)
        modal_features = (
            modal_one_hot(
                task_index,
                num_tasks=self.config.num_tasks,
                num_nodes=node_features.shape[0],
                dtype=node_features.dtype,
            )
            if (
                self.config.use_modal_self_inter_intro
                or self.config.use_modal_self_inter_outro
                or self.config.use_modal_output_block
            )
            else None
        )
        # Upstream SevenNet angular filters point from receiver to sender.
        edge_attrs = self.spherical_harmonics(-edge_vectors)
        edge_radial, _ = self.radial_embedding(edge_distances)
        for interaction in self.interactions:
            node_features = interaction(
                species_index if interaction.is_species_self_connection else None,
                node_features,
                edge_attrs,
                edge_radial,
                edge_index,
                modal_features=modal_features,
            )
        energy_readout_hidden_input = (
            torch.cat((node_features, modal_features), dim=-1)
            if self.config.use_modal_output_block
            else node_features
        )
        network_node_energy = self.energy_readout(
            self.energy_readout_hidden(energy_readout_hidden_input)
        ).squeeze(-1)
        return network_node_energy


register_model_type(
    "sevennet",
    model_class=SevenNetModel,
    construction_type=SevenNetConstruction,
    construction_version=1,
)
