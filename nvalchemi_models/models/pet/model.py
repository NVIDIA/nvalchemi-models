# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared matrix mapping core for PET."""

from __future__ import annotations

__all__ = ("PETModel", "make_spec")

import copy
import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Literal

import torch
from torch import nn

from nvalchemi_models._runtime.graph_inputs import skip_eager_validation
from nvalchemi_models._runtime.graph_runtime import resolve_graph_batch_ptr
from nvalchemi_models._runtime.model import NativeModelBase, resolve_default_device
from nvalchemi_models.execution import DerivativeSupport, TransformSupport
from nvalchemi_models.geometry import matrix_geometry
from nvalchemi_models.models.pet._layers import OperationTable, PETGNNLayer, _selected_operation
from nvalchemi_models.models.pet._neighbors import (
    _PreparedNeighbors,
    pack_neighbor_data,
    prepare_neighbor_data,
    reverse_neighbor_slots,
    select_adaptive_neighbors,
    select_adaptive_neighbors_capped,
)
from nvalchemi_models.models.pet._rotations import rotate_neighbors, rotational_quadrature
from nvalchemi_models.models.pet.checkpoint import PETConstruction
from nvalchemi_models.models.pet.config import PETConfig
from nvalchemi_models.nn._energy import AtomicEnergyHead
from nvalchemi_models.nn._mlp import MLP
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

PET_MODEL_TYPE = "pet"

AdaptiveSizing = Literal["exact", "capped"]


def make_spec(config: PETConfig) -> ModelSpec:
    """Build the prepared matrix mapping and output contract for PET.

    Parameters
    ----------
    config : PETConfig
        Architecture settings; only the cutoff and whether cutoffs are adaptive
        affect the contract.

    Returns
    -------
    ModelSpec
        Required matrix inputs, optional cached distances, and direct or
        energy-derived output recipes. With adaptive cutoffs it also declares
        ``neighbor_overflow [B]``. Creating the contract does not instantiate
        a model.
    """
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
        "neighbor_matrix": TensorSpec(
            shape="[N,K]",
            native_dtype=torch.int32,
            quantity="neighbor_index",
            unit=None,
            convertible_dtypes=("int",),
        ),
        "num_neighbors": TensorSpec(
            shape="[N]",
            native_dtype=torch.int32,
            quantity="valid_neighbor_count",
            unit=None,
            convertible_dtypes=("int",),
        ),
        "matrix_vectors": TensorSpec(
            shape="[N,K,3]",
            native_dtype=torch.float32,
            quantity="neighbor_minus_central",
            unit="Angstrom",
        ),
        "matrix_distances": TensorSpec(
            shape="[N,K]",
            native_dtype=torch.float32,
            quantity="neighbor_distance",
            unit="Angstrom",
        ),
    }
    return ModelSpec(
        representation=RepresentationSpec(
            name="pet",
            assumptions=(
                "matrix rows are central atoms with valid neighbors in the num_neighbors prefix",
                "each listed neighbor/image entry is a distinct directed interaction",
                "the neighbor list is full: every valid slot i->j has a reverse slot j->i",
                "batch_idx must follow the contiguous system groups described by batch_ptr",
            ),
        ),
        neighbors=(
            NeighborSpec(
                name="main",
                layout="matrix",
                cutoff=config.cutoff,
                direction="neighbor_minus_central",
                shifts="lattice_or_cartesian",
                padding="valid_prefix",
            ),
        ),
        required_inputs=frozenset(
            {
                "atomic_numbers",
                "batch_idx",
                "batch_ptr",
                "neighbor_matrix",
                "num_neighbors",
                "matrix_vectors",
            }
        ),
        optional_inputs=frozenset({"matrix_distances"}),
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
            **_adaptive_outputs(config),
        },
    )


def _adaptive_outputs(config: PETConfig) -> dict[str, DirectOutput]:
    """Declare the overflow flag that adaptive neighbor selection reports."""
    if config.num_neighbors_adaptive is None:
        return {}
    return {
        "neighbor_overflow": DirectOutput(
            tensor=TensorSpec(
                shape="[B]",
                native_dtype=torch.bool,
                quantity="neighbor_overflow",
                unit=None,
            )
        )
    }


def default_max_adaptive_neighbors(num_neighbors_adaptive: float) -> int:
    """Return the default kept slots per atom, ``K'``, for adaptive cutoffs.

    Parameters
    ----------
    num_neighbors_adaptive : float
        Target smoothed neighbor count.

    Returns
    -------
    int
        ``ceil(1.875 * num_neighbors_adaptive)``, 45 for a target of 24.
        Atoms keep more edges than the smoothed target, up to 1.75 times it
        (42 for a target of 24 in dense crystals), so this leaves a little
        headroom. :meth:`PETModel.adaptive_neighbor_counts` measures the need
        of a given batch.
    """
    return math.ceil(1.875 * num_neighbors_adaptive)


def default_adaptive_edge_budget(num_neighbors_adaptive: float) -> int:
    """Return the default kept edges per atom shared across a batch.

    Parameters
    ----------
    num_neighbors_adaptive : float
        Target smoothed neighbor count.

    Returns
    -------
    int
        ``ceil(1.75 * num_neighbors_adaptive)``, 42 for a target of 24. In
        dense crystals every atom keeps up to 1.75 times the target, so the
        batch average reaches it there. Most systems keep fewer, and
        :meth:`PETModel.adaptive_neighbor_counts` measures a given batch.
    """
    return math.ceil(1.75 * num_neighbors_adaptive)


class PETModel(NativeModelBase):
    """A local PET model consuming prepared full-directed matrix mappings.

    Parameters
    ----------
    config : PETConfig
        Validated architecture, element support, and energy calibration.
    rotational_average_order : int or None, optional
        Highest angular degree averaged out by evaluating every structure over
        a fixed O(3) quadrature (see :func:`rotational_quadrature`). Cost and
        activation memory grow with the number of rotations. Orders above
        zero need SciPy to build the quadrature. The default, ``None``, runs a
        single orientation.
    max_adaptive_neighbors : int or None, optional
        Neighbor slots kept per atom with adaptive cutoffs, ``K'``. Attention
        cost grows with it. If an atom keeps more edges, its weakest ones are
        dropped and the ``neighbor_overflow`` output is set for its system;
        with ``validate_inputs``, eager calls raise ``ValueError`` instead.
        ``None`` (the default) uses :func:`default_max_adaptive_neighbors`.
        Only valid with adaptive cutoffs.
    adaptive_edge_budget : int or None, optional
        Kept edges per atom, on average over a batch. Per-token layers run on
        ``N * min(adaptive_edge_budget, max_adaptive_neighbors, K)`` packed
        edge rows, so most of the cost grows with it. Atoms take rows in batch
        order, across systems. When a batch keeps more, the atoms after the
        point where rows run out keep fewer edges, possibly none, and
        ``neighbor_overflow`` is set for their systems, as above. ``None``
        (the default) uses :func:`default_adaptive_edge_budget`. Only valid
        with adaptive cutoffs.
    adaptive_sizing : {"exact", "capped"}, optional
        How adaptive neighbor tensors are sized. ``"exact"`` (the default)
        keeps every edge and sizes ``K'`` and ``E`` to the kept counts on
        every call, ignoring both limits above. It costs one device-to-host
        read per call, which rules out CUDA graphs, and does not support
        rotational averaging yet. ``"capped"`` uses the two limits, which
        keeps shapes static for prediction. Training runners require exact
        sizing with adaptive cutoffs. This setting has no effect without
        adaptive cutoffs and is saved in checkpoints.
    device : torch.device or str or None, optional
        Parameter device. ``None`` selects the current CUDA device.
    validate_inputs : bool, optional
        Whether prepared-mapping calls enable optional eager value diagnostics.
        Tensor type, shape, dtype, and device checks always run. Runner factories
        additionally guard module modes and state metadata.
    """

    def __init__(
        self,
        config: PETConfig,
        *,
        rotational_average_order: int | None = None,
        max_adaptive_neighbors: int | None = None,
        adaptive_edge_budget: int | None = None,
        adaptive_sizing: AdaptiveSizing = "exact",
        device: torch.device | str | None = None,
        validate_inputs: bool = False,
    ) -> None:
        """Initialize PET from its validated configuration."""
        super().__init__(validate_inputs=validate_inputs, family_name="PET")
        if adaptive_sizing not in ("exact", "capped"):
            raise ValueError(
                f"adaptive_sizing must be 'exact' or 'capped', got {adaptive_sizing!r}"
            )
        if (
            adaptive_sizing == "exact"
            and config.num_neighbors_adaptive is not None
            and rotational_average_order is not None
        ):
            raise ValueError(
                "adaptive_sizing='exact' does not support rotational_average_order yet; "
                "pass adaptive_sizing='capped'"
            )
        for name, value in (
            ("max_adaptive_neighbors", max_adaptive_neighbors),
            ("adaptive_edge_budget", adaptive_edge_budget),
        ):
            if value is None:
                continue
            if config.num_neighbors_adaptive is None:
                raise ValueError(f"{name} requires adaptive cutoffs")
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        self._config = config
        self._rotational_average_order = rotational_average_order
        self._max_adaptive_neighbors = max_adaptive_neighbors
        self._adaptive_edge_budget = adaptive_edge_budget
        self._adaptive_sizing: AdaptiveSizing = adaptive_sizing
        self._spec = make_spec(config)
        supports_training = config.num_neighbors_adaptive is None or self._exact_sizing
        self._canonical_derivatives = DerivativeSupport(
            forward=True,
            input_adjoints=True,
            parameter_gradients=supports_training,
            force_stress_parameter_gradients=supports_training,
        )
        self._canonical_transforms = TransformSupport(
            dynamic_fx=True,
            compilation=True,
            halo=False,
            fullgraph_forward_required=True,
            fullgraph_derivatives_required=False,
        )
        d_pet = config.d_pet
        d_node = config.d_node
        d_head = config.d_head

        self.species_lookup = SpeciesLookup(config.atomic_numbers)
        self.node_embedder = nn.Embedding(config.num_species, d_node)
        self.edge_embedder = nn.Embedding(config.num_species, d_pet)
        self.gnn_layers = nn.ModuleList(
            PETGNNLayer(
                d_model=d_pet,
                num_species=config.num_species,
                num_attention_layers=config.num_attention_layers,
                is_first=index == 0,
                d_node=d_node,
                d_feedforward=config.d_feedforward,
                num_heads=config.num_heads,
                temperature=config.attention_temperature,
                normalization=config.normalization,
                activation=config.activation,
                transformer_type=config.transformer_type,
            )
            for index in range(config.num_gnn_layers)
        )
        # The combination step always uses LayerNorm.
        self.combination_norms = nn.ModuleList(
            nn.LayerNorm(2 * d_pet) for _ in range(config.num_gnn_layers)
        )
        self.combination_mlps = nn.ModuleList(
            MLP((2 * d_pet, 2 * d_pet, d_pet), activation=nn.SiLU)
            for _ in range(config.num_gnn_layers)
        )
        self.folded_combinations: nn.ModuleList | None = None
        self.node_head = MLP((d_node, d_head, d_head), activation=nn.SiLU, activate_output=True)
        self.edge_head = MLP((d_pet, d_head, d_head), activation=nn.SiLU, activate_output=True)
        # Keep these registered names for native checkpoint compatibility.
        self.node_last_layer = nn.Linear(d_head, 1)
        self.edge_last_layer = nn.Linear(d_head, 1)
        self.energy_head = AtomicEnergyHead(
            atomic_numbers=config.atomic_numbers,
            scale=config.energy_scale,
            reference=config.self_atomic_energies or None,
            reference_layout="atomic_number",
        )
        # Rebuilt from rotational_average_order, so they stay out of the state
        # dict and checkpoints keep the same keys either way.
        self.rotations: torch.Tensor | None
        self.rotation_weights: torch.Tensor | None
        if rotational_average_order is None:
            self.register_buffer("rotations", None, persistent=False)
            self.register_buffer("rotation_weights", None, persistent=False)
        else:
            rotations, weights = rotational_quadrature(rotational_average_order)
            self.register_buffer("rotations", rotations, persistent=False)
            self.register_buffer("rotation_weights", weights, persistent=False)
        self.to(device=resolve_default_device(device), dtype=torch.float32)

    @property
    def spec(self) -> ModelSpec:
        """Return PET's immutable prepared-input and output contract.

        Returns
        -------
        ModelSpec
            Prepared matrix tensors and direct/derived outputs.
        """
        return self._spec

    @property
    def canonical_derivatives(self) -> DerivativeSupport:
        """Return the supported PET derivative and training capabilities.

        Returns
        -------
        DerivativeSupport
            Forward, input-adjoint, parameter-gradient, and force/stress
            parameter-gradient support.
        """
        return self._canonical_derivatives

    @property
    def canonical_transforms(self) -> TransformSupport:
        """Return the supported PET tracing and compilation capabilities.

        Returns
        -------
        TransformSupport
            Dynamic FX and compilation are supported; halo execution is not,
            and forward capture requires a full graph.
        """
        return self._canonical_transforms

    @property
    def rotational_average_order(self) -> int | None:
        """Highest angular degree averaged out, or ``None`` when off."""
        return self._rotational_average_order

    @property
    def max_adaptive_neighbors(self) -> int | None:
        """Requested kept slots per atom, or ``None`` for the default."""
        return self._max_adaptive_neighbors

    @property
    def adaptive_edge_budget(self) -> int | None:
        """Requested kept edges per atom over a batch, or ``None`` for the default."""
        return self._adaptive_edge_budget

    @property
    def adaptive_sizing(self) -> AdaptiveSizing:
        """``"exact"`` (sized per call) or ``"capped"`` (fixed limits)."""
        return self._adaptive_sizing

    @property
    def _exact_sizing(self) -> bool:
        """Whether this model sizes adaptive neighbors exactly (needs adaptive cutoffs)."""
        return self._adaptive_sizing == "exact" and self.config.num_neighbors_adaptive is not None

    @torch.no_grad()
    def adaptive_neighbor_counts(self, inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Count how many edges each atom keeps under adaptive cutoffs.

        For a representative raw batch, use the largest count to size
        ``max_adaptive_neighbors`` and the mean to size ``adaptive_edge_budget``.
        Add headroom and rebuild with capped sizing::

            import math

            from nvalchemi_models.geometry import matrix_geometry

            inputs, _ = matrix_geometry(batch)
            counts = model.adaptive_neighbor_counts(inputs)
            construction = model.export_construction().model_copy(
                update={
                    "adaptive_sizing": "capped",
                    "max_adaptive_neighbors": int(counts.max()) + 4,
                    "adaptive_edge_budget": max(1, math.ceil(1.1 * counts.float().mean())),
                }
            )
            sized = PETModel.from_construction(construction, device=model.device)
            sized.load_state_dict(model.state_dict())

        Parameters
        ----------
        inputs : mapping of str to torch.Tensor
            Prepared matrix inputs, as accepted by :meth:`forward`.

        Returns
        -------
        torch.Tensor, shape (N,), dtype int32
            Kept edges per atom, ignoring the current ``max_adaptive_neighbors``
            and ``adaptive_edge_budget``.

        Raises
        ------
        ValueError
            If the model does not use adaptive cutoffs.

        Notes
        -----
        Kept counts depend on geometry, so a batch from the same kind of
        system (density, elements) gives representative values.
        """
        config = self.config
        if config.num_neighbors_adaptive is None:
            raise ValueError("adaptive_neighbor_counts needs adaptive cutoffs")
        self.validate_prepared_inputs(inputs)
        neighbor_matrix = inputs["neighbor_matrix"]
        selected = select_adaptive_neighbors_capped(
            neighbor_matrix,
            inputs["num_neighbors"],
            inputs["matrix_vectors"],
            inputs.get("matrix_distances"),
            method=config.adaptive_cutoff_method,
            num_neighbors_adaptive=config.num_neighbors_adaptive,
            max_cutoff=config.cutoff,
            width=config.adaptive_cutoff_width,
            # The full row width, so no atom is truncated.
            capacity=neighbor_matrix.shape[1],
        )
        return selected.num_neighbors

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        device: torch.device | str | None = None,
        validate_inputs: bool = False,
    ) -> PETModel:
        """Restore one native PET checkpoint in evaluation mode.

        Parameters
        ----------
        path : str or pathlib.Path
            Native safetensors checkpoint with a PET construction record.
        device : torch.device or str, optional
            Device on which to construct and load the model; defaults to the
            current CUDA device.
        validate_inputs : bool, optional
            Whether prepared-mapping forward calls enable optional eager value
            diagnostics. Defaults to ``False``.

        Returns
        -------
        PETModel
            Restored model in evaluation mode, with the saved construction
            (including ``adaptive_sizing``).
        """
        from nvalchemi_models.registry import _load_registered_model

        return _load_registered_model(
            path,
            device=device,
            validate_inputs=validate_inputs,
            expected_model_type=cls,
        )

    _optimized_execution_overrides = ("save_qkv",)

    def _prepare_optimized_execution(
        self, *, example_inputs: Mapping[str, torch.Tensor] | None, save_qkv: bool = True
    ) -> nn.Module:
        """Prepare the optimized owner from the runtime's private snapshot.

        Parameters
        ----------
        example_inputs : mapping of str to torch.Tensor or None
            Unused; the owner does not depend on the system.
        save_qkv : bool, default=True
            Save projected queries, keys and values for backward. Set to False
            to recompute them during backward and reduce memory use.

        Returns
        -------
        torch.nn.Module
            Private owner of the folded model running the fused attention and
            FP16x3 kernels (see ``nvalchemi_models.models.pet._backends.fastf32.execution``).
        """
        from nvalchemi_models.models.pet._backends.fastf32.execution import prepare_optimized_pet

        return prepare_optimized_pet(self, example_inputs=example_inputs, save_qkv=save_qkv)

    def make_predictor(
        self,
        example_batch: Mapping[str, torch.Tensor | int | None],
        request: PotentialRequest,
        *,
        compile_derivatives: bool = False,
        freeze_parameters: bool = True,
        auto_convert_inputs: bool = False,
        size_adaptive_limits: bool = True,
        raise_on_overflow: bool = False,
    ) -> Callable[[Mapping[str, torch.Tensor | int | None]], PotentialOutputs]:
        """Build a detached predictor for this model and request.

        Parameters
        ----------
        example_batch : mapping of str to torch.Tensor, int, or None
            Raw PET matrix inputs used to select the geometry route.
        request : PotentialRequest
            Requested outputs among energy, atomic energies, forces, and stress.
        compile_derivatives : bool, default=False
            Whether geometry and requested derivatives are compiled with the
            model call.
        freeze_parameters : bool, default=True
            Freeze parameters in place before preparing prediction.
        auto_convert_inputs : bool, default=False
            Whether to enable shape and dtype conversions explicitly declared
            by this model's input specification.
        size_adaptive_limits : bool, default=True
            With adaptive cutoffs, and neither ``max_adaptive_neighbors`` nor
            ``adaptive_edge_budget`` set at construction, size both from
            ``example_batch`` with headroom (see Notes). This model's limits
            are left unchanged.
        raise_on_overflow : bool, default=False
            With adaptive cutoffs, read the overflow flag back after every
            call and raise if it is set. This costs a device-to-host sync per
            call, so it is off by default (see Notes).

        Returns
        -------
        Callable
            Predictor returning only requested outputs. Energy is float64
            ``[B,1]`` eV and ``atomic_energies`` float64 ``[N]`` eV. Forces and
            stress are float32 ``[N,3]`` eV/Angstrom and ``[B,3,3]``
            eV/Angstrom cubed. With adaptive cutoffs, its ``adaptive_limits``
            attribute holds the ``(max_adaptive_neighbors,
            adaptive_edge_budget)`` in use, or ``None`` with exact sizing,
            which ignores ``size_adaptive_limits`` and ``raise_on_overflow``.

        Raises
        ------
        RuntimeError
            From the predictor, with ``raise_on_overflow``, when a batch keeps
            more edges than the limits allow.

        Notes
        -----
        Sizing uses ``ceil(1.2 * max)`` of the example's per-atom kept counts
        for ``max_adaptive_neighbors`` and ``ceil(1.1 * mean) + 1`` for
        ``adaptive_edge_budget``. The mean of a large system barely changes
        along a trajectory, but a later batch can still need more, for example
        when a system densifies. Its results are then approximate.

        Request ``neighbor_overflow`` to detect this without a sync: the flag
        stays on the device, so reading it with the energy, or every few steps
        in a GPU-resident loop, costs little. Alternatively pass
        ``raise_on_overflow=True``. On overflow, build a new predictor from a
        representative batch or set larger limits on the model.
        """
        if self.config.num_neighbors_adaptive is None or self._exact_sizing:
            # Exact sizing keeps every edge, so there are no limits to size or check.
            predictor = make_predictor(
                self,
                example_batch,
                request,
                compile_derivatives=compile_derivatives,
                freeze_parameters=freeze_parameters,
                auto_convert_inputs=auto_convert_inputs,
            )
            if self._exact_sizing:
                predictor.adaptive_limits = None
            return predictor
        model = self
        if (
            size_adaptive_limits
            and self.max_adaptive_neighbors is None
            and self.adaptive_edge_budget is None
        ):
            model = self._sized_for(example_batch)
        predictor = make_predictor(
            model,
            example_batch,
            PotentialRequest(request.outputs | {"neighbor_overflow"})
            if raise_on_overflow
            else request,
            compile_derivatives=compile_derivatives,
            freeze_parameters=freeze_parameters,
            auto_convert_inputs=auto_convert_inputs,
        )
        if raise_on_overflow:
            predictor = _OverflowCheckedRunner(
                predictor, keep_flag=request.requires("neighbor_overflow")
            )
        predictor.adaptive_limits = model._adaptive_limits()
        return predictor

    def _sized_for(self, example_batch: Mapping[str, torch.Tensor | int | None]) -> PETModel:
        """Return a copy sharing this model's parameters, with limits sized to a batch."""
        # Counting only needs canonical dtypes. Converting here lets batches
        # meant for auto_convert_inputs be sized too.
        tensors = {
            key: value.float()
            if value.is_floating_point()
            else value
            if value.dtype == torch.bool
            else value.to(torch.int32)
            for key, value in example_batch.items()
            if isinstance(value, torch.Tensor) and key != "num_systems"
        }
        if "batch_ptr" not in tensors:
            # Runners accept batches without a pointer and derive it the same way.
            num_systems = example_batch.get("num_systems")
            _, batch_ptr = resolve_graph_batch_ptr(
                tensors["batch_idx"],
                None if num_systems is None else int(num_systems),
                None,
                num_atoms=tensors["batch_idx"].shape[0],
            )
            tensors["batch_ptr"] = batch_ptr.to(torch.int32)
        if "matrix_vectors" not in tensors:
            tensors, _ = matrix_geometry(
                {key: value for key, value in tensors.items() if key != "matrix_distances"}
            )
        counts = self.adaptive_neighbor_counts(tensors)
        sized = copy.copy(self)
        if counts.numel() == 0:
            return sized
        most = int(counts.max())
        mean = float(counts.float().mean())
        sized._max_adaptive_neighbors = max(math.ceil(1.2 * most), 1)
        sized._adaptive_edge_budget = math.ceil(1.1 * mean) + 1
        return sized

    def save_checkpoint(self, path: str | Path) -> None:
        """Save this model through the shared native checkpoint codec.

        Parameters
        ----------
        path : str or pathlib.Path
            Destination for the native safetensors checkpoint.
        """
        from nvalchemi_models.registry import save_model

        save_model(self, path)

    def export_construction(self) -> PETConstruction:
        """Return the versioned data used to construct a fresh PET model.

        Returns
        -------
        PETConstruction
            Immutable architecture, calibration, and inference settings.
            Parameter and buffer values remain in the model state and are not
            included.
        """
        return PETConstruction(
            config=self.config,
            rotational_average_order=self.rotational_average_order,
            max_adaptive_neighbors=self.max_adaptive_neighbors,
            adaptive_edge_budget=self.adaptive_edge_budget,
            adaptive_sizing=self.adaptive_sizing,
        )

    @classmethod
    def from_construction(
        cls,
        construction: PETConstruction,
        *,
        device: torch.device | str | None = None,
        validate_inputs: bool = False,
    ) -> PETModel:
        """Initialize a fresh PET model from its versioned construction.

        Parameters
        ----------
        construction : PETConstruction
            Immutable architecture and calibration.
        device : torch.device or str or None, optional
            Construction device; ``None`` selects the current CUDA device.
        validate_inputs : bool, default=False
            Enable optional eager data-dependent input diagnostics.

        Returns
        -------
        PETModel
            Newly initialized model with the requested configuration.

        Raises
        ------
        TypeError
            If ``construction`` is not a :class:`PETConstruction` record.
        """
        if type(construction) is not PETConstruction:
            raise TypeError("PET construction must be a PETConstruction record")
        requested = resolve_default_device(device)
        construction_device = "cpu" if requested.type == "meta" else requested
        return cls(
            construction.config,
            rotational_average_order=construction.rotational_average_order,
            max_adaptive_neighbors=construction.max_adaptive_neighbors,
            adaptive_edge_budget=construction.adaptive_edge_budget,
            adaptive_sizing=construction.adaptive_sizing,
            device=construction_device,
            validate_inputs=validate_inputs,
        )

    def make_training_runner(
        self,
        example_batch: Mapping[str, torch.Tensor | int | None],
        request: PotentialRequest,
        *,
        auto_convert_inputs: bool = False,
    ) -> Callable[[Mapping[str, torch.Tensor | int | None]], PotentialOutputs]:
        """Build a runner that retains parameter-gradient graphs.

        Parameters
        ----------
        example_batch : mapping of str to torch.Tensor, int, or None
            Raw PET matrix input used to select its geometry route.
        request : PotentialRequest
            Requested outputs among energy, atomic energies, forces, and stress.
        auto_convert_inputs : bool, default=False
            Whether to enable shape and dtype conversions explicitly declared
            by this model's input specification.

        Returns
        -------
        Callable
            Training runner returning only requested values, with parameter
            gradients retained.

        Raises
        ------
        ValueError
            If adaptive cutoffs are enabled with capped sizing.
        """
        return make_training_runner(
            self, example_batch, request, auto_convert_inputs=auto_convert_inputs
        )

    def validate_prepared_inputs(
        self, inputs: Mapping[str, torch.Tensor], *, check_values: bool = False
    ) -> None:
        """Validate one prepared matrix mapping before numerical execution.

        Parameters
        ----------
        inputs : mapping of str to torch.Tensor
            Required atom, graph, neighbor, and vector tensors, plus optional
            ``matrix_distances``.
        check_values : bool, default=False
            Enable eager species, batch, neighbor, and geometry checks.
            Every valid neighbor slot must have a distinct reciprocal slot.

        Raises
        ------
        TypeError
            If the input is not a mapping of tensors.
        ValueError
            If keys, shapes, dtypes, devices, or enabled value diagnostics
            violate the prepared PET contract.

        Notes
        -----
        Structural validation always runs. Value checks are skipped during
        symbolic capture.
        """
        if not isinstance(inputs, Mapping):
            raise TypeError("PET inputs must be a tensor mapping")
        missing = self.spec.required_inputs - inputs.keys()
        unknown = inputs.keys() - (self.spec.required_inputs | self.spec.optional_inputs)
        if missing:
            raise ValueError(f"PET inputs are missing required keys: {sorted(missing)}")
        if unknown:
            raise ValueError(f"PET inputs contain undeclared keys: {sorted(unknown)}")
        if any(not isinstance(value, torch.Tensor) for value in inputs.values()):
            raise TypeError("PET model inputs must be tensors")

        atomic_numbers = inputs["atomic_numbers"]
        batch_idx = inputs["batch_idx"]
        batch_ptr = inputs["batch_ptr"]
        neighbors = inputs["neighbor_matrix"]
        counts = inputs["num_neighbors"]
        vectors = inputs["matrix_vectors"]
        if atomic_numbers.ndim != 1 or atomic_numbers.dtype != torch.int32:
            raise ValueError("atomic_numbers must be int32 [N]")
        num_atoms = atomic_numbers.shape[0]
        if batch_idx.shape != (num_atoms,) or batch_idx.dtype != torch.int32:
            raise ValueError("batch_idx must be int32 [N]")
        if batch_ptr.ndim != 1 or batch_ptr.shape[0] < 2 or batch_ptr.dtype != torch.int32:
            raise ValueError("batch_ptr must be int32 [B+1]")
        if neighbors.ndim != 2 or neighbors.shape[0] != num_atoms or neighbors.dtype != torch.int32:
            raise ValueError("neighbor_matrix must be int32 [N,K]")
        if counts.shape != (num_atoms,) or counts.dtype != torch.int32:
            raise ValueError("num_neighbors must be int32 [N]")
        if vectors.shape != (*neighbors.shape, 3) or vectors.dtype != torch.float32:
            raise ValueError("matrix_vectors must be float32 [N,K,3]")
        distances = inputs.get("matrix_distances")
        if distances is not None and (
            distances.shape != neighbors.shape or distances.dtype != torch.float32
        ):
            raise ValueError("matrix_distances must be float32 [N,K]")
        self._validate_execution(inputs)

        if check_values and not skip_eager_validation():
            batch_size = batch_ptr.shape[0] - 1
            if atomic_numbers.numel():
                lookup = self.species_lookup.lookup
                in_table = (atomic_numbers > 0) & (atomic_numbers < lookup.shape[0])
                if not bool(in_table.all()) or bool((lookup[atomic_numbers] < 0).any()):
                    raise ValueError("atomic_numbers must be supported by config.atomic_numbers")
            if (
                int(batch_ptr[0].item()) != 0
                or int(batch_ptr[-1].item()) != num_atoms
                or bool((batch_ptr[1:] < batch_ptr[:-1]).any())
            ):
                raise ValueError("batch_ptr must be monotonic from 0 through num_atoms")
            expected_batch_idx = torch.repeat_interleave(
                torch.arange(batch_size, dtype=torch.int32, device=batch_idx.device),
                batch_ptr[1:] - batch_ptr[:-1],
                output_size=num_atoms,
            )
            if not torch.equal(batch_idx, expected_batch_idx):
                raise ValueError("batch_idx must match contiguous groups defined by batch_ptr")
            if bool((counts < 0).any()) or bool((counts > neighbors.shape[1]).any()):
                raise ValueError("num_neighbors values must lie in [0,K]")
            slots = torch.arange(neighbors.shape[1], dtype=torch.int32, device=neighbors.device)
            valid_prefix = slots[None, :] < counts[:, None]
            if valid_prefix.any():
                valid_neighbors = neighbors[valid_prefix]
                if bool((valid_neighbors < 0).any()) or bool((valid_neighbors >= num_atoms).any()):
                    raise ValueError("valid neighbor_matrix entries must lie in [0,N)")
                neighbor_systems = batch_idx[valid_neighbors]
                row_systems = batch_idx[:, None].expand_as(neighbors)[valid_prefix]
                if not torch.equal(neighbor_systems, row_systems):
                    raise ValueError("neighbors must belong to the same system")
            valid_vectors = vectors[valid_prefix]
            if not bool(torch.isfinite(valid_vectors).all()):
                raise ValueError("valid matrix_vectors must be finite")
            if distances is not None:
                valid_distances = distances[valid_prefix]
                if not bool(torch.isfinite(valid_distances).all()) or bool(
                    (valid_distances < 0).any()
                ):
                    raise ValueError("valid matrix_distances must be finite and non-negative")
                vector_norms = torch.linalg.vector_norm(valid_vectors, dim=-1)
                if not torch.allclose(valid_distances, vector_norms, rtol=1e-5, atol=1e-6):
                    raise ValueError("matrix_distances must match matrix_vectors norms")
            # Check the original list before adaptive pruning can remove edges.
            padded_neighbors = neighbors.masked_fill(~valid_prefix, num_atoms)
            reverse = reverse_neighbor_slots(padded_neighbors, vectors.detach())
            flat_slots = torch.arange(reverse.numel(), dtype=reverse.dtype, device=reverse.device)
            reciprocal = (reverse != flat_slots) & (reverse[reverse] == flat_slots)
            invalid = valid_prefix & ~reciprocal.reshape_as(valid_prefix)
            if bool(invalid.any()):
                atom, slot = invalid.nonzero()[0].tolist()
                raise ValueError(
                    f"neighbor at atom {atom}, slot {slot} must have a distinct reciprocal slot"
                )

    def _combine(
        self,
        index: int,
        messages: torch.Tensor,
        edges: torch.Tensor,
        reverse_index: torch.Tensor,
    ) -> torch.Tensor:
        """Mix each edge output with its reverse-pair output into new messages.

        Parameters
        ----------
        index : int
            GNN layer index.
        messages : torch.Tensor, shape (E, d_pet)
            Messages that entered this GNN layer.
        edges : torch.Tensor, shape (E, d_pet)
            Edge outputs of this GNN layer.
        reverse_index : torch.Tensor, shape (E,)
            Edge row of each row's reverse pair.

        Returns
        -------
        torch.Tensor, shape (E, d_pet)
            Messages for the next GNN layer.

        Notes
        -----
        A fused kernel can do the reverse gather, the shared LayerNorm
        statistics over both halves, and split weights in one pass.
        """
        folded = self.folded_combinations
        if folded is not None:
            return folded[index](messages, edges, reverse_index)

        reversed_edges = edges.index_select(0, reverse_index)
        mixed = self.combination_mlps[index](
            self.combination_norms[index](torch.cat((edges, reversed_edges), dim=-1))
        )
        return messages + edges + mixed

    @property
    def node_readout_projection(self) -> nn.Linear:
        """Project each node readout feature to a scalar energy."""
        return self.node_last_layer

    @property
    def edge_readout_projection(self) -> nn.Linear:
        """Project each edge readout feature to a scalar energy."""
        return self.edge_last_layer

    def _readout(
        self,
        node: torch.Tensor,
        messages: torch.Tensor,
        cutoff_factors: torch.Tensor,
        edge_rows: torch.Tensor,
    ) -> torch.Tensor:
        """Predict float32 neural atomic energies from final features.

        Parameters
        ----------
        node : torch.Tensor, shape (N, d_node)
            Final node features.
        messages : torch.Tensor, shape (E, d_pet)
            Final edge messages, one per packed edge row.
        cutoff_factors : torch.Tensor, shape (N, K)
            Cutoff weights, zero on padded slots, so padded edges drop out of
            the sum without a separate mask.
        edge_rows : torch.Tensor, shape (N, K)
            Edge row of every padded slot.

        Returns
        -------
        torch.Tensor, shape (N,)
            Node contribution plus the cutoff-weighted sum of edge
            contributions.
        """
        node_energy = self.node_readout_projection(self.node_head(node)).squeeze(-1)
        edge_energy = self.edge_readout_projection(self.edge_head(messages)).squeeze(-1)
        # Summing per atom in the padded layout keeps the result deterministic.
        # Empty slots read row 0 with a zero factor; the appended zero row keeps
        # that read in bounds when there are no edge rows (exact sizing, E = 0).
        edge_energy = torch.nn.functional.pad(edge_energy, (0, 1))
        edge_energy = edge_energy.index_select(0, edge_rows.flatten()).view_as(cutoff_factors)
        return node_energy + (edge_energy * cutoff_factors).sum(dim=1)

    def _adaptive_limits(self) -> tuple[int, int]:
        """Return the resolved ``max_adaptive_neighbors`` and ``adaptive_edge_budget``."""
        target = self.config.num_neighbors_adaptive
        return (
            self.max_adaptive_neighbors or default_max_adaptive_neighbors(target),
            self.adaptive_edge_budget or default_adaptive_edge_budget(target),
        )

    def _prepare_neighbors(
        self, inputs: Mapping[str, torch.Tensor], species: torch.Tensor
    ) -> tuple[_PreparedNeighbors, torch.Tensor, int | torch.SymInt, torch.Tensor | None]:
        """Compute the neighbor tensors shared by every layer, once per call.

        Parameters
        ----------
        inputs : Mapping[str, torch.Tensor]
            Neighbor matrix, per-atom neighbor counts, displacement vectors,
            and optional cached distances.
        species : torch.Tensor, shape (N,)
            Species index of each atom.

        Returns
        -------
        neighbors : _PreparedNeighbors
            Tensors for the input neighbor list or the compacted list when
            adaptive cutoffs are enabled.
        num_neighbors : torch.Tensor, shape (N,)
            Number of valid neighbor slots per atom in the prepared list.
        num_rows : int or torch.SymInt
            Packed edge capacity determined by the input shape and, when
            enabled, the adaptive limits. With exact sizing, the kept edge
            count ``E`` (a data-dependent size under ``torch.compile``).
        overflow : torch.Tensor or None, shape (N,) when present
            Boolean flag for each atom that lost edges to the adaptive limits.
            ``None`` when adaptive cutoffs are disabled.
        """
        config = self.config
        neighbor_matrix = inputs["neighbor_matrix"]
        num_neighbors = inputs["num_neighbors"]
        matrix_vectors = inputs["matrix_vectors"]
        matrix_distances = inputs.get("matrix_distances")
        num_atoms, max_neighbors = neighbor_matrix.shape
        cutoff: float | torch.Tensor = config.cutoff
        overflow = None
        # Without adaptive cutoffs every slot gets a row, so nothing is dropped.
        num_rows = num_atoms * max_neighbors
        exact = config.num_neighbors_adaptive is not None and self._exact_sizing
        if exact:
            selected, num_rows = select_adaptive_neighbors(
                neighbor_matrix,
                num_neighbors,
                matrix_vectors,
                matrix_distances,
                method=config.adaptive_cutoff_method,
                num_neighbors_adaptive=config.num_neighbors_adaptive,
                max_cutoff=config.cutoff,
                width=config.adaptive_cutoff_width,
            )
        elif config.num_neighbors_adaptive is not None:
            capacity, budget = self._adaptive_limits()
            num_rows = num_atoms * min(budget, capacity, max_neighbors)
            selected = select_adaptive_neighbors_capped(
                neighbor_matrix,
                num_neighbors,
                matrix_vectors,
                matrix_distances,
                method=config.adaptive_cutoff_method,
                num_neighbors_adaptive=config.num_neighbors_adaptive,
                max_cutoff=config.cutoff,
                width=config.adaptive_cutoff_width,
                capacity=capacity,
                num_rows=num_rows,
            )
        if config.num_neighbors_adaptive is not None:
            neighbor_matrix = selected.neighbor_matrix
            num_neighbors = selected.num_neighbors
            matrix_vectors = selected.matrix_vectors
            matrix_distances = selected.matrix_distances
            cutoff = selected.atomic_cutoffs
            overflow = selected.overflow
        neighbors = prepare_neighbor_data(
            species,
            neighbor_matrix,
            num_neighbors,
            matrix_vectors,
            matrix_distances,
            cutoff=cutoff,
            cutoff_width=config.cutoff_width,
            cutoff_function=config.cutoff_function,
            append_padding_column=exact,
        )
        return neighbors, num_neighbors, num_rows, overflow

    def forward(
        self,
        inputs: Mapping[str, torch.Tensor],
        *,
        halo: object | None = None,
    ) -> PotentialOutputs:
        """Evaluate a prepared PET matrix mapping.

        Parameters
        ----------
        inputs : mapping of str to torch.Tensor
            Canonical tensors accepted by :meth:`validate_prepared_inputs`.
            ``matrix_vectors [N,K,3]`` use neighbor-minus-central direction;
            optional ``matrix_distances [N,K]`` supplies cached valid-slot norms.
        halo : object or None, keyword-only
            Distributed execution context. PET does not support halo calls.

        Returns
        -------
        PotentialOutputs
            Float64 energy ``[B,1]`` and atomic energies ``[N]`` in eV. With
            adaptive cutoffs, also ``neighbor_overflow [B]``, set for systems
            where an atom lost edges to ``max_adaptive_neighbors`` or
            ``adaptive_edge_budget``.

        Raises
        ------
        TypeError
            If ``inputs`` is not a tensor mapping.
        ValueError
            If the prepared input contract is violated or ``halo`` is provided.

        Notes
        -----
        Forces and stress are not computed here. Shared runners differentiate
        the returned energy, so the graph from ``matrix_vectors`` is kept.

        ``neighbor_overflow`` stays on the device, so checking it costs no
        extra sync when read together with the energy. An overflowing result
        is approximate; rerun with larger limits.
        """
        return self._forward_with_operations(inputs, operation_table=None, halo=halo)

    def _forward_with_operations(
        self,
        inputs: Mapping[str, torch.Tensor],
        *,
        operation_table: OperationTable | None,
        halo: object | None = None,
    ) -> PotentialOutputs:
        """Evaluate PET with optional per-call operation replacements.

        :meth:`forward` calls it with no table; a table replaces individual
        operations for one call.

        Parameters
        ----------
        inputs : mapping of str to torch.Tensor
            Canonical prepared tensors.
        operation_table : mapping of str to callable or None
            Replacements keyed by operation path, such as
            ``"gnn_layers.0.trans.layers.1.attention"``, ``"combination.0"`` or
            ``"readout"``. ``None`` runs the standard PyTorch operations.
        halo : object or None, optional
            Distributed execution context; must be ``None``.

        Returns
        -------
        PotentialOutputs
            Float64 energy ``[B,1]`` and atomic energies ``[N]`` in eV, plus
            ``neighbor_overflow [B]`` with adaptive cutoffs.
        """
        if halo is not None:
            raise ValueError("PET canonical execution does not support halo contexts")
        self.validate_prepared_inputs(inputs, check_values=self.validate_inputs)
        atomic_numbers = inputs["atomic_numbers"]
        batch_idx = inputs["batch_idx"]
        batch_ptr = inputs["batch_ptr"]
        num_graphs = batch_ptr.shape[0] - 1

        species = self.species_lookup(atomic_numbers)
        neighbors, num_neighbors, num_rows, overflow = self._prepare_neighbors(inputs, species)

        # Eager validation raises on overflow instead of only flagging it when
        # validation is on.
        if (
            overflow is not None
            and not self._exact_sizing
            and self.validate_inputs
            and not skip_eager_validation()
            and bool(overflow.any())
        ):
            systems = torch.unique(batch_idx[overflow]).tolist()
            capacity, budget = self._adaptive_limits()
            raise ValueError(
                f"adaptive neighbors exceed max_adaptive_neighbors={capacity} or "
                f"adaptive_edge_budget={budget} in systems {systems}; rebuild the model "
                "with larger limits"
            )

        if self.rotations is not None:
            # Evaluate every rotated copy as extra atoms in one pass.
            num_rotations = self.rotations.shape[0]
            neighbors = rotate_neighbors(neighbors, self.rotations)
            species = species.repeat(num_rotations)
            num_neighbors = num_neighbors.repeat(num_rotations)
            num_rows = num_rows * num_rotations
        packed = pack_neighbor_data(
            neighbors,
            num_neighbors,
            num_rows,
            exact_rows=self._exact_sizing and self.config.num_neighbors_adaptive is not None,
        )
        # Training through the geometry requires double backward through attention.
        double_backward = (
            self.training and torch.is_grad_enabled() and inputs["matrix_vectors"].requires_grad
        )

        node = self.node_embedder(species)
        messages = self.edge_embedder(packed.neighbor_species)
        for index, gnn_layer in enumerate(self.gnn_layers):
            node, edges = gnn_layer(
                node,
                messages,
                packed,
                double_backward=double_backward,
                operation_table=operation_table,
                operation_path=f"gnn_layers.{index}",
            )
            combine = _selected_operation(operation_table, f"combination.{index}", self._combine)
            messages = combine(index, messages, edges, packed.reverse_index)

        readout = _selected_operation(operation_table, "readout", self._readout)
        neural_energy = readout(node, messages, packed.cutoff_factors, packed.edge_rows)
        if self.rotation_weights is not None:
            # The energy head is affine and the weights sum to one, so
            # averaging before it equals averaging the final energies.
            neural_energy = self.rotation_weights @ neural_energy.view(
                self.rotation_weights.shape[0], -1
            )
        atomic_energies, total_energy = self.energy_head.atomic_and_total_energy(
            neural_energy,
            atomic_numbers,
            batch_idx,
            num_graphs,
            batch_ptr=batch_ptr,
        )
        outputs = {
            "energy": total_energy.unsqueeze(-1),
            "atomic_energies": atomic_energies,
        }
        if overflow is not None and self._exact_sizing:
            # Exact sizing keeps every edge. Skipping the index_add of a constant
            # also avoids an Inductor atomic-add codegen failure.
            outputs["neighbor_overflow"] = torch.zeros(
                num_graphs, dtype=torch.bool, device=overflow.device
            )
        elif overflow is not None:
            overflow_atoms = torch.zeros(num_graphs, dtype=torch.int32, device=overflow.device)
            overflow_atoms.index_add_(0, batch_idx, overflow.to(torch.int32))
            outputs["neighbor_overflow"] = overflow_atoms > 0
        return outputs


class _OverflowCheckedRunner:
    """Runner wrapper that raises when adaptive limits truncated a batch.

    Parameters
    ----------
    runner : callable
        Shared predictor or training runner whose request includes
        ``neighbor_overflow``.
    keep_flag : bool
        Whether the caller requested ``neighbor_overflow`` itself, so it stays
        in the outputs.

    Notes
    -----
    Other attributes are forwarded to ``runner``, so it stands in for it.
    """

    def __init__(self, runner: Callable[..., PotentialOutputs], *, keep_flag: bool) -> None:
        self._runner = runner
        self._keep_flag = keep_flag

    def __getattr__(self, name: str) -> object:
        # Read the wrapped runner from __dict__: copy and pickle look up
        # attributes before __init__ has run, and self._runner would recurse.
        try:
            runner = self.__dict__["_runner"]
        except KeyError:
            raise AttributeError(name) from None
        return getattr(runner, name)

    def run(
        self, batch: Mapping[str, torch.Tensor | int | None], **options: object
    ) -> PotentialOutputs:
        """Run and raise if any system overflowed.

        Parameters
        ----------
        batch : mapping of str to torch.Tensor, int, or None
            Raw inputs, as for the wrapped runner.
        **options
            Forwarded to the wrapped runner.

        Returns
        -------
        PotentialOutputs
            The wrapped runner's outputs.

        Raises
        ------
        RuntimeError
            If ``neighbor_overflow`` is set for any system.
        """
        outputs = self._runner(batch, **options)
        overflow = (
            outputs["neighbor_overflow"] if self._keep_flag else outputs.pop("neighbor_overflow")
        )
        if bool(overflow.any()):
            systems = torch.nonzero(overflow).flatten().tolist()
            capacity, budget = self.adaptive_limits
            raise RuntimeError(
                f"adaptive neighbors exceed max_adaptive_neighbors={capacity} or "
                f"adaptive_edge_budget={budget} in systems {systems}; size the limits from "
                "a representative batch or set larger limits on the model"
            )
        return outputs

    __call__ = run


register_model_type(
    PET_MODEL_TYPE,
    model_class=PETModel,
    construction_type=PETConstruction,
    construction_version=1,
)
