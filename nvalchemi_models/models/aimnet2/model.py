# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared matrix mapping core for AIMNet2 and AIMNet2-NSE.

Reimplementation of AIMNet2 and AIMNet2-NSE, developed using
Isayev Lab's AIMNetCentral source as a reference:
https://github.com/isayevlab/aimnetcentral.
Reference: Anstine, Zubatyuk, and Isayev, AIMNet2 (2025),
https://doi.org/10.1039/D4SC08572H.
See docs/model_families.md#aimnet2-citations for variant-specific references
and .licenses/Third_party_attr_source.txt for upstream source provenance and retained notices.
"""

from __future__ import annotations

__all__ = ("AIMNet2Model", "make_spec")

from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path

import torch
from torch import nn

from nvalchemi_models._runtime.graph_inputs import skip_eager_validation
from nvalchemi_models._runtime.model import (
    NativeModelBase,
    resolve_default_device,
)
from nvalchemi_models.execution import (
    DerivativeSupport,
    OperationBinding,
    OperationCandidate,
    TransformSupport,
)
from nvalchemi_models.models.aimnet2._charge import NSE
from nvalchemi_models.models.aimnet2._conditioning import (
    normalize_charge_spin,
    validate_native_field,
)
from nvalchemi_models.models.aimnet2._interaction_input import (
    _norms_first_columns,
    _norms_first_interaction_input,
    _NormsFirstLinear,
    portable_interaction_input,
)
from nvalchemi_models.models.aimnet2._local_environment import scalar_vector_invariants
from nvalchemi_models.models.aimnet2._neighbor_matrix import (
    gather_neighbor_matrix,
    neighbor_matrix_gather_indices,
)
from nvalchemi_models.models.aimnet2._pair_potentials import ShortRangeCoulomb
from nvalchemi_models.models.aimnet2._warp import conv_sv_2d_sp
from nvalchemi_models.models.aimnet2.checkpoint import (
    AIMNet2Construction,
)
from nvalchemi_models.models.aimnet2.config import AIMNet2Config
from nvalchemi_models.nn._charges import alpha_beta_to_charge_spin, charge_spin_to_alpha_beta
from nvalchemi_models.nn._energy import AtomicEnergyHead
from nvalchemi_models.nn._mlp import MLP
from nvalchemi_models.nn._radial.basis import ShiftedGaussianBasis
from nvalchemi_models.nn._radial.cutoffs import CosineCutoff, make_cutoff_function
from nvalchemi_models.nn._radial.embedding import RadialEmbedding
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


def make_spec(config: AIMNet2Config) -> ModelSpec:
    """Build the prepared matrix mapping and output contract for AIMNet2.

    Parameters
    ----------
    config : AIMNet2Config
        Variant and radial settings used by the numerical model.

    Returns
    -------
    ModelSpec
        Required matrix inputs, optional distances and conditioning, and direct
        or energy-derived output recipes. Creating the contract does not
        instantiate a model.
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
        "charge": TensorSpec(
            shape="[B]",
            native_dtype=torch.float32,
            quantity="total_charge",
            unit="e",
            convertible_shapes=("[B,1]",),
            convertible_dtypes=("int", "real"),
        ),
        "spin": TensorSpec(
            shape="[B]",
            native_dtype=torch.float32,
            quantity="alpha_minus_beta",
            unit="e",
            convertible_shapes=("[B,1]",),
            convertible_dtypes=("int", "real"),
        ),
    }
    conditioning = {
        "charge": ConditioningSpec(
            meaning="Per-system total charge",
            omission="forbidden",
            domain="real values normalized to float32",
        )
    }
    required = {
        "atomic_numbers",
        "batch_idx",
        "batch_ptr",
        "neighbor_matrix",
        "num_neighbors",
        "matrix_vectors",
        "charge",
    }
    optional = {"matrix_distances"}
    if config.variant == "aimnet2":
        tensors["spin"] = TensorSpec(
            shape="[B]",
            native_dtype=torch.float32,
            quantity="alpha_minus_beta",
            unit="e",
            convertible_shapes=("[B,1]",),
            convertible_dtypes=("int", "real"),
        )
        optional.add("spin")
        conditioning["spin"] = ConditioningSpec(
            meaning="Ignored by the single-channel AIMNet2 variant",
            omission="none",
            domain="any tensor value; this variant does not consume spin",
        )
    else:
        required.add("spin")
        conditioning["spin"] = ConditioningSpec(
            meaning="Per-system alpha-minus-beta population difference",
            omission="forbidden",
            domain="real values normalized to float32",
        )
    return ModelSpec(
        representation=RepresentationSpec(
            name=config.variant,
            assumptions=(
                "matrix rows are central atoms with valid neighbors in the num_neighbors prefix",
                "each listed neighbor/image entry is a distinct directed interaction",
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
        required_inputs=frozenset(required),
        optional_inputs=frozenset(optional),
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
            "charges": DirectOutput(
                tensor=TensorSpec(
                    shape="[N]",
                    native_dtype=torch.float32,
                    quantity="atomic_charge",
                    unit="e",
                )
            ),
            "spin_charges": DirectOutput(
                tensor=TensorSpec(
                    shape="[N]",
                    native_dtype=torch.float32,
                    quantity="atomic_spin_charge",
                    unit="e",
                )
            ),
            "forces": ForcesFromEnergy(),
            "stress": StressFromEnergy(),
        },
    )


class AIMNet2Model(NativeModelBase):
    """A local AIMNet2 model consuming prepared full-directed matrix mappings.

    Parameters
    ----------
    config : AIMNet2Config
        Validated architecture, element support, and AIMNet2 variant settings.
    device : torch.device or str or None, optional
        Parameter device. ``None`` selects the current CUDA device.
    validate_inputs : bool, optional
        Whether prepared-mapping calls enable optional eager value diagnostics.
        Tensor type, shape, dtype, and device checks always run. Runner factories
        additionally guard module modes and state metadata.
    """

    def __init__(
        self,
        config: AIMNet2Config,
        *,
        device: torch.device | str | None = None,
        validate_inputs: bool = False,
    ) -> None:
        """Initialize AIMNet2 from its validated configuration."""
        super().__init__(validate_inputs=validate_inputs, family_name="AIMNet2")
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
        channels = config.feature_channels
        radial = config.num_radial_basis
        vector_combinations = config.num_vector_combinations
        charge_channels = 1 if config.variant == "aimnet2" else 2
        self.charge_channels = charge_channels
        self._nse_norm_width = 0
        self.nse = NSE()

        if config.element_table_size is None:
            raise RuntimeError("validated AIMNet2 config must define element_table_size")
        element_support = torch.zeros(config.element_table_size, dtype=torch.bool)
        element_support[list(config.atomic_numbers)] = True
        self.register_buffer("element_support", element_support)
        self.embedding = nn.Embedding(
            config.element_table_size, channels * radial, padding_idx=0, dtype=torch.float32
        )
        with torch.no_grad():
            nn.init.orthogonal_(self.embedding.weight[1:])
            self.embedding.weight[0].zero_()

        self.radial_embedding = RadialEmbedding(
            ShiftedGaussianBasis.from_uniform_interval(
                config.radial_start,
                config.cutoff,
                radial,
                centers=config.radial_centers,
                width=config.radial_width,
            ),
            CosineCutoff(config.cutoff),
        )
        self.short_range_coulomb = ShortRangeCoulomb(
            config.short_range_coulomb_cutoff,
            cutoff_function=make_cutoff_function(config.short_range_coulomb_cutoff_function),
        )

        self.atomic_projection = nn.Parameter(torch.empty(channels, radial, vector_combinations))
        self.charge_projection = nn.Parameter(
            torch.empty(charge_channels, radial, vector_combinations)
        )
        nn.init.xavier_normal_(self.atomic_projection)
        nn.init.xavier_normal_(self.charge_projection)

        atomic_width = channels * (radial + vector_combinations)
        interaction_widths: list[tuple[int, ...]] = [
            (
                channels * radial + atomic_width,
                *config.interaction_mlp_hidden_channels[0],
                channels * radial + 2 * charge_channels,
            )
        ]
        conditioned_width = (
            channels * radial + atomic_width + charge_channels * (1 + radial + vector_combinations)
        )
        interaction_widths.extend(
            (conditioned_width, *hidden, channels * radial + 2 * charge_channels)
            for hidden in config.interaction_mlp_hidden_channels[1:-1]
        )
        interaction_widths.append(
            (conditioned_width, *config.interaction_mlp_hidden_channels[-1], config.aim_channels)
        )
        self.interactions = nn.ModuleList(
            MLP(
                widths,
                activation=nn.GELU,
                activate_output=index > 0,
                weight_initializer=nn.init.xavier_normal_,
                bias_initializer=nn.init.zeros_,
            )
            for index, widths in enumerate(interaction_widths)
        )
        self.energy = MLP(
            (config.aim_channels, *config.readout_mlp_hidden_channels, 1),
            activation=nn.GELU,
            weight_initializer=nn.init.xavier_normal_,
            bias_initializer=nn.init.zeros_,
        )
        self.energy_head = AtomicEnergyHead(
            atomic_numbers=config.atomic_numbers,
            reference=config.self_atomic_energies or None,
            reference_layout="atomic_number",
        )
        self.to(device=resolve_default_device(device), dtype=torch.float32)

    @property
    def spec(self) -> ModelSpec:
        """Return AIMNet2's immutable prepared-input and output contract.

        Returns
        -------
        ModelSpec
            Prepared matrix tensors, conditioning, and direct/derived outputs.
        """
        return self._spec

    @property
    def canonical_derivatives(self) -> DerivativeSupport:
        """Return the supported AIMNet2 derivative and training capabilities.

        Returns
        -------
        DerivativeSupport
            Forward, input-adjoint, parameter-gradient, and force/stress
            parameter-gradient support; coordinate second derivatives are
            unsupported.
        """
        return self._canonical_derivatives

    @property
    def canonical_transforms(self) -> TransformSupport:
        """Return the supported AIMNet2 tracing and compilation capabilities.

        Returns
        -------
        TransformSupport
            Dynamic FX and compilation are supported; halo execution is not,
            and forward capture requires a full graph.
        """
        return self._canonical_transforms

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        device: torch.device | str | None = None,
        validate_inputs: bool = False,
    ) -> AIMNet2Model:
        """Restore one native AIMNet2 checkpoint in evaluation mode.

        Parameters
        ----------
        path : str or pathlib.Path
            Native safetensors checkpoint with an AIMNet2 construction record.
        device : torch.device or str, optional
            Device on which to construct and load the model; defaults to the current CUDA device.
        validate_inputs : bool, optional
            Whether prepared-mapping forward calls enable optional eager value
            diagnostics. Tensor type, shape, dtype, and device checks always run.
            Defaults to ``False``.

        Returns
        -------
        AIMNet2Model
            Restored model in evaluation mode.
        """
        from nvalchemi_models.registry import _load_registered_model

        return _load_registered_model(
            path,
            device=device,
            validate_inputs=validate_inputs,
            expected_model_type=cls,
        )

    def make_predictor(
        self,
        example_batch: Mapping[str, torch.Tensor | int | None],
        request: PotentialRequest,
        *,
        compile_derivatives: bool = False,
        freeze_parameters: bool = True,
        auto_convert_inputs: bool = False,
    ) -> Callable[[Mapping[str, torch.Tensor | int | None]], PotentialOutputs]:
        """Build a detached predictor for this model and request.

        Parameters
        ----------
        example_batch : mapping of str to torch.Tensor, int, or None
            Raw AIMNet2 matrix inputs used to select the geometry route. Python
            ``num_systems`` is accepted by the runner sizing boundary.
        request : PotentialRequest
            Requested outputs among energy, atomic energies, forces, stress,
            charges, and spin charges. Base AIMNet2 returns zero
            ``spin_charges``; AIMNet2-NSE predicts them.
        compile_derivatives : bool, default=False
            Whether geometry and requested derivatives are compiled with the
            model call.
        freeze_parameters : bool, default=True
            Freeze parameters in place before preparing prediction. Pass ``False``
            to preserve current trainability. Module modes are preserved.
        auto_convert_inputs : bool, default=False
            Whether to enable shape and dtype conversions explicitly declared
            by this model's input specification. Native inputs are required by
            default, and conversion does not fill scientific defaults.

        Returns
        -------
        Callable
            Predictor accepting compatible raw matrix batches and returning
            only requested outputs. Energy is float64 ``[B,1]`` eV,
            ``atomic_energies`` is float64 ``[N]`` eV, and charge outputs are
            float32 ``[N]`` elementary charges. Forces and stress use float32
            ``[N,3]`` eV/Angstrom and ``[B,3,3]`` eV/Angstrom cubed. Predictor
            outputs are detached and do not populate parameter ``.grad`` fields.

        Raises
        ------
        ValueError
            If requested outputs, conditioning, or matrix geometry are invalid.
        RuntimeError
            If derivative prediction is attempted in inference mode or guarded
            module modes or state metadata become incompatible.

        Notes
        -----
        Module modes are preserved. Parameters are frozen in place by default;
        pass ``freeze_parameters=False`` to preserve trainability.
        ``validate_inputs=True`` enables optional eager value checks; structural,
        mode, and state-metadata guards always run. Compatible
        parameter or buffer identity replacement rebuilds this predictor;
        in-place numerical updates and supported matrix sizes remain live.

        Examples
        --------
        Given an AIMNet2 model and compatible ``batch`` mapping:

        >>> from nvalchemi_models.potentials import PotentialRequest
        >>> predictor = model.make_predictor(batch, PotentialRequest(("energy",)))
        >>> energy = predictor(batch)["energy"]
        """
        return make_predictor(
            self,
            example_batch,
            request,
            compile_derivatives=compile_derivatives,
            freeze_parameters=freeze_parameters,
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

    def export_construction(self) -> AIMNet2Construction:
        """Return the versioned data used to construct a fresh AIMNet2 model.

        Returns
        -------
        AIMNet2Construction
            Immutable architecture and semantic defaults. Parameter and buffer
            values remain in the model state and are not included.
        """
        return AIMNet2Construction(config=self.config)

    @classmethod
    def from_construction(
        cls,
        construction: AIMNet2Construction,
        *,
        device: torch.device | str | None = None,
        validate_inputs: bool = False,
    ) -> AIMNet2Model:
        """Initialize a fresh AIMNet2 model from its versioned construction.

        Parameters
        ----------
        construction : AIMNet2Construction
            Immutable architecture and semantic defaults.
        device : torch.device or str or None, optional
            Supported construction device; ``None`` uses AIMNet2's existing
            default-device policy.
        validate_inputs : bool, default=False
            Enable optional eager data-dependent input diagnostics. Structural
            tensor checks remain active when this is false.

        Returns
        -------
        AIMNet2Model
            Newly initialized model with the requested configuration.

        Raises
        ------
        TypeError
            If ``construction`` is not an :class:`AIMNet2Construction` record.

        Notes
        -----
        This method creates fresh neural weights. Use
        :func:`nvalchemi_models.load_model` to restore saved checkpoint tensors.
        """
        if type(construction) is not AIMNet2Construction:
            raise TypeError("AIMNet2 construction must be an AIMNet2Construction record")
        return cls(construction.config, device=device, validate_inputs=validate_inputs)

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
            Raw AIMNet2 matrix input used to select its geometry route. Python
            ``num_systems`` is accepted by the runner sizing boundary.
        request : PotentialRequest
            Requested outputs among energy, atomic energies, forces, stress,
            charges, and spin charges. Base AIMNet2 returns zero
            ``spin_charges``; AIMNet2-NSE predicts them.
        auto_convert_inputs : bool, default=False
            Whether to enable shape and dtype conversions explicitly declared
            by this model's input specification. Native inputs are required by
            default, and conversion does not fill scientific defaults.

        Returns
        -------
        Callable
            Training runner accepting compatible raw matrix batches and
            returning only requested values. Outputs retain parameter gradients.
            Standard shapes are energy ``[B,1]`` and atomic energies ``[N]`` in
            float64 eV, forces ``[N,3]`` in eV/Angstrom, stress ``[B,3,3]`` in
            eV/Angstrom cubed, and charges ``[N]`` in float32 elementary charges.

        Raises
        ------
        RuntimeError
            If constructed or called inside ``torch.inference_mode()``, or if
            guarded module modes or state metadata change.
        ValueError
            If requested outputs or matrix geometry are unsupported.

        Notes
        -----
        The runner preserves module modes and parameter trainability. It enables
        autograd independently of ``model.training``; requested force/stress
        derivatives retain graphs for parameter-loss gradients. Nonperiodic
        force training needs no cell; stress requires compatible cell geometry.
        Construction and calls support ``torch.no_grad()``. Geometry preparation
        uses owned targets for ordinary caller tensors.
        """
        return make_training_runner(
            self,
            example_batch,
            request,
            auto_convert_inputs=auto_convert_inputs,
        )

    def validate_prepared_inputs(
        self, inputs: Mapping[str, torch.Tensor], *, check_values: bool = False
    ) -> None:
        """Validate one prepared matrix mapping before numerical execution.

        Parameters
        ----------
        inputs : mapping of str to torch.Tensor
            Required atom, graph, neighbor, vector, and charge tensors. NSE also
            requires ``spin``; ``matrix_distances`` and base-variant ``spin``
            are optional.
        check_values : bool, default=False
            Enable eager membership, grouping, valid-prefix, finite-geometry,
            and optional distance-agreement diagnostics.

        Raises
        ------
        TypeError
            If the input is not a mapping of tensors.
        ValueError
            If keys, shapes, dtypes, devices, or enabled value diagnostics
            violate the prepared AIMNet2 contract.

        Notes
        -----
        Structural validation always runs. The caller must supply valid neighbor
        indices in the contiguous prefix specified by ``num_neighbors``, even
        when eager value checks are disabled or skipped during symbolic capture.
        """
        if not isinstance(inputs, Mapping):
            raise TypeError("AIMNet2 inputs must be a tensor mapping")
        missing = self.spec.required_inputs - inputs.keys()
        unknown = inputs.keys() - (self.spec.required_inputs | self.spec.optional_inputs)
        if missing:
            raise ValueError(f"AIMNet2 inputs are missing required keys: {sorted(missing)}")
        if unknown:
            raise ValueError(f"AIMNet2 inputs contain undeclared keys: {sorted(unknown)}")
        if any(not isinstance(value, torch.Tensor) for value in inputs.values()):
            raise TypeError("AIMNet2 model inputs must be tensors")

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
        expected_matrix_shape = (*neighbors.shape, 3)
        if vectors.shape != expected_matrix_shape or vectors.dtype != torch.float32:
            raise ValueError("matrix_vectors must be float32 [N,K,3]")
        distances = inputs.get("matrix_distances")
        if distances is not None and (
            distances.shape != neighbors.shape or distances.dtype != torch.float32
        ):
            raise ValueError("matrix_distances must be float32 [N,K]")

        batch_size = batch_ptr.shape[0] - 1
        charge = inputs["charge"]
        validate_native_field(charge, name="charge", batch_size=batch_size, device=self.device)
        spin = inputs.get("spin")
        if spin is not None:
            validate_native_field(spin, name="spin", batch_size=batch_size, device=self.device)
        if self.config.variant == "aimnet2-nse":
            if spin is None:
                raise ValueError("AIMNet2-NSE requires the spin field")
        self._validate_execution(inputs)

        if check_values and not skip_eager_validation():
            if atomic_numbers.numel():
                in_table = (atomic_numbers >= 0) & (atomic_numbers < self.element_support.shape[0])
                if not bool(in_table.all()):
                    raise ValueError("atomic_numbers must lie within the supported element table")
                if not bool(self.element_support[atomic_numbers].all()):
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
            valid_prefix = (
                torch.arange(neighbors.shape[1], dtype=torch.int32, device=neighbors.device)[
                    None, :
                ]
                < counts[:, None]
            )
            if bool((counts < 0).any()) or bool((counts > neighbors.shape[1]).any()):
                raise ValueError("num_neighbors values must lie in [0,K]")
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

    def _prepare_optimized_execution(
        self, *, example_inputs: Mapping[str, torch.Tensor] | None
    ) -> AIMNet2Model:
        # The preparation hook runs on the independently reconstructed frozen
        # model. Derived interaction weights are local to that snapshot.
        if any(module.training for module in self.modules()):
            raise ValueError("AIMNet2 optimized execution requires model.eval()")
        config = self.config
        basis, cutoff = self.radial_embedding.basis, self.radial_embedding.cutoff
        if (
            config.variant not in ("aimnet2", "aimnet2-nse")
            or config.feature_channels != 16
            or config.num_radial_basis != 16
            or config.num_vector_combinations != 12
            or len(self.interactions) != 3
            or not isinstance(basis, ShiftedGaussianBasis)
            or not isinstance(cutoff, CosineCutoff)
            or basis.centers.shape != (16,)
            or basis.width.numel() != 1
            or cutoff.cutoff.numel() != 1
        ):
            raise ValueError(
                "AIMNet2 optimized execution requires the C16/R16/V12 radial configuration "
                "with three interactions"
            )
        if self.device.type != "cuda":
            raise ValueError("AIMNet2 optimized execution requires a CUDA device")
        if any(
            tensor.dtype != torch.float32
            or tensor.device != self.device
            or not tensor.is_contiguous()
            for tensor in (*self.parameters(), basis.centers, basis.width, cutoff.cutoff)
        ):
            raise ValueError("AIMNet2 optimized execution requires contiguous FP32 model state")

        from ._cute._dispatch import _AIMNet2OptimizedRouteUnavailable, select_route

        properties = torch.cuda.get_device_properties(self.device)
        capability = (properties.major, properties.minor)
        route = select_route(
            properties.name,
            capability,
            self.charge_channels,
            multiprocessor_count=properties.multi_processor_count,
        )
        if route is None:
            raise _AIMNet2OptimizedRouteUnavailable(
                f"AIMNet2 optimized execution has no CUDA route for "
                f"{properties.name!r} with capability {capability}"
            )
        from nvalchemi_models._kernels.fastf32.runtime import require_cute_runtime

        require_cute_runtime(self.device)

        from ._cute._backend import _CuTeEnvironments

        if self.charge_channels == 2:
            self._pack_nse_interactions()
        self._cute_environments = _CuTeEnvironments(
            route, properties.shared_memory_per_block
        ).eval()
        return self

    def _pack_nse_interactions(self) -> None:
        """Prepare the leading-norm input order on the frozen NSE snapshot."""
        norm_width = self.charge_channels * self.config.num_vector_combinations
        scalar_width = self.charge_channels * self.config.num_radial_basis
        for interaction in self.interactions[1:]:
            interaction[0] = _NormsFirstLinear(interaction[0], norm_width, scalar_width)
        self._nse_norm_width = norm_width

    def _validate_optimized_context(self) -> None:
        if torch.is_autocast_enabled("cuda"):
            raise RuntimeError("CUDA autocast is unsupported for AIMNet2 optimized execution")

    def _build_execution_operations(
        self, *, mode: str, state: str, example_inputs: Mapping[str, torch.Tensor] | None
    ) -> tuple[OperationBinding, ...]:
        if mode != "optimized":
            return ()
        backend = self._cute_environments
        derivatives = DerivativeSupport(
            forward=True,
            input_adjoints=True,
            parameter_gradients=False,
            force_stress_parameter_gradients=False,
        )
        transforms = replace(self.canonical_transforms, fullgraph_derivatives_required=True)
        return (
            OperationBinding(
                path="initial_environment",
                canonical=self._environment,
                canonical_name="warp",
                alternatives=(
                    OperationCandidate(
                        name="cute",
                        operation=backend.initial,
                        eligibility="eligible",
                        group="aimnet2_environment",
                        derivatives=derivatives,
                        transforms=transforms,
                        numerical_policy="cute",
                        restrictions=(
                            "CuTe supports first input adjoints",
                            "zero-size and out-of-envelope matrix shapes use native Warp",
                        ),
                    ),
                ),
            ),
            OperationBinding(
                path="paired_environment",
                canonical=self._packed_paired_environment,
                canonical_name="warp",
                alternatives=(
                    OperationCandidate(
                        name="cute",
                        operation=backend.paired,
                        eligibility="eligible",
                        group="aimnet2_environment",
                        derivatives=derivatives,
                        transforms=transforms,
                        numerical_policy="cute",
                    ),
                ),
            ),
        )

    def _charge_targets(self, charge: torch.Tensor, spin: torch.Tensor) -> torch.Tensor:
        """Build AIMNet2 charge or charge-spin conservation targets.

        Parameters
        ----------
        charge, spin : torch.Tensor
            Per-graph charge and spin values.

        Returns
        -------
        torch.Tensor
            One target per conservation channel and molecule.
        """
        if self.config.variant == "aimnet2":
            return charge[:, None]
        return charge_spin_to_alpha_beta(charge, spin)

    def _environment(
        self,
        features: torch.Tensor,
        neighbors: torch.Tensor,
        packed_basis: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate scalar/vector environment invariants from packed radial data.

        Parameters
        ----------
        features : torch.Tensor, shape (N, C, R)
            Per-atom feature channels expanded over radial basis functions.
        neighbors : torch.Tensor, shape (N, K)
            Rectangular neighbor indices with padding markers.
        packed_basis : torch.Tensor, shape (N, K, R, 4)
            Packed scalar and Cartesian-vector radial basis values.

        Returns
        -------
        torch.Tensor
            Per-atom invariant environment features.
        """
        # ConvSV's packed kernel requires a contiguous feature layout.
        return scalar_vector_invariants(
            conv_sv_2d_sp(features, neighbors, packed_basis),
            self.atomic_projection,
        )

    def _packed_charge_moments(
        self,
        channels: torch.Tensor,
        neighbors: torch.Tensor,
        packed_basis: torch.Tensor,
    ) -> torch.Tensor:
        """Compute charge moments through the checkpoint-parity ConvSV path.

        Parameters
        ----------
        channels : torch.Tensor, shape (N, C)
            Per-atom charge channels expanded over configured radial features.
        neighbors : torch.Tensor, shape (N, K)
            Rectangular neighbor indices with padding markers.
        packed_basis : torch.Tensor, shape (N, K, R, 4)
            Packed scalar and Cartesian-vector radial basis values.

        Returns
        -------
        torch.Tensor
            Per-atom scalar/vector charge moments.
        """
        expanded = channels[..., None].expand(-1, -1, self.config.num_radial_basis).contiguous()
        return conv_sv_2d_sp(expanded, neighbors, packed_basis)

    def _packed_paired_environment(
        self,
        features: torch.Tensor,
        channels: torch.Tensor,
        neighbors: torch.Tensor,
        packed_basis: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self._environment(features, neighbors, packed_basis),
            self._packed_charge_moments(channels, neighbors, packed_basis),
        )

    def _paired_interaction_input(
        self,
        features: torch.Tensor,
        channels: torch.Tensor,
        neighbors: torch.Tensor,
        packed_basis: torch.Tensor | None,
        operation_table: Mapping[str, Callable] | None,
        cute_inputs: tuple[torch.Tensor, ...] | None,
    ) -> torch.Tensor:
        if cute_inputs is None:
            atomic, charge_moments = self._packed_paired_environment(
                features, channels, neighbors, packed_basis
            )
        else:
            atomic, charge_moments = operation_table["paired_environment"](
                features, channels, *cute_inputs
            )
        if self.charge_channels == 2:
            norm_width = self._nse_norm_width
            if cute_inputs is None and features.is_cuda and skip_eager_validation():
                # Canonical and shape-fallback capture keep the portable boundary.
                assembled = portable_interaction_input(
                    features, atomic, channels, charge_moments, self.charge_projection
                )
                if norm_width:
                    return _norms_first_columns(
                        assembled, norm_width, charge_moments.shape[1:-1].numel()
                    )
                return assembled
            if norm_width:
                return _norms_first_interaction_input(
                    features, atomic, channels, charge_moments, self.charge_projection
                )
        charge_environment = scalar_vector_invariants(charge_moments, self.charge_projection)
        return torch.cat(
            (features.flatten(start_dim=1), atomic, channels, charge_environment), dim=-1
        )

    def forward(
        self,
        inputs: Mapping[str, torch.Tensor],
        *,
        halo: object | None = None,
    ) -> PotentialOutputs:
        """Evaluate a prepared AIMNet2 matrix mapping.

        Parameters
        ----------
        inputs : mapping of str to torch.Tensor
            Canonical tensors accepted by :meth:`validate_prepared_inputs`.
            ``matrix_vectors [N,K,3]`` use neighbor-minus-central direction;
            optional ``matrix_distances [N,K]`` supplies cached valid-slot norms.
        halo : object or None, keyword-only
            Distributed execution context. AIMNet2 does not support halo calls.

        Returns
        -------
        PotentialOutputs
            Insertion-ordered direct outputs: float64 energy ``[B,1]`` and
            atomic energies ``[N]`` in eV, followed by float32 charges and spin
            charges ``[N]`` in elementary-charge units.

        Raises
        ------
        TypeError
            If ``inputs`` is not a tensor mapping.
        ValueError
            If the prepared input contract is violated or ``halo`` is provided.

        Notes
        -----
        Raw positions, cells, lattice shifts, and matrix padding are prepared by
        :func:`nvalchemi_models.geometry.matrix_geometry` or a shared runner.
        Padded slots are masked before radial evaluation, Coulomb terms, and
        neighbor gathers. Base AIMNet2 ignores optional spin and returns zero
        spin charges; AIMNet2-NSE requires spin and returns both charge channels.
        """
        return self._forward_with_operations(inputs, operation_table=None, halo=halo)

    def _forward_with_operations(
        self,
        inputs: Mapping[str, torch.Tensor],
        *,
        operation_table: Mapping[str, Callable] | None,
        halo: object | None,
    ) -> PotentialOutputs:
        if halo is not None:
            raise ValueError("AIMNet2 canonical execution does not support halo contexts")
        self.validate_prepared_inputs(inputs, check_values=self.validate_inputs)
        atomic_numbers = inputs["atomic_numbers"]
        batch_idx = inputs["batch_idx"]
        batch_ptr = inputs["batch_ptr"]
        neighbor_matrix = inputs["neighbor_matrix"]
        num_neighbors = inputs["num_neighbors"]
        matrix_vectors = inputs["matrix_vectors"]
        num_atoms = atomic_numbers.shape[0]
        num_graphs = batch_ptr.shape[0] - 1
        charge, spin = normalize_charge_spin(
            inputs["charge"],
            inputs.get("spin"),
            batch_size=num_graphs,
            device=self.device,
            dtype=self.embedding.weight.dtype,
            variant=self.config.variant,
        )

        slot_indices = torch.arange(
            neighbor_matrix.shape[1], dtype=torch.int32, device=neighbor_matrix.device
        )[None, :]
        valid_prefix = slot_indices < num_neighbors[:, None]
        padded_neighbors = torch.where(
            valid_prefix,
            neighbor_matrix,
            torch.full_like(neighbor_matrix, num_atoms),
        )
        safe_neighbors, valid = neighbor_matrix_gather_indices(padded_neighbors, num_atoms)
        vectors = torch.where(valid[..., None], matrix_vectors, torch.zeros_like(matrix_vectors))
        vector_norms = torch.linalg.vector_norm(vectors, dim=-1)
        supplied_distances = inputs.get("matrix_distances")
        distances = (
            vector_norms
            if supplied_distances is None
            else torch.where(valid, supplied_distances, torch.zeros_like(supplied_distances))
        )
        unit_vectors = vectors / vector_norms.clamp_min(torch.finfo(vectors.dtype).eps)[..., None]
        unit_vectors = torch.where(valid[..., None], unit_vectors, torch.zeros_like(unit_vectors))
        cute_inputs = None
        packed_basis = None
        if operation_table is not None and self._cute_environments.supports_shape(neighbor_matrix):
            # CuTe expects valid indices in the counted prefix. For the
            # uncounted route, mark an invalid interior slot inactive (-1) so
            # only the trailing padding sentinel stops traversal.
            if not self._cute_environments.route.paired_counted:
                padded_cute_neighbors = torch.where(valid_prefix & ~valid, -1, padded_neighbors)
            else:
                padded_cute_neighbors = padded_neighbors
            cute_inputs = (
                padded_cute_neighbors.contiguous(),
                distances.contiguous(),
                unit_vectors.contiguous(),
                valid.contiguous(),
                num_neighbors.contiguous(),
                self.radial_embedding.basis.centers,
                self.radial_embedding.basis.width,
                self.radial_embedding.cutoff.cutoff,
                self.atomic_projection,
            )
        else:
            scalar_basis, _ = self.radial_embedding(distances)
            scalar_basis = scalar_basis * valid[..., None]
            packed_basis = torch.cat(
                (
                    scalar_basis[..., None],
                    scalar_basis[..., None] * unit_vectors[..., None, :],
                ),
                dim=-1,
            )
        features = self.embedding(atomic_numbers).reshape(
            num_atoms, self.config.feature_channels, self.config.num_radial_basis
        )
        targets = self._charge_targets(charge, spin)

        atomic_environment = (
            self._environment(features, padded_neighbors, packed_basis)
            if cute_inputs is None
            else operation_table["initial_environment"](features, *cute_inputs)
        )
        initial = self.interactions[0](
            torch.cat((features.flatten(start_dim=1), atomic_environment), dim=-1)
        )
        raw_charge, flexibility, delta_features = torch.split(
            initial,
            (self.charge_channels, self.charge_channels, features.shape[1] * features.shape[2]),
            dim=-1,
        )
        channels = self.nse(targets, raw_charge, flexibility, batch_idx)
        features = features + delta_features.reshape_as(features)

        for interaction in self.interactions[1:-1]:
            interaction_input = self._paired_interaction_input(
                features, channels, padded_neighbors, packed_basis, operation_table, cute_inputs
            )
            update = interaction(interaction_input)
            delta_charge, flexibility, delta_features = torch.split(
                update,
                (
                    self.charge_channels,
                    self.charge_channels,
                    features.shape[1] * features.shape[2],
                ),
                dim=-1,
            )
            channels = self.nse(targets, channels + delta_charge, flexibility, batch_idx)
            features = features + delta_features.reshape_as(features)

        interaction_input = self._paired_interaction_input(
            features, channels, padded_neighbors, packed_basis, operation_table, cute_inputs
        )
        representation = self.interactions[-1](interaction_input)
        learned_energy = self.energy(representation).squeeze(-1)
        if self.config.variant == "aimnet2":
            charges = channels.squeeze(-1)
            spin_charges = torch.zeros_like(charges)
        else:
            charges, spin_charges = alpha_beta_to_charge_spin(channels)
        neighbor_charges = gather_neighbor_matrix(charges, safe_neighbors, valid)
        pair_terms = self.short_range_coulomb(
            charges[:, None] * neighbor_charges,
            torch.where(valid, distances, torch.ones_like(distances)),
        )
        short_range_energy = torch.where(valid, pair_terms, torch.zeros_like(pair_terms)).sum(dim=1)
        atomic_energies, total_energy = self.energy_head.atomic_and_total_energy(
            learned_energy,
            atomic_numbers,
            batch_idx,
            num_graphs,
            batch_ptr=batch_ptr,
            atomic_energy_offset=-short_range_energy,
        )
        return {
            "energy": total_energy.unsqueeze(-1),
            "atomic_energies": atomic_energies,
            "charges": charges,
            "spin_charges": spin_charges,
        }


register_model_type(
    "aimnet2",
    model_class=AIMNet2Model,
    construction_type=AIMNet2Construction,
    construction_version=1,
)
