# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Structural lifecycle type for native tensor-mapping atomistic models."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, Protocol, Self, TypeVar

import torch
from pydantic import BaseModel
from torch import nn

from nvalchemi_models.execution import (
    DerivativeSupport,
    OperationBinding,
    OptimizedGraphInputs,
    TransformSupport,
)
from nvalchemi_models.potentials import PotentialOutputs, PotentialRequest
from nvalchemi_models.specs import ModelSpec

if TYPE_CHECKING:
    from nvalchemi_models.geometry import GeometryContext

__all__ = ("NativeModel", "OptimizedFamilyExecution", "OptimizedGraphInputs")

ConfigT = TypeVar("ConfigT", bound=BaseModel, covariant=True)

_RawBatch = Mapping[str, torch.Tensor | int | None]


class OptimizedFamilyExecution(Protocol):
    """Typed owner hooks behind the public preparation and predictor factories.

    A native family's ``_prepare_optimized_execution(example_inputs=None)``
    creates an independent frozen module; the static owner's optional binder
    shares read-only packs with a distinct predictor-local registered module.
    A bound owner can declare a graph policy and/or the other hooks below;
    ``None`` denotes an unsupported optional hook (legacy omission is allowed).
    This protocol describes family integration, not an external binding or
    custom-calculation composition API.

    Raw validation/query receives original caller metadata before normalization.
    Tensor transforms do not mutate caller inputs or retain graph topology.
    Numerical hooks are registered bound methods visible to the compiler.
    Context checks run on the hot path; full frozen-state audits run explicitly
    or during setup. Extra-state validation augments, not replaces, the common
    registered-state guard.

    Complete compilation traces a private deep copy of the owner. If ordinary
    copying would retain pointer-bound packs, cached identities, or guards
    tied to the original tensors, implement ``__deepcopy__`` using the supplied
    memo and rebuild the plan and guards against the copied registered tensors.
    """

    _optimized_graph_inputs: OptimizedGraphInputs | None
    _prepare_optimized_batch: Callable[[_RawBatch], _RawBatch] | None
    _validate_optimized_batch: Callable[[_RawBatch], None] | None
    _validate_optimized_raw_inputs: Callable[[_RawBatch], None] | None
    _requires_optimized_rebind: Callable[[_RawBatch], bool] | None
    _validate_optimized_context: Callable[[], None] | None
    _validate_optimized_state: Callable[[], None] | None
    _validate_optimized_extra_state: Callable[[], None] | None

    def _bind_optimized_execution(
        self, *, example_batch: _RawBatch, request: PotentialRequest
    ) -> nn.Module:
        """Stage a distinct frozen owner without modifying existing ownership."""
        ...

    def _prepare_optimized_geometry(
        self, batch: _RawBatch, *, forces: bool, stress: bool, diagnostics: bool
    ) -> tuple[Mapping[str, torch.Tensor], GeometryContext]:
        """Return family core inputs and compatible derivative targets."""
        ...

    def _build_execution_operations(
        self,
        *,
        mode: str,
        state: Literal["live", "specialized"],
        example_inputs: Mapping[str, torch.Tensor] | None,
    ) -> Sequence[OperationBinding]:
        """Declare canonical call sites and public candidate records without mutation."""
        ...

    def _forward_with_operations(
        self,
        inputs: Mapping[str, torch.Tensor],
        *,
        operation_table: Mapping[str, Callable[..., Any]],
        halo: object | None,
    ) -> Mapping[str, torch.Tensor]:
        """Apply the immutable invocation-local operation selections."""
        ...


class NativeModel(Protocol[ConfigT]):
    """Execution and reconstruction contract implemented by native models.

    Shared prediction and training runners plus ``load_model`` and
    ``save_model`` operate on this structural model boundary directly. The
    construction export/rebuild methods below support explicit checkpoint
    registration; execution-only integrations need not call lifecycle
    convenience methods on the model.

    Attributes
    ----------
    config : ConfigT
        Read-only normalized family configuration.
    device : torch.device
        Device containing model parameters and buffers.
    validate_inputs : bool
        Whether forward calls enable optional eager value diagnostics. Structural
        tensor checks remain active regardless of this setting.
    spec : ModelSpec
        Immutable prepared-input and output contract.
    canonical_derivatives : DerivativeSupport
        Tested derivative and parameter-gradient capabilities.
    canonical_transforms : TransformSupport
        Tested symbolic tracing, compilation, and halo capabilities.
    """

    @property
    def config(self) -> ConfigT:
        """Return the immutable normalized family configuration."""
        ...

    @property
    def device(self) -> torch.device:
        """Return the device holding model parameters and buffers."""
        ...

    @property
    def validate_inputs(self) -> bool:
        """Return whether optional eager value diagnostics are enabled."""
        ...

    @property
    def spec(self) -> ModelSpec:
        """Return the immutable prepared-input and output contract.

        Returns
        -------
        ModelSpec
            Required and optional inputs with direct and derived outputs.
        """
        ...

    @property
    def canonical_derivatives(self) -> DerivativeSupport:
        """Return tested derivative and parameter-gradient support.

        Returns
        -------
        DerivativeSupport
            Forward, input-adjoint, parameter-gradient, and second-derivative
            capabilities for the canonical model route.
        """
        ...

    @property
    def canonical_transforms(self) -> TransformSupport:
        """Return tested symbolic tracing and compilation support.

        Returns
        -------
        TransformSupport
            Dynamic FX, compilation, fullgraph, and halo capabilities.
        """
        ...

    def __call__(
        self, inputs: Mapping[str, torch.Tensor], *, halo: object | None = None
    ) -> PotentialOutputs:
        """Evaluate one prepared tensor mapping.

        Parameters
        ----------
        inputs : mapping of str to torch.Tensor
            Canonical inputs prepared according to :attr:`spec`.
        halo : object or None, keyword-only
            Optional halo context when enabled by :attr:`canonical_transforms`.

        Returns
        -------
        PotentialOutputs
            Direct outputs in mapping declaration order.
        """
        ...

    def validate_prepared_inputs(
        self, inputs: Mapping[str, torch.Tensor], *, check_values: bool = False
    ) -> None:
        """Validate one prepared tensor mapping.

        Parameters
        ----------
        inputs : mapping of str to torch.Tensor
            Canonical inputs prepared according to :attr:`spec`.
        check_values : bool, default=False
            Enable eager data-dependent diagnostics. Required keys, tensor
            shapes, dtypes, and devices are checked regardless.

        Raises
        ------
        TypeError
            If inputs are not a tensor mapping.
        ValueError
            If structural requirements or enabled value checks fail.
        """
        ...

    def export_construction(self) -> BaseModel:
        """Return a frozen JSON record of the current model construction.

        Returns
        -------
        pydantic.BaseModel
            Versioned model construction, including semantic defaults and any
            representation choices needed to rebuild the live model.
        """
        ...

    @classmethod
    def from_construction(
        cls,
        construction: BaseModel,
        *,
        device: torch.device | str | None = None,
        validate_inputs: bool = False,
    ) -> Self:
        """Construct this family from its typed versioned record.

        Parameters
        ----------
        construction : pydantic.BaseModel
            Validated immutable construction record for this family.
        device : torch.device or str or None, optional
            Device supported by the model. ``None`` uses its native default.
        validate_inputs : bool, default=False
            Whether prepared mapping calls enable optional eager value checks.

        Returns
        -------
        Self
            Fresh model in its specified representation and construction state.
        """
        ...

    def train(self, mode: bool = True) -> Self:
        """Set the model and submodule training mode and return this model."""
        ...

    def eval(self) -> Self:
        """Set the model and submodule evaluation mode and return this model."""
        ...

    def to(self, *args: Any, **kwargs: Any) -> Self:
        """Move or cast model parameters and buffers and return this model."""
        ...

    def parameters(self, recurse: bool = True) -> Iterable[nn.Parameter]:
        """Iterate over model parameters, optionally including submodules.

        Parameters
        ----------
        recurse : bool, default=True
            Whether to include parameters in submodules.

        Returns
        -------
        Iterable[torch.nn.Parameter]
            Model parameters.
        """
        ...
