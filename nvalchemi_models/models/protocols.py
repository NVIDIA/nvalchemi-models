# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Structural lifecycle type for native tensor-mapping atomistic models."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Protocol, Self, TypeVar

import torch
from pydantic import BaseModel
from torch import nn

from nvalchemi_models.execution import DerivativeSupport, TransformSupport
from nvalchemi_models.potentials import PotentialOutputs
from nvalchemi_models.specs import ModelSpec

__all__ = ("NativeModel",)

ConfigT = TypeVar("ConfigT", bound=BaseModel, covariant=True)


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
