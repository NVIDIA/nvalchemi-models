# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Smooth radial cutoff functions and state-owning modules.

Each function is paired with a module that stores its scalar construction
parameters as persistent buffers for use in model state dictionaries.
"""

import math
from functools import partial
from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict, PositiveFloat, PositiveInt, model_validator
from torch import nn

from nvalchemi_models.nn._radial.protocols import CutoffFunction

__all__ = (
    "CutoffFunction",
    "CutoffFunctionConfig",
    "cosine_cutoff",
    "CosineCutoff",
    "polynomial_cutoff",
    "PolynomialCutoff",
    "xplor_cutoff",
    "XPLORCutoff",
    "exponential_cutoff",
    "ExponentialCutoff",
    "make_cutoff",
    "make_cutoff_function",
)


class CutoffFunctionConfig(BaseModel):
    """Serializable construction settings for one generic radial cutoff function.

    Parameters
    ----------
    kind : {"cosine", "exponential", "polynomial", "xplor"}, optional
        Built-in cutoff family. Default is ``"exponential"``.
    order : int, optional
        Polynomial order used only by ``"polynomial"``. Default is ``5``.
    onset : float or None, optional
        XPLOR switching onset. It is required only by ``"xplor"``.

    Raises
    ------
    ValueError
        If XPLOR lacks an onset or another cutoff kind receives one.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["cosine", "exponential", "polynomial", "xplor"] = "exponential"
    order: PositiveInt = 5
    onset: PositiveFloat | None = None

    @model_validator(mode="after")
    def _validate_parameters(self) -> "CutoffFunctionConfig":
        """Validate parameters specific to the selected cutoff family.

        Returns
        -------
        CutoffFunctionConfig
            This validated cutoff specification.

        Raises
        ------
        ValueError
            If XPLOR lacks ``onset`` or another family specifies it.
        """
        if self.kind == "xplor" and self.onset is None:
            raise ValueError("xplor cutoff requires onset")
        if self.kind != "xplor" and self.onset is not None:
            raise ValueError("only xplor cutoff accepts onset")
        return self


def cosine_cutoff(distances: torch.Tensor, cutoff: torch.Tensor) -> torch.Tensor:
    """Evaluate a cosine cutoff envelope.

    Parameters
    ----------
    distances : torch.Tensor
        Distances at which to evaluate the envelope.
    cutoff : torch.Tensor
        Broadcastable positive cutoff radius.

    Returns
    -------
    torch.Tensor
        Envelope equal to one at zero and zero at and beyond ``cutoff``.
    """
    envelope = 0.5 * (torch.cos(torch.pi * distances / cutoff) + 1.0)
    return torch.where(distances < cutoff, envelope, torch.zeros_like(envelope))


class CosineCutoff(nn.Module):
    """State-owning cosine cutoff envelope.

    Parameters
    ----------
    cutoff : float
        Positive cutoff radius.
    dtype : torch.dtype, optional
        Buffer dtype. Default is ``torch.float32``.
    """

    def __init__(self, cutoff: float, *, dtype: torch.dtype = torch.float32) -> None:
        """Initialize a persistent cosine-cutoff radius.

        Parameters
        ----------
        cutoff : float
            Positive cutoff radius.
        dtype : torch.dtype, optional
            Buffer dtype. Default is ``torch.float32``.
        """
        super().__init__()
        self.register_buffer("cutoff", torch.tensor(cutoff, dtype=dtype))

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        """Evaluate the cosine envelope.

        Parameters
        ----------
        distances : torch.Tensor
            Distances at which to evaluate the envelope.

        Returns
        -------
        torch.Tensor
            Envelope values with the same shape as ``distances``.
        """
        return cosine_cutoff(distances, self.cutoff)


def polynomial_cutoff(
    distances: torch.Tensor,
    cutoff: torch.Tensor,
    order: torch.Tensor | int,
    *,
    factored: bool = False,
) -> torch.Tensor:
    """Evaluate a polynomial cutoff envelope.

    Parameters
    ----------
    distances : torch.Tensor
        Distances at which to evaluate the envelope.
    cutoff : torch.Tensor
        Broadcastable positive cutoff radius.
    order : torch.Tensor or int
        Positive polynomial order. Tensor orders are accepted to preserve
        captured execution; module and configuration construction validate
        their static order values.
    factored : bool, default=False
        Whether to use the source-factored polynomial evaluation form.

    Returns
    -------
    torch.Tensor
        Envelope values, zero at and beyond ``cutoff``.
    """
    if isinstance(order, int) and order < 1:
        raise ValueError("polynomial cutoff order must be positive")
    scaled = distances / cutoff
    if factored:
        p = order
        a = -((p + 1.0) * (p + 2.0) / 2.0)
        b = p * (p + 2.0)
        c = -(p * (p + 1.0) / 2.0)
        envelope = 1.0 + torch.pow(scaled, p) * (a + scaled * (b + c * scaled))
        return torch.where(distances < cutoff, envelope, torch.zeros_like(envelope))
    envelope = (
        1.0
        - ((order + 1.0) * (order + 2.0) / 2.0) * torch.pow(scaled, order)
        + order * (order + 2.0) * torch.pow(scaled, order + 1)
        - (order * (order + 1.0) / 2.0) * torch.pow(scaled, order + 2)
    )
    return torch.where(distances < cutoff, envelope, torch.zeros_like(envelope))


class PolynomialCutoff(nn.Module):
    """State-owning polynomial cutoff envelope.

    Parameters
    ----------
    cutoff : float
        Positive cutoff radius.
    order : int, optional
        Polynomial order. Default is ``5``.
    factored : bool, default False
        Whether to evaluate the source-factored polynomial form, which preserves
        its FP32 rounding behavior.
    dtype : torch.dtype, optional
        Cutoff buffer dtype. Default is ``torch.float32``.
    """

    def __init__(
        self,
        cutoff: float,
        order: int = 5,
        *,
        factored: bool = False,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        """Initialize the cutoff buffers and evaluation form."""
        super().__init__()
        if order < 1:
            raise ValueError("polynomial cutoff order must be positive")
        self.factored = factored
        self.register_buffer("cutoff", torch.tensor(cutoff, dtype=dtype))
        self.register_buffer("order", torch.tensor(order, dtype=torch.int32))

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        """Evaluate the polynomial envelope.

        Parameters
        ----------
        distances : torch.Tensor
            Distances at which to evaluate the envelope.

        Returns
        -------
        torch.Tensor
            Envelope values with the same shape as ``distances``.
        """
        return polynomial_cutoff(distances, self.cutoff, self.order, factored=self.factored)


def xplor_cutoff(
    distances: torch.Tensor, cutoff: torch.Tensor, onset: torch.Tensor | float
) -> torch.Tensor:
    """Evaluate the XPLOR switching envelope.

    Parameters
    ----------
    distances : torch.Tensor
        Distances at which to evaluate the envelope.
    cutoff : torch.Tensor
        Broadcastable outer cutoff radius.
    onset : torch.Tensor or float
        Broadcastable radius where switching begins.

    Returns
    -------
    torch.Tensor
        One below ``onset``, a smooth switch in the transition region, and zero
        at and beyond ``cutoff``.
    """
    onset_tensor = torch.as_tensor(onset, dtype=distances.dtype, device=distances.device)
    distance_squared = distances.square()
    onset_squared = onset_tensor.square()
    cutoff_squared = cutoff.square()
    switched = (
        (cutoff_squared - distance_squared).square()
        * (cutoff_squared + 2.0 * distance_squared - 3.0 * onset_squared)
        / (cutoff_squared - onset_squared).pow(3)
    )
    return torch.where(
        distances < onset_tensor,
        torch.ones_like(distances),
        torch.where(distances < cutoff, switched, torch.zeros_like(distances)),
    )


class XPLORCutoff(nn.Module):
    """State-owning XPLOR switching envelope.

    Parameters
    ----------
    cutoff : float
        Positive outer cutoff radius.
    onset : float
        Radius where switching begins; it must be smaller than ``cutoff``.
    dtype : torch.dtype, optional
        Buffer dtype. Default is ``torch.float32``.
    """

    def __init__(self, cutoff: float, onset: float, *, dtype: torch.dtype = torch.float32) -> None:
        """Initialize persistent XPLOR transition radii.

        Parameters
        ----------
        cutoff : float
            Positive outer cutoff radius.
        onset : float
            Radius where switching begins; it must be smaller than ``cutoff``.
        dtype : torch.dtype, optional
            Buffer dtype. Default is ``torch.float32``.

        Raises
        ------
        ValueError
            If ``onset`` is not smaller than ``cutoff``.
        """
        super().__init__()
        if onset >= cutoff:
            raise ValueError("XPLOR onset must be smaller than cutoff")
        self.register_buffer("cutoff", torch.tensor(cutoff, dtype=dtype))
        self.register_buffer("onset", torch.tensor(onset, dtype=dtype))

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        """Evaluate the XPLOR envelope.

        Parameters
        ----------
        distances : torch.Tensor
            Distances at which to evaluate the envelope.

        Returns
        -------
        torch.Tensor
            Envelope values with the same shape as ``distances``.
        """
        return xplor_cutoff(distances, self.cutoff, self.onset)


def exponential_cutoff(distances: torch.Tensor, cutoff: torch.Tensor) -> torch.Tensor:
    """Evaluate a normalized smooth exponential cutoff.

    Parameters
    ----------
    distances : torch.Tensor
        Distances at which to evaluate the envelope.
    cutoff : torch.Tensor
        Broadcastable positive cutoff radius.

    Returns
    -------
    torch.Tensor
        Envelope equal to one at zero and zero at and beyond ``cutoff``.
    """
    scaled = (distances / cutoff).clamp(min=0.0, max=1.0 - 1.0e-6)
    envelope = torch.exp(-1.0 / (1.0 - scaled.square())) * math.e
    return torch.where(distances < cutoff, envelope, torch.zeros_like(envelope))


class ExponentialCutoff(nn.Module):
    """State-owning normalized smooth exponential cutoff.

    Parameters
    ----------
    cutoff : float
        Positive cutoff radius.
    dtype : torch.dtype, optional
        Buffer dtype. Default is ``torch.float32``.
    """

    def __init__(self, cutoff: float, *, dtype: torch.dtype = torch.float32) -> None:
        """Initialize a persistent exponential-cutoff radius.

        Parameters
        ----------
        cutoff : float
            Positive cutoff radius.
        dtype : torch.dtype, optional
            Buffer dtype. Default is ``torch.float32``.
        """
        super().__init__()
        self.register_buffer("cutoff", torch.tensor(cutoff, dtype=dtype))

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        """Evaluate the smooth exponential envelope.

        Parameters
        ----------
        distances : torch.Tensor
            Distances at which to evaluate the envelope.

        Returns
        -------
        torch.Tensor
            Envelope values with the same shape as ``distances``.
        """
        return exponential_cutoff(distances, self.cutoff)


def make_cutoff_function(config: CutoffFunctionConfig) -> CutoffFunction:
    """Construct a built-in cutoff function from serializable settings.

    Parameters
    ----------
    config : CutoffFunctionConfig
        Validated cutoff family and its family-specific parameters.

    Returns
    -------
    CutoffFunction
        Function accepting ``(distances, cutoff)``.

    Raises
    ------
    RuntimeError
        If a validated configuration names an unimplemented cutoff family.
    """
    if config.kind == "cosine":
        return cosine_cutoff
    if config.kind == "exponential":
        return exponential_cutoff
    if config.kind == "polynomial":
        return partial(polynomial_cutoff, order=config.order)
    if config.kind == "xplor":
        if config.onset is None:
            raise RuntimeError("validated xplor cutoff configuration requires onset")
        return partial(xplor_cutoff, onset=config.onset)
    raise RuntimeError(f"unimplemented cutoff function: {config.kind}")


def make_cutoff(
    config: CutoffFunctionConfig,
    cutoff: float,
    *,
    dtype: torch.dtype = torch.float32,
) -> nn.Module:
    """Construct a state-owning cutoff module from serializable settings.

    Parameters
    ----------
    config : CutoffFunctionConfig
        Serializable cutoff kind and any kind-specific parameters.
    cutoff : float
        Positive radial cutoff distance.
    dtype : torch.dtype, default ``torch.float32``
        Floating-point dtype used for the module's stored scalar parameters.

    Returns
    -------
    torch.nn.Module
        The cutoff module selected by ``config.kind``.

    Raises
    ------
    RuntimeError
        If the configuration contains an unsupported kind or an XPLOR cutoff
        without its required onset.
    """
    if config.kind == "cosine":
        return CosineCutoff(cutoff, dtype=dtype)
    if config.kind == "exponential":
        return ExponentialCutoff(cutoff, dtype=dtype)
    if config.kind == "polynomial":
        return PolynomialCutoff(cutoff, config.order, dtype=dtype)
    if config.kind == "xplor":
        if config.onset is None:
            raise RuntimeError("validated xplor cutoff configuration requires onset")
        return XPLORCutoff(cutoff, config.onset, dtype=dtype)
    raise RuntimeError(f"unimplemented cutoff function: {config.kind}")
