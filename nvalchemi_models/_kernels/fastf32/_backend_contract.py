# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FastF32 backend contracts for dense and grouped GEMM."""

from __future__ import annotations

import functools
import importlib
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    import torch

__all__ = ("GatedKernels", "GemmBackendSpec", "GroupedGemmBackendSpec")


class GatedKernels(NamedTuple):
    """A backend's gated feed-forward output operations kernels (``GATED`` of its ``gated`` module).

    - ``forward(A, b_hi, b_lo, col_inv, bias, save, activation) -> (h, saved)``:
      ``h = v * f(g)`` for ``[v | g] = A @ W_in.T (+ b_in)``, with the planes and
      bias packed from ``W_in[perm]``, ``b_in[perm]``.
    - ``grad(dy, b_hi, b_lo, col_inv, saved, activation) -> [dv | dg]`` for
      ``dh = dy @ W_out`` (planes packed from ``W_out.T``), in ``W_in``'s row order.
    - ``row_permutation(d_ff, device) -> perm``: the kernel's ``W_in`` row order.
    - ``block``: ``d_ff`` must be a multiple of it.

    ``activation`` is a :class:`~.common.gated.GateActivation` or its name.

    Parameters
    ----------
    forward : callable
        Run the input projection, apply the gate, and optionally save activation tensors.
    grad : callable
        Compute the input projection's output gradient in the original weight row order.
    row_permutation : callable
        Return the backend's input projection row order for a hidden width and device.
    block : int
        Required multiple of the hidden width.
    """

    forward: Callable[..., tuple[torch.Tensor, tuple[torch.Tensor, ...]]]
    grad: Callable[..., torch.Tensor]
    row_permutation: Callable[..., torch.Tensor]
    block: int


@dataclass(frozen=True, slots=True)
class GemmBackendSpec:
    """Describe a GEMM implementation for one architecture, with its tuned options.

    Parameters
    ----------
    name : str
        Backend name used for dispatch and diagnostics.
    capability : tuple[int, int]
        CUDA compute capability as a major and minor version.
    module : str
        Module path for the GEMM implementation.
    entry : str
        Name of the GEMM callable in that module.
    options : dict[str, Any], optional
        Kernel options to bind as keyword arguments.
    opt_in : str or None, optional
        Environment variable that must be set to ``1`` to enable the backend.
    gated : str or None, optional
        Module path for the gated kernels, if supported.
    """

    name: str
    capability: tuple[int, int]
    module: str
    entry: str
    #: Keyword arguments bound to ``entry`` (tuned per architecture).
    options: dict[str, Any] = field(default_factory=dict, hash=False)
    #: Environment variable that must be ``"1"`` to enable this backend.
    opt_in: str | None = None
    #: Module exporting ``GATED`` (:class:`GatedKernels`); ``None``: no gated output operations.
    gated: str | None = None

    @property
    def enabled(self) -> bool:
        """Return whether this backend is enabled."""
        return self.opt_in is None or os.environ.get(self.opt_in) == "1"

    def load(self) -> Callable[..., torch.Tensor]:
        """Load the GEMM entry point with this backend's options bound."""
        entry = getattr(importlib.import_module(self.module), self.entry)
        return functools.partial(entry, **self.options) if self.options else entry

    def load_gated(self) -> GatedKernels:
        """Load the gated kernels with this backend's options bound.

        Raise ``RuntimeError`` if this backend has no gated implementation.
        """
        if self.gated is None:
            raise RuntimeError(f"{self.name} has no gated output operations")
        gated = importlib.import_module(self.gated).GATED
        if not self.options:
            return gated
        return gated._replace(
            forward=functools.partial(gated.forward, **self.options),
            grad=functools.partial(gated.grad, **self.options),
        )


@dataclass(frozen=True, slots=True)
class GroupedGemmBackendSpec:
    """Grouped-GEMM module and runtime name for one CUDA architecture."""

    name: str
    capability: tuple[int, int]
    grouped_gemm_module: str
    grouped_gemm_runtime_name: str
    persistent_cta_caps: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        """Validate the deliberately small, model-neutral contract."""
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("backend name must be a non-empty string")
        if (
            not isinstance(self.capability, tuple)
            or len(self.capability) != 2
            or any(
                isinstance(value, bool) or not isinstance(value, int) or value < 0
                for value in self.capability
            )
        ):
            raise ValueError("capability must be a pair of non-negative integers")
        if not isinstance(self.grouped_gemm_module, str) or not self.grouped_gemm_module:
            raise ValueError("grouped_gemm_module must be a non-empty string")
        if (
            not isinstance(self.grouped_gemm_runtime_name, str)
            or not self.grouped_gemm_runtime_name
        ):
            raise ValueError("grouped_gemm_runtime_name must be a non-empty string")
        if (
            not isinstance(self.persistent_cta_caps, tuple)
            or not self.persistent_cta_caps
            or any(
                not isinstance(item, tuple)
                or len(item) != 2
                or any(isinstance(value, bool) or not isinstance(value, int) for value in item)
                or item[0] <= 0
                or item[1] <= 0
                for item in self.persistent_cta_caps
            )
        ):
            raise ValueError("persistent_cta_caps must contain positive (block_k, maximum) pairs")
        block_ks = tuple(block_k for block_k, _ in self.persistent_cta_caps)
        if len(set(block_ks)) != len(block_ks):
            raise ValueError("persistent_cta_caps must contain each block_k once")

    def maximum_persistent_cta_cap(self, block_k: int) -> int:
        """Return the architecture resource limit for one K tile size."""
        for candidate, maximum in self.persistent_cta_caps:
            if candidate == block_k:
                return maximum
        raise ValueError(f"backend {self.name!r} does not support block_k={block_k}")
