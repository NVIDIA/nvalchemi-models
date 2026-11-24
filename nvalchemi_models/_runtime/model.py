# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared raw-model execution contract for native model families."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Self

import torch
from torch import nn


def resolve_default_device(device: torch.device | str | None) -> torch.device:
    """Resolve an omitted native-model device to the current CUDA device."""
    if device is None:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable; pass an explicit device to use a supported backend"
            )
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device(device)


class NativeModelBase(nn.Module):
    """Base class for native models with one opt-in execution validation mode.

    The model device follows the first parameter, or first buffer when a model
    has no parameters.  This is the device moved by :meth:`nn.Module.to`.

    Parameters
    ----------
    validate_inputs : bool
        Whether family-specific raw calls perform eager input validation.
    family_name : str
        Name used in validation errors for this model family.
    forbid_cuda_autocast : bool, optional
        Whether execution validation rejects enabled CUDA autocast. Defaults to
        ``True``.
    """

    def __init__(
        self,
        *,
        validate_inputs: bool,
        family_name: str,
        forbid_cuda_autocast: bool = True,
    ) -> None:
        """Initialize shared execution settings for one native model family."""
        super().__init__()
        self._validate_input_flag = validate_inputs
        self._family_name = family_name
        self._forbid_cuda_autocast = forbid_cuda_autocast
        self._source_provenance: dict[str, object] = {}

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> Self:
        """Preflight dtype conversions before moving any direct model state.

        Model weights remain float32 and integer/bool state retains its dtype.
        The energy head preserves its float64 references and graph offsets.
        """
        probes = set()
        for tensor in (*self.parameters(), *self.buffers()):
            probes.add((tensor.device, torch.float32))
            if not tensor.is_floating_point() and not tensor.is_complex():
                probes.add((tensor.device, tensor.dtype))
        for device, dtype in probes:
            converted = fn(torch.empty(0, device=device, dtype=dtype))
            if converted.dtype != dtype:
                raise ValueError(
                    f"{self._family_name} requires float32 neural state and unchanged integer/bool dtypes; "
                    f"unsupported conversion from {dtype} to {converted.dtype}"
                )
        return super()._apply(fn, recurse=recurse)

    @property
    def config(self):
        """Return the immutable family configuration."""
        return self._config

    @property
    def validate_inputs(self) -> bool:
        """Whether family calls perform optional eager input validation."""
        return self._validate_input_flag

    @property
    def device(self) -> torch.device:
        """Return the current device of this model's first parameter or buffer."""
        parameter = next(self.parameters(), None)
        if parameter is not None:
            return parameter.device
        buffer = next(self.buffers(), None)
        if buffer is not None:
            return buffer.device
        raise ValueError("native model must have at least one parameter or buffer")

    def _validate_execution(self, tensors: Mapping[str, torch.Tensor | None]) -> None:
        """Require one model device and preserve established family autocast policy.

        Parameters
        ----------
        tensors : Mapping[str, torch.Tensor or None]
            Named inputs to check against this model's device. ``None`` entries
            are ignored.
        """
        if self._forbid_cuda_autocast and torch.is_autocast_enabled("cuda"):
            raise RuntimeError("CUDA autocast is unsupported for nvalchemi_models")
        for name, tensor in tensors.items():
            if tensor is not None and tensor.device != self.device:
                raise ValueError(
                    f"{self._family_name} {name} must be on the same device as the model"
                )
