# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host state needed to reconstruct the native model before installing packs."""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace

import torch
from torch import nn

from nvalchemi_models._runtime.state_guard import _metadata, _PreparedStateGuard
from nvalchemi_models.execution import (
    _copy_registered_tensors,
    _module_modes,
    _registered_tensors,
    _restore_module_modes,
)
from nvalchemi_models.models.mace.checkpoint import MACEConstruction

__all__ = ()


@torch.no_grad()
def _copy_tensors_to_cpu(tensors):
    """Copy each distinct tensor once, preserving exact strided layout and ties."""
    copies = {}
    result = []
    for kind, name, tensor in tensors:
        if id(tensor) not in copies:
            if tensor.layout == torch.strided:
                value = torch.empty_strided(
                    tensor.shape, tensor.stride(), dtype=tensor.dtype, device="cpu"
                )
                value.copy_(tensor)
            else:
                value = tensor.detach().to(device="cpu", copy=True)
            copies[id(tensor)] = value
        result.append((kind, name, copies[id(tensor)]))
    return tuple(result)


@dataclass(frozen=True, slots=True)
class _MACEReconstruction:
    """Typed construction and independent host copies of all registrations."""

    model_type: type[nn.Module]
    construction: MACEConstruction
    device: torch.device | None
    validate_inputs: bool
    module_modes: tuple[tuple[str, type[nn.Module], bool], ...]
    tensor_devices: tuple[torch.device, ...]
    tensors: tuple[tuple[str, str, torch.Tensor], ...]

    @classmethod
    def capture(cls, model):
        """Capture the runtime-owned native model before adapter installation."""
        guard = _PreparedStateGuard(model, check_storage=True)
        modes = _module_modes(model)
        construction = copy.deepcopy(model.export_construction())
        device = getattr(model, "device", None)
        device = torch.device(device) if device is not None else None
        validate_inputs = getattr(model, "validate_inputs", False)
        if type(validate_inputs) is not bool:
            raise TypeError("model validate_inputs must be boolean for specialized execution")
        tensors = _registered_tensors(model)
        record = cls(
            type(model),
            construction,
            device,
            validate_inputs,
            modes,
            tuple(tensor.device for _, _, tensor in tensors),
            _copy_tensors_to_cpu(tensors),
        )
        if (
            model.export_construction() != construction
            or getattr(model, "validate_inputs", False) != validate_inputs
            or _module_modes(model) != modes
            or not guard.matches(model)
        ):
            raise RuntimeError("MACE optimized native state changed during CPU capture")
        return record

    def clone(self):
        """Make a new host record without reading the executable model."""
        return replace(
            self,
            construction=copy.deepcopy(self.construction),
            tensors=_copy_tensors_to_cpu(self.tensors),
        )

    def restore(self, previous_model):
        """Construct native state directly on its device and restore CPU values."""
        model = self.model_type.from_construction(
            copy.deepcopy(self.construction),
            device=self.device,
            validate_inputs=self.validate_inputs,
        )
        if not isinstance(model, nn.Module) or model is previous_model:
            raise TypeError("from_construction must return an independent torch.nn.Module")
        _copy_registered_tensors(self.tensors, model, target_devices=self.tensor_devices)
        _restore_module_modes(self.module_modes, model)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        if model.export_construction() != self.construction:
            raise ValueError("typed reconstruction did not preserve native construction semantics")
        if model.spec != previous_model.spec:
            raise ValueError("typed reconstruction changed the model input/output specification")
        return model

    def state_signature(self):
        """Track record topology and CPU tensor metadata, storage, and versions."""
        return (
            self.model_type,
            self.device,
            self.validate_inputs,
            self.module_modes,
            self.tensor_devices,
            tuple(
                (kind, name, id(tensor), _metadata(tensor, True), tensor._version)
                for kind, name, tensor in self.tensors
            ),
        )
