# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small helpers for tests that inspect or forge the shared native envelope."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from nvalchemi_models.models._checkpoint import canonical_model_inventory

NATIVE_HEADER_KEY = "nvalchemi_models.native"


def native_state(
    model: torch.nn.Module, *, excluded_name_markers: tuple[str, ...] = ()
) -> dict[str, torch.Tensor]:
    """Return the model's persistent values under the canonical inventory."""
    inventory = canonical_model_inventory(model, excluded_name_markers=excluded_name_markers)
    state = model.state_dict()
    return {
        name: state[name]
        .detach()
        .requires_grad_(inventory[name]["kind"] == "parameter" and inventory[name]["requires_grad"])
        for name in inventory
    }


def read_native_file(path: Path) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Read the test-visible shared JSON header and CPU tensor payload."""
    with safe_open(path, framework="pt", device="cpu") as saved:
        metadata = dict(saved.metadata() or {})
        tensors = {name: saved.get_tensor(name).contiguous() for name in saved.keys()}
    envelope = json.loads(metadata[NATIVE_HEADER_KEY])
    return envelope, tensors


def rewrite_native_file(
    path: Path,
    update: Callable[[dict[str, Any], dict[str, torch.Tensor]], None],
) -> None:
    """Rewrite a native fixture to exercise a malformed-header or payload path."""
    envelope, tensors = read_native_file(path)
    update(envelope, tensors)
    save_file(
        tensors,
        path,
        metadata={
            NATIVE_HEADER_KEY: json.dumps(
                envelope, sort_keys=True, separators=(",", ":"), allow_nan=False
            )
        },
    )
