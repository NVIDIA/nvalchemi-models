# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Payload fingerprint byte and metadata contract tests."""

from __future__ import annotations

from dataclasses import replace

import torch

from nvalchemi_models.models._checkpoint import NativeEnvelope
from tools.converter._payload_fingerprint import _payload_fingerprint


def _fixture() -> tuple[NativeEnvelope, dict[str, torch.Tensor]]:
    envelope = NativeEnvelope(
        envelope_version=1,
        model_type="tests.fingerprint.toy",
        construction_version=1,
        construction={"width": 2},
        tensor_inventory={
            "empty": {"shape": (0,), "dtype": "bfloat16", "kind": "buffer"},
            "parameter": {
                "shape": (2,),
                "dtype": "float32",
                "kind": "parameter",
                "requires_grad": True,
            },
            "scalar": {"shape": (), "dtype": "bfloat16", "kind": "buffer"},
        },
        provenance={"description": "original"},
    )
    tensors = {
        "empty": torch.empty((0,), dtype=torch.bfloat16),
        "parameter": torch.tensor([1.25, -2.5], dtype=torch.float32),
        "scalar": torch.tensor(0.5, dtype=torch.bfloat16),
    }
    return envelope, tensors


def test_fingerprint_is_deterministic_and_excludes_provenance() -> None:
    envelope, tensors = _fixture()
    changed_provenance = replace(envelope, provenance={"description": "updated"})

    assert _payload_fingerprint(envelope, tensors) == _payload_fingerprint(envelope, tensors)
    assert _payload_fingerprint(envelope, tensors) == _payload_fingerprint(
        changed_provenance, tensors
    )


def test_fingerprint_hashes_logical_tensor_bytes_without_strides_or_storage() -> None:
    envelope, _ = _fixture()
    logical = torch.arange(8, dtype=torch.float32).reshape(2, 4)[:, ::2]
    contiguous = logical.contiguous()
    inventory = {"matrix": {"shape": (2, 2), "dtype": "float32", "kind": "buffer"}}
    matrix_envelope = replace(envelope, tensor_inventory=inventory)

    assert logical.stride() != contiguous.stride()
    assert _payload_fingerprint(matrix_envelope, {"matrix": logical}) == _payload_fingerprint(
        matrix_envelope, {"matrix": contiguous}
    )


def test_fingerprint_changes_for_model_construction_and_inventory_metadata() -> None:
    envelope, tensors = _fixture()
    baseline = _payload_fingerprint(envelope, tensors)
    changes = (
        replace(envelope, envelope_version=2),
        replace(envelope, model_type="tests.fingerprint.other"),
        replace(envelope, construction_version=2),
        replace(envelope, construction={"width": 3}),
        replace(
            envelope,
            tensor_inventory={
                **envelope.tensor_inventory,
                "parameter": {
                    **envelope.tensor_inventory["parameter"],
                    "requires_grad": False,
                },
            },
        ),
        replace(
            envelope,
            tensor_inventory={
                "renamed_empty": envelope.tensor_inventory["empty"],
                **{
                    name: entry
                    for name, entry in envelope.tensor_inventory.items()
                    if name != "empty"
                },
            },
        ),
    )
    changed_tensors = {**tensors, "renamed_empty": tensors["empty"]}
    changed_tensors.pop("empty")

    for changed in changes:
        selected_tensors = (
            changed_tensors if "renamed_empty" in changed.tensor_inventory else tensors
        )
        assert _payload_fingerprint(changed, selected_tensors) != baseline


def test_fingerprint_changes_when_exact_tensor_bytes_change() -> None:
    envelope, tensors = _fixture()
    changed_parameter = dict(tensors)
    changed_parameter["parameter"] = torch.tensor([1.25, -2.5001], dtype=torch.float32)
    changed_buffer = dict(tensors)
    changed_buffer["scalar"] = torch.tensor(0.75, dtype=torch.bfloat16)

    baseline = _payload_fingerprint(envelope, tensors)
    assert _payload_fingerprint(envelope, changed_parameter) != baseline
    assert _payload_fingerprint(envelope, changed_buffer) != baseline
