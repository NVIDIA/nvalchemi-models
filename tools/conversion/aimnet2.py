# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only conversion of verified AIMNetCentral releases to native v1 packets."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import torch

from nvalchemi_models.models._checkpoint import canonical_model_inventory
from nvalchemi_models.models.aimnet2 import AIMNet2Config, AIMNet2Model
from nvalchemi_models.models.aimnet2.checkpoint import AIMNet2Construction
from nvalchemi_models.nn._radial.cutoffs import CutoffFunctionConfig
from tools.converter import ConversionResult, Coverage, ExportBundle


def _linear_names(state: Mapping[str, torch.Tensor], prefix: str) -> tuple[str, ...]:
    """Find ordered linear-layer names under one AIMNetCentral prefix.

    Parameters
    ----------
    state : Mapping[str, torch.Tensor]
        Source release state dictionary.
    prefix : str
        Prefix preceding integer layer indices.

    Returns
    -------
    tuple[str, ...]
        Ordered names of two-dimensional linear weights.

    Raises
    ------
    ValueError
        If weights or their matching one-dimensional biases are missing.
    """
    weights = [
        (int(name.removeprefix(prefix).removesuffix(".weight")), name)
        for name, tensor in state.items()
        if name.startswith(prefix)
        and name.endswith(".weight")
        and name.removeprefix(prefix).removesuffix(".weight").isdigit()
        and tensor.ndim == 2
    ]
    if not weights:
        raise ValueError(f"missing linear weights under {prefix[:-1]}")
    names = tuple(name for _, name in sorted(weights))
    for name in names:
        bias = name.removesuffix(".weight") + ".bias"
        if bias not in state or state[bias].ndim != 1:
            raise ValueError(f"missing linear bias: {bias}")
    return names


def _hidden_widths(state: Mapping[str, torch.Tensor], prefix: str) -> tuple[tuple[int, ...], int]:
    """Infer hidden and output widths from a numbered linear stack.

    Parameters
    ----------
    state : Mapping[str, torch.Tensor]
        Source release state dictionary.
    prefix : str
        Prefix preceding integer layer indices.

    Returns
    -------
    tuple[tuple[int, ...], int]
        Hidden widths followed by the output width.

    Raises
    ------
    ValueError
        If the stack has no hidden layer.
    """
    widths = tuple(int(state[name].shape[0]) for name in _linear_names(state, prefix))
    if len(widths) < 2:
        raise ValueError(f"{prefix[:-1]} must contain at least one hidden layer")
    return widths[:-1], widths[-1]


def _release_payload(
    metadata: Mapping[str, Any], state: Mapping[str, torch.Tensor]
) -> dict[str, Any]:
    """Validate AIMNetCentral fields exported by its locked environment.

    Parameters
    ----------
    metadata : Mapping[str, Any]
        Versioned JSON export envelope.
    state : Mapping[str, torch.Tensor]
        Tensor state exported to safetensors.

    Returns
    -------
    dict[str, Any]
        Validated source payload.

    Raises
    ------
    ValueError
        If the source does not contain the required model data.
    """
    if metadata.get("family") != "aimnet2":
        raise ValueError("upstream export is not an AIMNet2 release")
    config = metadata.get("config")
    if not isinstance(config, Mapping) or config.get("coulomb_sr_envelope") not in {
        "exp",
        "cosine",
    }:
        raise ValueError("coulomb_sr_envelope must be exp or cosine")
    if not state or not all(
        isinstance(name, str) and isinstance(tensor, torch.Tensor) for name, tensor in state.items()
    ):
        raise ValueError("release state_dict must be a non-empty named tensor mapping")
    return {**config, "state_dict": state}


def _config_from_release(payload: Mapping[str, Any]) -> AIMNet2Config:
    """Derive a self-contained native configuration from a source release.

    Parameters
    ----------
    payload : Mapping[str, Any]
        Validated AIMNetCentral source-v2 payload.

    Returns
    -------
    AIMNet2Config
        Native architecture configuration retaining exact radial and table
        capacity parameters from the source state.

    Raises
    ------
    ValueError
        If source tensors do not form a compatible AIMNet2 architecture.
    """
    state = cast(Mapping[str, torch.Tensor], payload["state_dict"])
    elements = tuple(int(value) for value in payload.get("implemented_species", ()))
    scalar_centers = state.get("aev.shifts_s")
    if not elements or tuple(sorted(elements)) != elements or len(set(elements)) != len(elements):
        raise ValueError("implemented_species must contain sorted unique atomic numbers")
    if (
        not isinstance(scalar_centers, torch.Tensor)
        or scalar_centers.ndim != 1
        or not scalar_centers.numel()
    ):
        raise ValueError("aev.shifts_s must be a non-empty vector")
    for scalar, vector in (
        ("aev.shifts_s", "aev.shifts_v"),
        ("aev.rc_s", "aev.rc_v"),
        ("aev.eta_s", "aev.eta_v"),
    ):
        if (
            scalar not in state
            or vector not in state
            or not torch.equal(state[scalar], state[vector])
        ):
            raise ValueError(f"{scalar} and {vector} must match")
    interaction_hidden: list[tuple[int, ...]] = []
    index = 0
    while any(name.startswith(f"mlps.{index}.") for name in state):
        hidden, _ = _hidden_widths(state, f"mlps.{index}.")
        interaction_hidden.append(hidden)
        index += 1
    if len(interaction_hidden) < 2:
        raise ValueError("release must contain at least two interaction passes")
    readout_hidden, _ = _hidden_widths(state, "outputs.energy_mlp.mlp.")
    atomic_shifts = state.get("outputs.atomic_shift.shifts.weight")
    embedding = state.get("afv.weight")
    atomic_projection = state.get("conv_a.agh")
    charge_projection = state.get("conv_q.agh")
    if (
        not all(
            isinstance(value, torch.Tensor)
            for value in (atomic_shifts, embedding, atomic_projection, charge_projection)
        )
        or atomic_shifts.ndim != 2
        or atomic_shifts.shape[1:] != (1,)
        or embedding.ndim != 2
        or embedding.shape[0] != atomic_shifts.shape[0]
        or atomic_projection.ndim != 3
        or charge_projection.ndim != 3
        or atomic_projection.shape[1] != scalar_centers.numel()
        or charge_projection.shape[1] != scalar_centers.numel()
        or charge_projection.shape[0] not in (1, 2)
    ):
        raise ValueError("release tensor shapes are incompatible with AIMNet2")
    if embedding.shape[1] != atomic_projection.shape[0] * scalar_centers.numel():
        raise ValueError("afv.weight width must match the AIMNet2 feature and radial layout")
    if atomic_projection.shape[2] != charge_projection.shape[2]:
        raise ValueError("conv_a.agh and conv_q.agh vector-combination dimensions must match")
    if elements[-1] >= embedding.shape[0]:
        raise ValueError("num_types source table capacity must exceed implemented_species")
    return AIMNet2Config(
        variant="aimnet2" if charge_projection.shape[0] == 1 else "aimnet2-nse",
        atomic_numbers=elements,
        self_atomic_energies=tuple(float(atomic_shifts[element, 0]) for element in elements),
        cutoff=float(state["aev.rc_s"]),
        radial_start=float(scalar_centers[0]),
        num_radial_basis=int(scalar_centers.numel()),
        radial_centers=tuple(float(value) for value in scalar_centers),
        radial_width=float(state["aev.eta_s"]),
        feature_channels=int(atomic_projection.shape[0]),
        num_vector_combinations=int(atomic_projection.shape[2]),
        interaction_mlp_hidden_channels=tuple(interaction_hidden),
        aim_channels=_hidden_widths(state, f"mlps.{index - 1}.")[1],
        readout_mlp_hidden_channels=readout_hidden,
        short_range_coulomb_cutoff=float(state["outputs.srcoulomb.rc"]),
        short_range_coulomb_cutoff_function=CutoffFunctionConfig(
            kind={"exp": "exponential", "cosine": "cosine"}[payload["coulomb_sr_envelope"]]
        ),
        element_table_size=int(embedding.shape[0]),
    )


def _normalized_release_state(
    state: Mapping[str, torch.Tensor], elements: tuple[int, ...]
) -> dict[str, torch.Tensor]:
    """Sanitize only unreachable non-finite embedding rows before serialization.

    Supported-element rows and every other floating tensor must be finite. A
    non-finite embedding row for an unimplemented element is unreachable by the
    native model and is replaced with zeros so the checkpoint remains serializable.

    Parameters
    ----------
    state : Mapping[str, torch.Tensor]
        Validated AIMNetCentral source tensor state.
    elements : tuple[int, ...]
        Atomic numbers supported by the native model.

    Returns
    -------
    dict[str, torch.Tensor]
        Source state copy with only unsupported non-finite embedding rows replaced.

    Raises
    ------
    ValueError
        If a supported embedding row or any other floating tensor is non-finite.
    """
    normalized = dict(state)
    embedding = normalized["afv.weight"]
    supported_rows = torch.zeros(embedding.shape[0], dtype=torch.bool, device=embedding.device)
    supported_rows[list(elements)] = True
    finite_rows = torch.isfinite(embedding).reshape(embedding.shape[0], -1).all(dim=1)
    if not bool(finite_rows[supported_rows].all()):
        raise ValueError("non-finite source tensor: afv.weight supported row")
    unsupported_nonfinite_rows = ~supported_rows & ~finite_rows
    if bool(unsupported_nonfinite_rows.any()):
        embedding = embedding.clone()
        embedding[unsupported_nonfinite_rows] = 0
        normalized["afv.weight"] = embedding
    for name, tensor in normalized.items():
        if (
            name != "afv.weight"
            and tensor.is_floating_point()
            and not bool(torch.isfinite(tensor).all())
        ):
            raise ValueError(f"non-finite source tensor: {name}")
    return normalized


def _map_release_state(
    model: AIMNet2Model,
    state: Mapping[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], Coverage]:
    """Map every AIMNetCentral key and explicitly construct the native remainder.

    Parameters
    ----------
    model : AIMNet2Model
        Fresh native model defining the expected destination state.
    state : Mapping[str, torch.Tensor]
        Validated source release state dictionary.

    Returns
    -------
    tuple[dict[str, torch.Tensor], Coverage]
        Canonical native state plus two-sided source/target accounting.

    Raises
    ------
    ValueError
        If source tensor names, shapes, or topology do not match the model.
    """
    mapped = {
        "atomic_projection": state["conv_a.agh"],
        "charge_projection": state["conv_q.agh"],
        "radial_embedding.basis.centers": state["aev.shifts_s"],
        "radial_embedding.basis.width": state["aev.eta_s"],
        "radial_embedding.cutoff.cutoff": state["aev.rc_s"],
        "short_range_coulomb.cutoff": state["outputs.srcoulomb.rc"],
        "embedding.weight": state["afv.weight"],
        # This buffer is materialized by the construction from the source's
        # atomic shift table; it remains source-derived, not a random default.
        "energy_head.reference": model.state_dict()["energy_head.reference"],
    }
    source_names = {
        "aev.rc_s",
        "aev.eta_s",
        "aev.shifts_s",
        "afv.weight",
        "conv_a.agh",
        "conv_q.agh",
        "outputs.atomic_shift.shifts.weight",
        "outputs.srcoulomb.rc",
    }
    for index in range(len(model.interactions)):
        prefix = f"mlps.{index}."
        for source_name in _linear_names(state, prefix):
            suffix = source_name.removeprefix(prefix)
            mapped[f"interactions.{index}.{suffix}"] = state[source_name]
            bias = source_name.removesuffix(".weight") + ".bias"
            mapped[f"interactions.{index}.{suffix.removesuffix('.weight')}.bias"] = state[bias]
            source_names.update((source_name, bias))
    for source_name in _linear_names(state, "outputs.energy_mlp.mlp."):
        suffix = source_name.removeprefix("outputs.energy_mlp.mlp.")
        mapped[f"energy.{suffix}"] = state[source_name]
        bias = source_name.removesuffix(".weight") + ".bias"
        mapped[f"energy.{suffix.removesuffix('.weight')}.bias"] = state[bias]
        source_names.update((source_name, bias))
    dropped_source = {
        "aev.shifts_v": "duplicate vector radial centers; validated equal to scalar centers",
        "aev.eta_v": "duplicate vector radial width; validated equal to scalar width",
        "aev.rc_v": "duplicate vector cutoff; validated equal to scalar cutoff",
    }
    if set(state) != source_names | set(dropped_source):
        missing = sorted(source_names - set(state))
        extra = sorted(set(state) - source_names - set(dropped_source))
        raise ValueError(
            f"AIMNetCentral source coverage mismatch: missing={missing}, extra={extra}"
        )
    target_state = model.state_dict()
    for name, tensor in tuple(mapped.items()):
        if (
            tensor.is_floating_point()
            and target_state[name].dtype == torch.float32
            and tensor.dtype != torch.float32
        ):
            raise ValueError(
                f"unsupported AIMNetCentral source tensor {name!r} with dtype {tensor.dtype}; "
                "native model weights require float32"
            )
    inventory = canonical_model_inventory(model)
    mapped_targets = set(mapped)
    reconstructed_reasons = {
        "element_support": "constructed from AIMNet2Config.atomic_numbers",
        "energy_head.scale": "native atomic-energy calibration scale defaults to one",
        "energy_head.supported_atomic_numbers": "constructed from AIMNet2Config.atomic_numbers",
    }
    reconstructed_targets = set(inventory) - mapped_targets
    if reconstructed_targets != set(reconstructed_reasons):
        raise ValueError(
            "AIMNetCentral target coverage mismatch: "
            f"unaccounted={sorted(reconstructed_targets - set(reconstructed_reasons))}, "
            f"stale_rules={sorted(set(reconstructed_reasons) - reconstructed_targets)}"
        )
    for name in reconstructed_targets:
        mapped[name] = target_state[name].detach().cpu()
    for name, tensor in mapped.items():
        target = target_state[name]
        if tensor.shape != target.shape or tensor.dtype != target.dtype:
            raise ValueError(f"AIMNetCentral tensor layout mismatch for native {name!r}")
    coverage = Coverage(
        consumed_source=frozenset(source_names),
        dropped_source=dropped_source,
        mapped_target=frozenset(mapped_targets),
        reconstructed_target=reconstructed_reasons,
    )
    return mapped, coverage


def map_export(bundle: ExportBundle, options: Mapping[str, object]) -> ConversionResult:
    """Map an isolated AIMNetCentral export to a typed native construction.

    Parameters
    ----------
    bundle : ExportBundle
        Export metadata and CPU tensor state produced by the locked AIMNetCentral
        worker.
    options : mapping of str to object
        Recipe options. AIMNet2 currently accepts no options.

    Returns
    -------
    ConversionResult
        Native construction, complete mapped/reconstructed state, parameter
        trainability, and two-sided tensor coverage.

    Raises
    ------
    ValueError
        If options, export metadata, architecture, or source tensor layouts are
        unsupported or incomplete.
    RuntimeError
        If the source state cannot account for the native target inventory.
    """
    if options:
        raise ValueError(f"AIMNet2 recipe does not support options: {sorted(options)}")
    payload = _release_payload(bundle.metadata, bundle.tensors)
    config = _config_from_release(payload)
    construction = AIMNet2Construction(config=config)
    model = AIMNet2Model.from_construction(construction, device="cpu", validate_inputs=False)
    source_state = _normalized_release_state(payload["state_dict"], config.atomic_numbers)
    state, coverage = _map_release_state(model, source_state)
    return ConversionResult(
        model_type="aimnet2",
        construction_version=1,
        construction=construction,
        state_dict=state,
        coverage=coverage,
        parameter_trainability={
            name: entry["requires_grad"]
            for name, entry in canonical_model_inventory(model).items()
            if entry["kind"] == "parameter"
        },
    )
