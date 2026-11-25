# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Convert trusted upstream SevenNet checkpoints into native models."""

from __future__ import annotations

import json
from collections.abc import Mapping
from math import isfinite
from pathlib import Path
from typing import Any

import numpy
import torch

from nvalchemi_models.models._checkpoint import canonical_model_inventory
from nvalchemi_models.models.sevennet import SevenNetConfig, SevenNetModel
from nvalchemi_models.models.sevennet.checkpoint import SevenNetConstruction
from nvalchemi_models.nn._o3.linear import SpeciesEquivariantLinear
from nvalchemi_models.nn._radial.cutoffs import CutoffFunctionConfig
from tools.converter import ConversionResult, Coverage, ExportBundle

_DIRECT_ALIASES = {
    "onehot_to_feature_x.linear.weight": "node_embedding.weight",
    "reduce_input_to_hidden.linear.weight": "energy_readout_hidden.weight",
    "reduce_hidden_to_energy.linear.weight": "energy_readout.weight",
    "edge_embedding.basis_function.coeffs": "radial_embedding.basis.frequencies",
    "rescale_atomic_energy.scale": "energy_head.scale",
    "rescale_atomic_energy.shift": "energy_head.bias",
}
_INTERACTION_ROLE_RULES = (
    ("convolution.", ""),
    ("self_connection_intro.linear.", "self_connection_intro."),
    ("self_connection_intro.fc_tensor_product.", "self_connection_intro."),
    ("self_interaction_1.linear.", "self_interaction_1."),
    ("self_interaction_2.linear.", "self_interaction_2."),
)
_IGNORED_SOURCE_SUFFIXES = (
    ".output_mask",
    ".linear.bias",
    ".gate.mul.weight",
    ".convolution.weight",
)
_NATIVE_RECONSTRUCTED_STATE = frozenset(
    {
        "radial_embedding.basis.cutoff",
        "radial_embedding.basis.prefactor",
        "radial_embedding.cutoff.cutoff",
        "radial_embedding.cutoff.onset",
        "radial_embedding.cutoff.order",
        "energy_head.supported_atomic_numbers",
    }
)
_LINEAR_WEIGHT_TRANSFORM_PREFIX = "__nvalchemi_export__.linear_weight_permutation"


def _json(path: Path) -> dict[str, Any]:
    """Read a JSON object from an upstream export metadata file.

    Parameters
    ----------
    path : pathlib.Path
        Export metadata file.

    Returns
    -------
    dict[str, Any]
        Parsed top-level JSON object.

    Raises
    ------
    ValueError
        If the document's top-level value is not an object.
    """
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def canonical_json_value(value: object, *, path: str = "config") -> Any:
    """Convert supported upstream configuration values to deterministic JSON data.

    Parameters
    ----------
    value : object
        Source config value, including mappings, sequences, scalar values, arrays,
        PyTorch types, or supported e3nn irreps.
    path : str, default="config"
        Config path used to identify invalid or unsupported values.

    Returns
    -------
    Any
        JSON-compatible scalar, list, or string-keyed dictionary.

    Raises
    ------
    TypeError
        If a value or mapping key has no supported JSON representation.
    ValueError
        If a floating-point value is non-finite.
    """
    if value is None or isinstance(value, str | bool | int):
        return value
    if isinstance(value, float):
        if not isfinite(value):
            raise ValueError(f"{path}: non-finite float is not valid JSON")
        return value
    if isinstance(value, torch.dtype | torch.device):
        return str(value).removeprefix("torch.")
    if isinstance(value, numpy.generic):
        return canonical_json_value(value.item(), path=path)
    if isinstance(value, numpy.ndarray):
        return canonical_json_value(value.tolist(), path=path)
    if type(value).__module__.startswith("e3nn.o3") and type(value).__name__ in {"Irrep", "Irreps"}:
        return str(value)
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError(f"{path}: config map keys must be strings")
        return {
            key: canonical_json_value(item, path=f"{path}.{key}")
            for key, item in sorted(value.items())
        }
    if isinstance(value, list | tuple):
        return [
            canonical_json_value(item, path=f"{path}[{index}]") for index, item in enumerate(value)
        ]
    raise TypeError(f"{path}: unsupported config value {type(value).__name__}")


def canonical_task_names(raw: Mapping[str, Any]) -> tuple[str, ...]:
    """Return task names in the checkpoint's declared modal order.

    Parameters
    ----------
    raw : Mapping[str, Any]
        Canonicalized upstream model configuration.

    Returns
    -------
    tuple[str, ...]
        Task names ordered by their contiguous zero-based ``_modal_map`` indices;
        ``("energy",)`` when the map is absent or empty.

    Raises
    ------
    ValueError
        If the modal map, names, or indices are invalid.
    """
    modal_map = raw.get("_modal_map", {})
    if not isinstance(modal_map, Mapping):
        raise ValueError("config._modal_map must be an object")
    if not modal_map:
        return ("energy",)
    names_by_index: dict[int, str] = {}
    for name, index in modal_map.items():
        if not isinstance(name, str) or not name:
            raise ValueError("config._modal_map task names must be non-empty strings")
        if not isinstance(index, int) or isinstance(index, bool) or index in names_by_index:
            raise ValueError("config._modal_map indices must be unique integers")
        names_by_index[index] = name
    if set(names_by_index) != set(range(len(names_by_index))):
        raise ValueError("config._modal_map indices must be contiguous and zero-based")
    return tuple(names_by_index[index] for index in range(len(names_by_index)))


def _number(value: object, *, path: str) -> float:
    """Validate one finite numeric value in the exported SevenNet config.

    Parameters
    ----------
    value : object
        Source config value.
    path : str
        Config path included in validation errors.

    Returns
    -------
    float
        The value converted to a Python float.

    Raises
    ------
    ValueError
        If the value is boolean, nonnumeric, or non-finite.
    """
    if not isinstance(value, int | float | numpy.number) or isinstance(value, bool):
        raise ValueError(f"{path} must be numeric")
    result = float(value)
    if not isfinite(result):
        raise ValueError(f"{path} must be finite")
    return result


def _elements(raw: Mapping[str, Any]) -> tuple[int, ...]:
    """Read the configured atomic-number list from the source config.

    Parameters
    ----------
    raw : Mapping[str, Any]
        Canonicalized upstream SevenNet config.

    Returns
    -------
    tuple[int, ...]
        Source element atomic numbers in declared order.

    Raises
    ------
    ValueError
        If the chemical-species field is not an integer list.
    """
    value = raw.get("_chemical_species_by_atomic_number", raw.get("chemical_species"))
    if not isinstance(value, list) or not all(
        isinstance(item, int) and not isinstance(item, bool) for item in value
    ):
        raise ValueError("config chemical species must be an integer array")
    return tuple(value)


def _species_values(value: object, *, elements: tuple[int, ...], path: str) -> tuple[float, ...]:
    """Normalize a scalar or indexed source table to configured element order.

    Parameters
    ----------
    value : object
        Scalar value, compact element list, or table indexed by atomic number.
    elements : tuple[int, ...]
        Atomic numbers whose values are required, in native config order.
    path : str
        Config path included in validation errors.

    Returns
    -------
    tuple[float, ...]
        One finite value per configured element.

    Raises
    ------
    ValueError
        If a list does not cover the configured elements or contains invalid values.
    """
    if not isinstance(value, list):
        return (_number(value, path=path),) * len(elements)
    if len(value) == len(elements):
        values = value
    elif elements and max(elements) < len(value):
        values = [value[element] for element in elements]
    else:
        raise ValueError(f"{path} must cover each configured chemical species")
    return tuple(_number(item, path=path) for item in values)


def _affine_values(
    value: object, *, elements: tuple[int, ...], task_names: tuple[str, ...], path: str
) -> tuple[str, float | tuple[float, ...] | tuple[tuple[float, ...], ...]]:
    """Normalize scale or shift values to the native calibration layout.

    Parameters
    ----------
    value : object
        Source scalar, per-element values, or task-keyed values.
    elements : tuple[int, ...]
        Configured atomic numbers defining element-table order.
    task_names : tuple[str, ...]
        Public task names defining task-table order.
    path : str
        Config path included in validation errors.

    Returns
    -------
    tuple[str, float or tuple[float, ...] or tuple[tuple[float, ...], ...]]
        Layout name (``scalar``, ``atomic_number``, ``task``, or
        ``task_atomic_number``) and its normalized values.

    Raises
    ------
    ValueError
        If task keys or value shapes do not match the configured layout.
    """
    if not isinstance(value, Mapping):
        if len(task_names) > 1 and not isinstance(value, list):
            return "scalar", _number(value, path=path)
        return "atomic_number", _species_values(value, elements=elements, path=path)
    if len(task_names) <= 1 or set(value) != set(task_names):
        raise ValueError(f"{path} task map must match config._modal_map")
    ordered = [value[task] for task in task_names]
    if all(not isinstance(item, list) for item in ordered):
        return "task", tuple(_number(item, path=path) for item in ordered)
    if any(not isinstance(item, list) for item in ordered):
        raise ValueError(f"{path} task values must have one shared layout")
    return "task_atomic_number", tuple(
        _species_values(item, elements=elements, path=path) for item in ordered
    )


def _conv_denominators(raw: Mapping[str, Any], layers: int) -> tuple[float, ...]:
    """Derive one positive convolution denominator per interaction layer.

    Parameters
    ----------
    raw : Mapping[str, Any]
        Canonicalized SevenNet config.
    layers : int
        Number of convolution layers requiring normalization values.

    Returns
    -------
    tuple[float, ...]
        Per-layer denominator values; zero source sentinels become one, or the
        square roots of average neighbor counts are used when no denominator is set.

    Raises
    ------
    ValueError
        If a supplied per-layer list has a different length from ``layers``.
    """
    if "conv_denominator" in raw:
        value = raw["conv_denominator"]
        if isinstance(value, list):
            if len(value) != layers:
                raise ValueError("config.conv_denominator length must match layers")
            values = tuple(_number(item, path="config.conv_denominator") for item in value)
        else:
            values = (_number(value, path="config.conv_denominator"),) * layers
        # Official checkpoints use zero here as an initialization sentinel.
        # The exported convolution tensors carry the learned positive values.
        return tuple(value if value > 0.0 else 1.0 for value in values)
    if "avg_num_neigh" in raw:
        value = raw["avg_num_neigh"]
        values = value if isinstance(value, list) else [value] * layers
        if len(values) != layers:
            raise ValueError("config.avg_num_neigh length must match layers")
        return tuple(_number(item, path="config.avg_num_neigh") ** 0.5 for item in values)
    return (1.0,) * layers


def normalize_config(raw: Mapping[str, Any]) -> SevenNetConfig:
    """Build the native SevenNet configuration from exported source metadata.

    Parameters
    ----------
    raw : Mapping[str, Any]
        Config mapping produced by the isolated upstream SevenNet exporter.

    Returns
    -------
    SevenNetConfig
        Native architecture, task, cutoff, dtype-independent calibration, and
        convolution-normalization settings.

    Raises
    ------
    ValueError
        If the interaction type, radial metadata, layers, elements, task map, or
        calibration layout is unsupported or inconsistent.
    """
    raw = canonical_json_value(raw)
    if raw.get("interaction_type") != "nequip":
        raise ValueError("only SevenNet nequip interaction checkpoints are supported")
    elements = _elements(raw)
    task_names = canonical_task_names(raw)
    radial = raw.get("radial_basis")
    cutoff = raw.get("cutoff_function")
    if not isinstance(radial, Mapping) or not isinstance(cutoff, Mapping):
        raise ValueError("config radial_basis and cutoff_function must be objects")
    layers = raw.get("num_convolution_layer")
    if not isinstance(layers, int) or isinstance(layers, bool):
        raise ValueError("config.num_convolution_layer must be an integer")
    scale_layout, scale = _affine_values(
        raw.get("scale", 1.0), elements=elements, task_names=task_names, path="config.scale"
    )
    shift_layout, shift = _affine_values(
        raw.get("shift", 0.0), elements=elements, task_names=task_names, path="config.shift"
    )
    if scale_layout == "scalar" and shift_layout in {"atomic_number", "task_atomic_number"}:
        scale_layout, scale = "atomic_number", (scale,) * len(elements)
    cutoff_name = cutoff.get("cutoff_function_name", "poly_cut")
    if cutoff_name == "poly_cut":
        cutoff_spec = CutoffFunctionConfig(
            kind="polynomial", order=cutoff.get("poly_cut_p_value", 6)
        )
    elif cutoff_name == "XPLOR":
        cutoff_spec = CutoffFunctionConfig(kind="xplor", onset=cutoff.get("cutoff_on"))
    else:
        raise ValueError(f"unsupported SevenNet cutoff function: {cutoff_name}")
    return SevenNetConfig(
        atomic_numbers=elements,
        cutoff=_number(raw["cutoff"], path="config.cutoff"),
        hidden_channels=raw["channel"],
        lmax=raw["lmax"],
        lmax_node=raw.get("lmax_node", -1),
        lmax_edge=raw.get("lmax_edge", -1),
        manual_irreps=tuple(raw.get("irreps_manual", raw.get("manual_irreps", ()))),
        num_interactions=layers,
        is_parity=raw.get("is_parity", True),
        num_radial_basis=radial.get("bessel_basis_num", raw.get("num_bessel", 8)),
        cutoff_function=cutoff_spec,
        self_connection_type=raw["self_connection_type"],
        task_names=() if task_names == ("energy",) else task_names,
        use_modal_self_inter_intro=raw.get("use_modal_self_inter_intro", False),
        use_modal_self_inter_outro=raw.get("use_modal_self_inter_outro", False),
        use_modal_output_block=raw.get("use_modal_output_block", False),
        energy_scale_layout=scale_layout,
        atomic_energy_bias_layout=shift_layout,
        energy_scale=scale,
        atomic_energy_bias=shift,
        train_energy_scale=raw.get("train_scale", raw.get("train_shift_scale", False)),
        train_atomic_energy_bias=raw.get("train_shift", raw.get("train_shift_scale", False)),
        conv_denominators=_conv_denominators(raw, layers),
        train_denominator=raw.get("train_denominator", False),
    )


def _source_target(name: str) -> str | None:
    """Map one SevenNet source key to a native key or an ignored export entry.

    Parameters
    ----------
    name : str
        Source state key.

    Returns
    -------
    str or None
        Native state key, or ``None`` for a known unused or reconstructed source
        entry.

    Raises
    ------
    ValueError
        If the source key does not match a supported direct alias or interaction role.
    """
    if name.startswith(f"{_LINEAR_WEIGHT_TRANSFORM_PREFIX}."):
        return None
    if name.endswith(_IGNORED_SOURCE_SUFFIXES):
        return None
    if "._compiled_main_left_right._w3j" in name:
        return None
    if name in _DIRECT_ALIASES:
        return _DIRECT_ALIASES[name]
    prefix, separator, role = name.partition("_")
    if not separator or not prefix.isdigit():
        raise ValueError(f"unrecognized SevenNet source tensor: {name}")
    for source_prefix, target_prefix in _INTERACTION_ROLE_RULES:
        if role.startswith(source_prefix):
            suffix = role.removeprefix(source_prefix)
            if suffix:
                return f"interactions.{prefix}.{target_prefix}{suffix}"
    raise ValueError(f"unrecognized SevenNet interaction role: {name}")


def _copy(
    source: torch.Tensor,
    destination: torch.Tensor,
    *,
    name: str,
    source_name: str,
    source_state: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    """Adapt a direct source tensor to one native destination tensor.

    Parameters
    ----------
    source : torch.Tensor
        Upstream tensor to copy.
    destination : torch.Tensor
        Native tensor defining expected shape and dtype.
    name : str
        Native key used in shape errors and for the flat embedding-table reshape.
    source_name : str
        Source key retained by the shared mapper; not needed for direct copies.
    source_state : Mapping[str, torch.Tensor]
        Source mapping retained by the shared mapper; not needed for direct copies.

    Returns
    -------
    torch.Tensor
        Detached, contiguous CPU tensor with the native dtype and accepted shape.

    Raises
    ------
    ValueError
        If the source tensor shape cannot match the native destination.
    """
    del source_name, source_state
    if (
        source.is_floating_point()
        and destination.dtype == torch.float32
        and source.dtype != torch.float32
    ):
        raise ValueError(
            f"unsupported SevenNet source tensor {name!r} with dtype {source.dtype}; "
            "native model weights require float32"
        )
    if destination.ndim == source.ndim + 1 and destination.shape[0] == 1:
        source = source.unsqueeze(0)
    elif name == "node_embedding.weight" and source.numel() == destination.numel():
        source = source.reshape(destination.shape)
    if tuple(source.shape) != tuple(destination.shape):
        raise ValueError(
            f"shape mismatch for {name}: {tuple(source.shape)} != {tuple(destination.shape)}"
        )
    return source.detach().to(dtype=destination.dtype, device="cpu").contiguous()


def _validated_linear_weight_permutations(
    source_state: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Validate exported self-interaction-2 weight mappings.

    Parameters
    ----------
    source_state : Mapping[str, torch.Tensor]
        Exported SevenNet state containing linear weights and temporary
        ``linear_weight_permutation`` entries.

    Returns
    -------
    dict[str, torch.Tensor]
        CPU ``int64`` permutations keyed by their corresponding source weight.

    Raises
    ------
    ValueError
        If a required weight mapping is missing, malformed, or has no matching
        source weight.
    """
    transform_prefix = f"{_LINEAR_WEIGHT_TRANSFORM_PREFIX}."
    permutations: dict[str, torch.Tensor] = {}
    for transform_name, permutation in source_state.items():
        if not transform_name.startswith(transform_prefix):
            continue
        layer_index = transform_name.removeprefix(transform_prefix)
        if not layer_index.isdigit() or str(int(layer_index)) != layer_index:
            raise ValueError(f"invalid SevenNet linear weight permutation key: {transform_name}")
        source_name = f"{layer_index}_self_interaction_2.linear.weight"
        source_weight = source_state.get(source_name)
        if not isinstance(source_weight, torch.Tensor):
            raise ValueError(
                f"SevenNet linear weight permutation {transform_name!r} has no "
                f"corresponding source weight {source_name!r}"
            )
        if not isinstance(permutation, torch.Tensor) or permutation.ndim != 1:
            raise ValueError(
                f"SevenNet linear weight permutation {transform_name!r} must be a "
                "one-dimensional integer tensor"
            )
        try:
            torch.iinfo(permutation.dtype)
        except TypeError as error:
            raise ValueError(
                f"SevenNet linear weight permutation {transform_name!r} must have an integer dtype"
            ) from error

        permutation = permutation.detach().to(device="cpu").contiguous()
        weight_size = source_weight.numel()
        if permutation.numel() != weight_size:
            raise ValueError(
                f"SevenNet linear weight permutation {transform_name!r} has length "
                f"{permutation.numel()}, expected {weight_size} for {source_name!r}"
            )
        if weight_size:
            if int(permutation.min().item()) < 0 or int(permutation.max().item()) >= weight_size:
                raise ValueError(
                    f"SevenNet linear weight permutation {transform_name!r} has an "
                    "index outside its source weight"
                )
            if torch.unique(permutation).numel() != weight_size:
                raise ValueError(
                    f"SevenNet linear weight permutation {transform_name!r} is not a bijection"
                )
        permutations[source_name] = permutation.to(dtype=torch.int64)

    for source_name in source_state:
        layer_index, separator, role = source_name.partition("_")
        if (
            separator
            and layer_index.isdigit()
            and role == "self_interaction_2.linear.weight"
            and source_name not in permutations
        ):
            raise ValueError(
                f"missing required SevenNet linear weight permutation for {source_name!r}"
            )
    return permutations


def _apply_source_to_target_permutation(
    source: torch.Tensor, permutation: torch.Tensor
) -> torch.Tensor:
    """Scatter source weight values into their declared native flat positions.

    Parameters
    ----------
    source : torch.Tensor
        Source linear weight to reorder.
    permutation : torch.Tensor
        One-dimensional mapping where each source position names its native target
        position.

    Returns
    -------
    torch.Tensor
        Reordered weight with the source shape and dtype.
    """
    source_flat = source.reshape(-1)
    target_flat = torch.empty_like(source_flat)
    target_flat.index_copy_(0, permutation.to(device=source_flat.device), source_flat)
    return target_flat.reshape(source.shape)


def _convert_species_indexed_weight(
    source: torch.Tensor,
    destination: torch.Tensor,
    module: SpeciesEquivariantLinear,
) -> torch.Tensor:
    """Arrange species-conditioned tensor-product weights as native linear rows.

    Parameters
    ----------
    source : torch.Tensor
        Flattened source one-hot tensor-product coefficients.
    destination : torch.Tensor
        Native per-species linear weight tensor defining shape and dtype.
    module : SpeciesEquivariantLinear
        Native module providing species count and input/output instruction layout.

    Returns
    -------
    torch.Tensor
        Contiguous CPU weight table with one row per species.

    Raises
    ------
    ValueError
        If source coefficient segments do not fill the native instruction layout.
    """
    if (
        source.is_floating_point()
        and destination.dtype == torch.float32
        and source.dtype != torch.float32
    ):
        raise ValueError(
            f"unsupported SevenNet species weight with dtype {source.dtype}; "
            "native model weights require float32"
        )
    source_flat = source.reshape(-1)
    converted = destination.new_empty(destination.shape)
    source_offset = 0
    target_offset = 0
    for instruction in module.linear.instructions:
        if instruction.i_in == -1:
            continue
        mul_in = module.linear.irreps_in[instruction.i_in][0]
        mul_out = module.linear.irreps_out[instruction.i_out][0]
        source_count = mul_in * module.num_species * mul_out
        target_count = mul_in * mul_out
        converted[:, target_offset : target_offset + target_count] = (
            source_flat[source_offset : source_offset + source_count]
            .reshape(mul_in, module.num_species, mul_out)
            .permute(1, 0, 2)
            .reshape(module.num_species, target_count)
        )
        source_offset += source_count
        target_offset += target_count
    if source_offset != source_flat.numel() or target_offset != destination.shape[1]:
        raise ValueError("SevenNet species-indexed self-connection weight layout mismatch")
    return converted.to(dtype=destination.dtype, device="cpu").contiguous()


def _expand_atomic_calibration(
    source: torch.Tensor,
    destination: torch.Tensor,
    *,
    atomic_numbers: tuple[int, ...],
) -> torch.Tensor:
    """Expand compact per-element calibration into an atomic-number-indexed table.

    FP64 source calibration may feed an FP32 native table only when every value
    survives an exact FP32 round trip. This preserves builder-widened constants
    without rounding genuinely higher-precision calibration.

    Parameters
    ----------
    source : torch.Tensor
        Source calibration tensor, either already dense or compact over configured
        elements.
    destination : torch.Tensor
        Native dense calibration tensor defining the output layout.
    atomic_numbers : tuple[int, ...]
        Configured atomic numbers represented by the compact source's final axis.

    Returns
    -------
    torch.Tensor
        The source tensor when its shape already matches or cannot use this compact
        layout; otherwise a zero-filled dense table with source values inserted at
        the configured atomic-number indices.

    Raises
    ------
    ValueError
        If an FP32 destination receives non-finite or non-exact FP64 calibration,
        or a floating source dtype other than FP32/FP64.
    """
    if (
        source.is_floating_point()
        and destination.dtype == torch.float32
        and source.dtype != torch.float32
    ):
        if source.dtype == torch.float64 and torch.isfinite(source).all():
            narrowed = source.to(dtype=torch.float32)
            if torch.equal(narrowed.to(dtype=torch.float64), source):
                source = narrowed
            else:
                raise ValueError(
                    f"unsupported SevenNet calibration tensor with dtype {source.dtype}; "
                    "native model state requires float32"
                )
        else:
            raise ValueError(
                f"unsupported SevenNet calibration tensor with dtype {source.dtype}; "
                "native model state requires float32"
            )
    if tuple(source.shape) == tuple(destination.shape):
        return source
    if (
        source.ndim == destination.ndim
        and source.shape[:-1] == destination.shape[:-1]
        and source.shape[-1] == len(atomic_numbers)
        and destination.shape[-1] == max(atomic_numbers) + 1
    ):
        expanded = destination.new_zeros(destination.shape)
        indices = torch.tensor(atomic_numbers, dtype=torch.int64, device=expanded.device)
        expanded.index_copy_(-1, indices, source.to(device=expanded.device, dtype=expanded.dtype))
        return expanded
    return source


def map_canonical_state(
    source: Mapping[str, torch.Tensor], model: SevenNetModel
) -> dict[str, torch.Tensor]:
    """Return the canonical state from a SevenNet export after audited mapping."""
    state, _coverage = _map_canonical_state(source, model)
    return state


def _map_canonical_state(
    source: Mapping[str, torch.Tensor], model: SevenNetModel
) -> tuple[dict[str, torch.Tensor], Coverage]:
    """Transfer each source tensor to its native target and require full coverage.

    Recognized unused export entries are skipped, calibration tables are expanded
    when necessary, and only declared native reconstructed state is allowed to
    remain unmapped.

    Parameters
    ----------
    source : Mapping[str, torch.Tensor]
        Exported SevenNet state, including temporary weight permutations.
    model : SevenNetModel
        Fresh native model defining target names, shapes, and module layouts.

    Returns
    -------
    dict[str, torch.Tensor]
        Complete native state dict ready for strict loading.

    Raises
    ------
    ValueError
        If a source tensor is invalid, duplicated, unmapped, or leaves an
        unapproved native state entry without a source value.
    """
    target_state = model.state_dict()
    canonical_names = {name for name in target_state if ".f.m.graphs." not in name}
    converted: dict[str, torch.Tensor] = {}
    linear_weight_permutations = _validated_linear_weight_permutations(source)
    consumed_source: set[str] = set()
    dropped_source: dict[str, str] = {}
    mapped_targets: set[str] = set()
    for source_name, source_tensor in source.items():
        if not isinstance(source_tensor, torch.Tensor):
            raise ValueError(f"source state item is not a tensor: {source_name}")
        target_name = _source_target(source_name)
        if target_name is None:
            if source_name.startswith(f"{_LINEAR_WEIGHT_TRANSFORM_PREFIX}."):
                consumed_source.add(source_name)
            else:
                dropped_source[source_name] = _source_drop_reason(source_name)
            continue
        if target_name not in canonical_names:
            raise ValueError(f"source tensor has no native target: {source_name}")
        if target_name in mapped_targets:
            raise ValueError(f"duplicate native target: {target_name}")
        destination = target_state[target_name]
        if source_name in linear_weight_permutations:
            source_tensor = _apply_source_to_target_permutation(
                source_tensor, linear_weight_permutations[source_name]
            )
        if target_name in {"energy_head.scale", "energy_head.bias"}:
            source_tensor = _expand_atomic_calibration(
                source_tensor,
                destination,
                atomic_numbers=model.config.atomic_numbers,
            )
        target_module = model.get_submodule(target_name.rpartition(".")[0])
        if isinstance(target_module, SpeciesEquivariantLinear) and target_name.endswith(".weight"):
            converted[target_name] = _convert_species_indexed_weight(
                source_tensor,
                destination,
                target_module,
            )
        else:
            converted[target_name] = _copy(
                source_tensor,
                destination,
                name=target_name,
                source_name=source_name,
                source_state=source,
            )
        mapped_targets.add(target_name)
        consumed_source.add(source_name)

    allowed_reconstructed = canonical_names & _NATIVE_RECONSTRUCTED_STATE
    missing = canonical_names - mapped_targets
    if missing != allowed_reconstructed:
        raise ValueError(
            "SevenNet target coverage mismatch: "
            f"unaccounted={sorted(missing - allowed_reconstructed)}, "
            f"stale_rules={sorted(allowed_reconstructed - missing)}"
        )
    all_reconstruction_reasons = {
        "radial_embedding.basis.cutoff": "constructed from SevenNetConfig cutoff",
        "radial_embedding.basis.prefactor": "constructed from SevenNetConfig radial basis",
        "radial_embedding.cutoff.cutoff": "constructed from SevenNetConfig cutoff",
        "radial_embedding.cutoff.onset": "constructed from SevenNetConfig cutoff function",
        "radial_embedding.cutoff.order": "constructed from SevenNetConfig cutoff function",
        "energy_head.supported_atomic_numbers": "constructed from SevenNetConfig.atomic_numbers",
    }
    reconstruction_reasons = {
        name: reason for name, reason in all_reconstruction_reasons.items() if name in missing
    }
    for name in missing:
        converted[name] = target_state[name].detach().cpu()
    if set(converted) != canonical_names:
        raise ValueError("SevenNet mapped state does not match the canonical target inventory")
    if set(source) != consumed_source | set(dropped_source):
        raise ValueError(
            "SevenNet source coverage mismatch: "
            f"unaccounted={sorted(set(source) - consumed_source - set(dropped_source))}"
        )
    return converted, Coverage(
        consumed_source=frozenset(consumed_source),
        dropped_source=dropped_source,
        mapped_target=frozenset(mapped_targets),
        reconstructed_target=reconstruction_reasons,
    )


def _source_drop_reason(name: str) -> str:
    """Explain a supported SevenNet source tensor omitted from native state."""
    if name.endswith(".output_mask"):
        return "source species output mask is represented by the native atomic-number configuration"
    if name.endswith(".linear.bias"):
        return "source equivariant linear bias has no corresponding native linear parameter"
    if name.endswith(".gate.mul.weight"):
        return "source gate multiplier is represented by the native configured gate operation"
    if name.endswith(".convolution.weight"):
        return "source convolution weight is not part of the supported SevenNet state mapping"
    if "._compiled_main_left_right._w3j" in name:
        return "source Wigner coefficients are deterministically generated from irreps"
    raise ValueError(f"SevenNet source tensor has no declared drop rule: {name}")


def map_export(bundle: ExportBundle, options: Mapping[str, object]) -> ConversionResult:
    """Map a SevenNet export to canonical state and a typed construction.

    Parameters
    ----------
    bundle : ExportBundle
        Export metadata and CPU tensor state from the selected SevenNet worker.
    options : mapping of str to object
        Optional ``task`` selection for a multimodal source; other options are
        unsupported.

    Returns
    -------
    ConversionResult
        Registered native construction, fully accounted target tensors,
        parameter trainability, and source/target coverage.

    Raises
    ------
    ValueError
        If options, source configuration, task selection, or tensor mapping is
        unsupported or inconsistent with the native model.
    RuntimeError
        If source tensors cannot be mapped to the canonical target inventory.
    """
    unknown = set(options) - {"task"}
    if unknown:
        raise ValueError(f"SevenNet recipe does not support options: {sorted(unknown)}")
    metadata = bundle.metadata
    if metadata.get("family") != "sevennet":
        raise ValueError("upstream export is not a SevenNet checkpoint")
    raw_config = metadata.get("config")
    if not isinstance(raw_config, Mapping):
        raise ValueError("SevenNet export is missing its configuration")
    config = normalize_config(raw_config)
    construction = SevenNetConstruction(config=config)
    selected_task = options.get("task")
    if selected_task is not None and selected_task not in config.task_names:
        raise ValueError(f"SevenNet task is not present in the source export: {selected_task!r}")
    if config.is_multimodal and selected_task is None:
        raise ValueError("multimodal SevenNet conversion requires an explicit task option")
    model = SevenNetModel.from_construction(construction, device="cpu", validate_inputs=False)
    inventory = canonical_model_inventory(model)
    state, coverage = _map_canonical_state(bundle.tensors, model)
    if set(state) != set(inventory):
        raise ValueError("SevenNet mapped state differs from canonical inventory")
    parameter_trainability = {
        name: entry["requires_grad"]
        for name, entry in inventory.items()
        if entry["kind"] == "parameter"
    }
    return ConversionResult(
        model_type="sevennet",
        construction_version=1,
        construction=construction,
        state_dict=state,
        coverage=coverage,
        parameter_trainability=parameter_trainability,
    )
