# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Locked-upstream exporter for verified SevenNet source checkpoints."""

from __future__ import annotations

import importlib
import json
from collections.abc import Mapping
from pathlib import Path

import cuequivariance as cue
import torch
from e3nn import o3
from safetensors.torch import save_file

_LINEAR_WEIGHT_TRANSFORM_PREFIX = "__nvalchemi_export__.linear_weight_permutation"
_UNUSED_SOURCE_SUFFIXES = (
    ".output_mask",
    ".linear.bias",
    ".gate.mul.weight",
    ".convolution.weight",
)


def _json_value(value: object) -> object:
    """Convert supported checkpoint configuration values to deterministic JSON data.

    Parameters
    ----------
    value : object
        Upstream config value, including mappings, sequences, scalar values, arrays,
        PyTorch types, or e3nn irreps.

    Returns
    -------
    object
        JSON-compatible scalar, list, or dictionary with stable key ordering.

    Raises
    ------
    TypeError
        If the value has no supported JSON representation.
    """
    if value is None or isinstance(value, str | bool | int | float):
        return value
    if isinstance(value, torch.dtype | torch.device):
        return str(value).removeprefix("torch.")
    if isinstance(value, Mapping):
        pairs = sorted(value.items(), key=lambda item: str(item[0]))
        return {str(key): _json_value(item) for key, item in pairs}
    if isinstance(value, list | tuple):
        return [_json_value(item) for item in value]
    if hasattr(value, "tolist"):
        return _json_value(value.tolist())
    module = type(value).__module__
    if module.startswith("e3nn."):
        return str(value)
    raise TypeError(f"unsupported checkpoint config value: {type(value).__name__}")


def _irrep_entries(irreps: object) -> list[tuple[int, int, int]]:
    """Convert direct-sum entries to multiplicity, degree, and parity triples.

    Parameters
    ----------
    irreps : object
        Iterable of multiplicity/irrep pairs, as provided by e3nn ``Irreps``.

    Returns
    -------
    list[tuple[int, int, int]]
        One ``(multiplicity, degree, parity)`` tuple per direct-sum entry.
    """
    return [
        (int(multiplicity), int(irrep.l), int(irrep.p))
        for multiplicity, irrep in irreps  # type: ignore[union-attr]
    ]


def _entry_permutation(upstream: object, current: object, *, label: str) -> list[int]:
    """Map each upstream direct-sum entry to its unique current counterpart.

    Parameters
    ----------
    upstream : object
        Source e3nn irreps sequence.
    current : object
        Native irreps sequence to which source entries are mapped.
    label : str
        Irreps role included in validation errors.

    Returns
    -------
    list[int]
        Current entry index for each upstream entry, in upstream order.

    Raises
    ------
    ValueError
        If entry counts differ or an entry lacks a unique current counterpart.
    """
    upstream_entries = _irrep_entries(upstream)
    current_entries = _irrep_entries(current)
    if len(upstream_entries) != len(current_entries):
        raise ValueError(f"{label} entry count changed")
    permutation: list[int] = []
    for entry in upstream_entries:
        matches = [index for index, candidate in enumerate(current_entries) if candidate == entry]
        if len(matches) != 1:
            raise ValueError(f"{label} has no unique current entry for {entry}")
        permutation.append(matches[0])
    if len(set(permutation)) != len(permutation):
        raise ValueError(f"{label} current entries are not one-to-one")
    return permutation


def _convolution_irreps(source: o3.Irreps, edge: o3.Irreps, *, max_ell: int) -> o3.Irreps:
    """Construct the sorted source-to-edge convolution output irreps.

    Parameters
    ----------
    source : o3.Irreps
        Node-feature irreps entering the convolution.
    edge : o3.Irreps
        Spherical-harmonic edge irreps available to the convolution.
    max_ell : int
        Highest output angular degree retained.

    Returns
    -------
    o3.Irreps
        Sorted native-order convolution output irreps up to ``max_ell``.
    """
    items: list[tuple[int, o3.Irrep]] = []
    for multiplicity, source_irrep in source:
        for _, edge_irrep in edge:
            items.extend(
                (multiplicity, o3.Irrep(ell, source_irrep.p * edge_irrep.p))
                for ell in range(
                    abs(source_irrep.l - edge_irrep.l), source_irrep.l + edge_irrep.l + 1
                )
                if ell <= max_ell
            )
    return o3.Irreps(items).sort()[0]


def _current_self_interaction_2_input(
    model: torch.nn.Module,
    *,
    layer_index: int,
    source_linear: torch.nn.Module,
    config: Mapping[str, object],
) -> cue.Irreps:
    """Rebuild the CUE convolution output expected by self-interaction-2.

    Parameters
    ----------
    model : torch.nn.Module
        Upstream SevenNet model containing the indexed self-interaction modules.
    layer_index : int
        Interaction index whose self-interaction-1 output is used.
    source_linear : torch.nn.Module
        Upstream self-interaction-2 module providing output irreps and modality count.
    config : Mapping[str, object]
        Upstream config containing edge angular degree and parity settings.

    Returns
    -------
    cue.Irreps
        Current CUE irreps consumed by the source linear layer, including any
        appended modal scalar channels.
    """
    self_interaction_1 = model.get_submodule(f"{layer_index}_self_interaction_1")
    source = o3.Irreps(self_interaction_1.irreps_out)
    lmax_edge = int(config.get("lmax_edge", config["lmax"]))
    if lmax_edge < 0:
        lmax_edge = int(config["lmax"])
    is_parity = bool(config.get("is_parity", True))
    edge = o3.Irreps(
        [
            (1, o3.Irrep(ell, 1 if not is_parity or ell % 2 == 0 else -1))
            for ell in range(lmax_edge + 1)
        ]
    )
    max_ell = max(irrep.l for _, irrep in source_linear.irreps_out)
    requested = _convolution_irreps(source, edge, max_ell=max_ell)
    descriptor = (
        cue.descriptors.channelwise_tensor_product(
            cue.Irreps(cue.O3, str(source)),
            cue.Irreps(cue.O3, str(edge)),
            cue.Irreps(cue.O3, str(requested)),
        )
        .flatten_coefficient_modes()
        .squeeze_modes()
    )
    # The native SevenNetO3 adapter orders blocks by degree then parity.
    # Raw cue.O3 uses a different order for opposite-parity blocks, so its
    # descriptor order must not define the self-interaction weight mapping.
    current = cue.Irreps(
        cue.O3,
        sorted(descriptor.outputs[0].irreps, key=lambda entry: (entry.ir.l, entry.ir.p)),
    ).simplify()
    num_modalities = int(getattr(source_linear, "num_modalities", 0))
    if num_modalities > 1:
        current = current + cue.Irreps(cue.O3, f"{num_modalities}x0e")
    return current


def _source_weight_segments(linear: torch.nn.Module) -> list[tuple[int, int, int, int]]:
    """Describe source e3nn weight chunks in flattened storage order.

    Parameters
    ----------
    linear : torch.nn.Module
        e3nn linear module exposing path instructions and ``weight_numel``.

    Returns
    -------
    list[tuple[int, int, int, int]]
        ``(input_index, output_index, flat_offset, length)`` for each weighted path.

    Raises
    ------
    ValueError
        If the instructions do not cover the module's flat weight vector.
    """
    offset = 0
    segments: list[tuple[int, int, int, int]] = []
    for instruction in linear.instructions:
        if instruction.i_in < 0:
            continue
        length = int(instruction.path_shape[0] * instruction.path_shape[1])
        segments.append((instruction.i_in, instruction.i_out, offset, length))
        offset += length
    if offset != linear.weight_numel:
        raise ValueError("SevenNet source linear instructions do not cover its weight")
    return segments


def _current_weight_segments(
    irreps_in: cue.Irreps, irreps_out: cue.Irreps
) -> list[tuple[int, int, int, int]]:
    """Describe CUE linear weight chunks in descriptor storage order.

    Parameters
    ----------
    irreps_in : cue.Irreps
        Native linear input irreps.
    irreps_out : cue.Irreps
        Native linear output irreps.

    Returns
    -------
    list[tuple[int, int, int, int]]
        ``(input_index, output_index, flat_offset, length)`` for each matching
        input/output irrep path.

    Raises
    ------
    ValueError
        If the enumerated paths do not cover the CUE descriptor's expected weights.
    """
    offset = 0
    segments: list[tuple[int, int, int, int]] = []
    for input_index, (input_mul, input_irrep) in enumerate(irreps_in):
        for output_index, (output_mul, output_irrep) in enumerate(irreps_out):
            if input_irrep == output_irrep:
                length = int(input_mul * output_mul)
                segments.append((input_index, output_index, offset, length))
                offset += length
    expected = cue.descriptors.linear(irreps_in, irreps_out).inputs[0].irreps.dim
    if offset != expected:
        raise ValueError("SevenNet current linear segments do not cover its descriptor weight")
    return segments


def _linear_weight_permutation(
    model: torch.nn.Module,
    *,
    layer_index: int,
    source_linear: torch.nn.Module,
    config: Mapping[str, object],
) -> torch.Tensor:
    """Build the flat source-to-CUE permutation for one linear weight tensor.

    Parameters
    ----------
    model : torch.nn.Module
        Upstream SevenNet model containing the indexed interaction module.
    layer_index : int
        Interaction index used in the source self-interaction path.
    source_linear : torch.nn.Module
        Upstream self-interaction-2 wrapper containing its e3nn linear module.
    config : Mapping[str, object]
        Source config used to reconstruct native convolution irreps.

    Returns
    -------
    torch.Tensor
        One-dimensional ``int64`` permutation mapping each source flat weight
        position to its current CUE flat position.

    Raises
    ------
    ValueError
        If irrep entries or path segment shapes differ, or the resulting mapping is
        not one-to-one.
    """
    source = source_linear.linear
    current_input = _current_self_interaction_2_input(
        model, layer_index=layer_index, source_linear=source_linear, config=config
    )
    current_output = cue.Irreps(cue.O3, str(source.irreps_out))
    input_permutation = _entry_permutation(
        source.irreps_in, current_input, label=f"interaction {layer_index} linear input"
    )
    output_permutation = _entry_permutation(
        source.irreps_out, current_output, label=f"interaction {layer_index} linear output"
    )
    current_by_pair = {
        (input_index, output_index): (offset, length)
        for input_index, output_index, offset, length in _current_weight_segments(
            current_input, current_output
        )
    }
    permutation = torch.empty(source.weight_numel, dtype=torch.int64)
    for input_index, output_index, source_offset, source_length in _source_weight_segments(source):
        current_offset, current_length = current_by_pair[
            (input_permutation[input_index], output_permutation[output_index])
        ]
        if source_length != current_length:
            raise ValueError(f"interaction {layer_index} linear chunk shape changed")
        permutation[source_offset : source_offset + source_length] = torch.arange(
            current_offset, current_offset + current_length, dtype=torch.int64
        )
    if permutation.unique().numel() != permutation.numel():
        raise ValueError(f"interaction {layer_index} linear weight mapping is not one-to-one")
    return permutation


def _linear_weight_permutations(
    model: torch.nn.Module, config: Mapping[str, object], tensors: dict[str, torch.Tensor]
) -> None:
    """Add checked source-to-CUE permutations for convolution-output linear weights.

    Parameters
    ----------
    model : torch.nn.Module
        Official upstream SevenNet model being exported.
    config : Mapping[str, object]
        Matching upstream configuration used to rebuild convolution irreps.
    tensors : dict[str, torch.Tensor]
        Exported source state, updated with one temporary permutation per
        self-interaction-2 layer.

    Raises
    ------
    ValueError
        If a source module or weight is missing or its mapping is invalid.
    """
    for name, module in model.named_modules():
        prefix, separator, role = name.partition("_")
        if not separator or not prefix.isdigit() or role != "self_interaction_2":
            continue
        if not hasattr(module, "linear"):
            raise ValueError(f"{name} is not an e3nn-backed SevenNet linear")
        source_key = f"{name}.linear.weight"
        if source_key not in tensors:
            raise ValueError(f"missing upstream SevenNet linear weight {source_key}")
        permutation = _linear_weight_permutation(
            model,
            layer_index=int(prefix),
            source_linear=module,
            config=config,
        )
        if tensors[source_key].numel() != permutation.numel():
            raise ValueError(f"{source_key} does not match its declared linear mapping")
        tensors[f"{_LINEAR_WEIGHT_TRANSFORM_PREFIX}.{prefix}"] = permutation


def export_source(
    source: Path,
    state_output: Path,
    metadata_output: Path,
    *,
    schema_version: int,
) -> None:
    """Export a trusted SevenNet checkpoint into native-converter inputs.

    The official SevenNet checkpoint API builds the model and matching config.
    Detached CPU state is written to safetensors, with native-order linear weight
    permutations included in the temporary export and the reconstructed config in
    JSON metadata.

    Parameters
    ----------
    source : pathlib.Path
        Trusted local upstream SevenNet checkpoint.
    state_output : pathlib.Path
        Destination for exported model tensors and temporary permutation data.
    metadata_output : pathlib.Path
        Destination for the config belonging to the official model reconstruction.
    schema_version : int
        Export schema version supplied by the installed conversion driver.

    Raises
    ------
    ValueError
        If the source checkpoint, model state, or weight mapping is unsupported.
    """
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, Mapping):
        raise ValueError("SevenNet checkpoint must be a mapping")
    if not isinstance(checkpoint.get("config"), Mapping) or not isinstance(
        checkpoint.get("model_state_dict"), Mapping
    ):
        raise ValueError("SevenNet checkpoint must contain config and model_state_dict mappings")
    source_state = checkpoint["model_state_dict"]
    for name, tensor in source_state.items():
        if (
            isinstance(name, str)
            and isinstance(tensor, torch.Tensor)
            and tensor.is_floating_point()
            and tensor.dtype != torch.float32
            and not name.endswith(_UNUSED_SOURCE_SUFFIXES)
            and "._compiled_main_left_right._w3j" not in name
        ):
            raise ValueError(
                f"unsupported SevenNet floating-point source tensor {name!r} "
                f"with dtype {tensor.dtype}; native model state requires float32"
            )
    checkpoint_type = importlib.import_module("sevenn.checkpoint").SevenNetCheckpoint
    official = checkpoint_type(str(source))
    model = official.build_model(enable_cueq=False, enable_flash=False, enable_oeq=False)
    state = model.state_dict()
    tensors = {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in state.items()
        if isinstance(name, str) and isinstance(tensor, torch.Tensor)
    }
    if len(tensors) != len(state) or not tensors:
        raise ValueError("model_state_dict must contain only named tensors")
    _linear_weight_permutations(model, official.config, tensors)
    state_output.parent.mkdir(parents=True, exist_ok=True)
    metadata_output.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(state_output))
    metadata_output.write_text(
        json.dumps(
            {
                "schema_version": schema_version,
                "family": "sevennet",
                "source_model_class": type(model).__name__,
                # State and configuration must come from the same official
                # reconstruction. Raw checkpoint["config"] can be stale.
                "config": _json_value(official.config),
            },
            sort_keys=True,
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )


def _job_paths(job: object) -> tuple[Path, Path, Path, int]:
    """Validate the shared extraction job and return its fixed output paths."""
    required = {"source", "output_dir", "options", "export_schema_version"}
    if not isinstance(job, Mapping) or set(job) != required:
        raise ValueError(f"extractor job must contain exactly {sorted(required)}")
    source, output_dir = job["source"], job["output_dir"]
    version = job["export_schema_version"]
    if not isinstance(source, str) or not Path(source).is_absolute():
        raise ValueError("extractor source must be an absolute path string")
    if not isinstance(output_dir, str) or not Path(output_dir).is_absolute():
        raise ValueError("extractor output_dir must be an absolute path string")
    if not isinstance(job["options"], Mapping):
        raise ValueError("extractor options must be a JSON object")
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise ValueError("export_schema_version must be a positive integer")
    directory = Path(output_dir)
    return Path(source), directory / "state.safetensors", directory / "metadata.json", version


def extract(job: dict[str, object]) -> None:
    """Export one verified SevenNet checkpoint in the selected upstream process.

    Parameters
    ----------
    job : dict[str, object]
        Exact shared extractor job with absolute ``source`` and ``output_dir``
        paths, a JSON-object ``options`` value, and a positive
        ``export_schema_version``.

    Returns
    -------
    None
        Writes the converted source tensor state and JSON export metadata under
        ``output_dir``.

    Raises
    ------
    ValueError
        If the job or exported SevenNet configuration/state is unsupported.

    Notes
    -----
    Trusted upstream imports, checkpoint loading, and output errors propagate to
    the shared conversion driver.
    """
    source, state_output, metadata_output, version = _job_paths(job)
    export_source(source, state_output, metadata_output, schema_version=version)
