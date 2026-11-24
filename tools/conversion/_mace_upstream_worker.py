# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export one trusted MACE pickle from its locked upstream environment."""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cuequivariance as cue
import numpy as np
import torch

# This worker sits beside the native ``mace.py`` mapper. Remove that directory
# so the following import resolves the locked upstream ``mace`` package.
sys.path.remove(str(Path(__file__).resolve().parent))

# e3nn 0.4.4 ships its Wigner constants as a trusted package resource whose
# pickle contains ``slice``.  New PyTorch releases load it in weights-only
# mode, so register that one harmless builtin before importing e3nn.
torch.serialization.add_safe_globals([slice])

from cuequivariance.group_theory.experimental.mace.symmetric_contractions import (  # noqa: E402
    U_matrix_real as cue_symmetric_u_matrix,
)
from e3nn import o3  # noqa: E402
from mace.cli.convert_e3nn_cueq import get_kmax_pairs  # noqa: E402
from mace.tools.cg import O3_e3nn  # noqa: E402
from mace.tools.scripts_utils import extract_config_mace_model  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

_CONFIGURATION_STATE = frozenset({"atomic_numbers", "atomic_energies_fn.atomic_energies"})
_SYMMETRIC_TRANSFORM_PREFIX = "__nvalchemi_export__.symmetric_contraction"
_FP32_NORMALIZATION_POLICY = "mace-upstream-fp32-v1"
_SUPPORTED_SOURCE_FLOAT_DTYPES = frozenset({torch.float32, torch.float64})


def signed_permutation(
    upstream: torch.Tensor, current: np.ndarray, *, label: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Identify an exact signed permutation between source and native path bases.

    Parameters
    ----------
    upstream : torch.Tensor
        Upstream basis tensor whose final axis enumerates source paths.
    current : numpy.ndarray
        Current native basis tensor with matching paths, up to a permitted leading
        singleton basis dimension.
    label : str
        Basis role included in shape and compatibility errors.

    Returns
    -------
    tuple of torch.Tensor
        Integer source-to-current path permutation and corresponding ``-1`` or
        ``+1`` signs, both on CPU.

    Raises
    ------
    ValueError
        If the bases differ in shape, contain zero paths, or are not related by a
        unique exact signed permutation.
    """
    current_tensor = torch.as_tensor(current, dtype=torch.float64)
    upstream_tensor = upstream.detach().cpu().to(dtype=torch.float64)
    if current_tensor.shape[0] == 1 and upstream_tensor.shape == current_tensor.shape[1:]:
        current_tensor = current_tensor.squeeze(0)
    if upstream_tensor.shape != current_tensor.shape or upstream_tensor.ndim < 1:
        raise ValueError(
            f"{label} basis shape changed: upstream={tuple(upstream_tensor.shape)}, "
            f"current={tuple(current_tensor.shape)}"
        )
    upstream_paths = upstream_tensor.reshape(-1, upstream_tensor.shape[-1])
    current_paths = current_tensor.reshape(-1, current_tensor.shape[-1])
    upstream_norm = torch.linalg.vector_norm(upstream_paths, dim=0)
    current_norm = torch.linalg.vector_norm(current_paths, dim=0)
    if bool((upstream_norm == 0).any()) or bool((current_norm == 0).any()):
        raise ValueError(f"{label} basis contains a zero path")
    correlation = (upstream_paths / upstream_norm).mT @ (current_paths / current_norm)
    magnitudes, permutation = correlation.abs().max(dim=1)
    signed = correlation[torch.arange(correlation.shape[0]), permutation]
    signs = torch.round(signed)
    if (
        not torch.allclose(magnitudes, torch.ones_like(magnitudes), atol=1e-7, rtol=0.0)
        or permutation.unique().numel() != permutation.numel()
        or not torch.all(torch.abs(signs) == 1)
    ):
        raise ValueError(f"{label} basis is not an exact signed permutation")
    reconstructed = current_paths[:, permutation] * signs.unsqueeze(0)
    if not torch.allclose(upstream_paths, reconstructed, atol=1e-7, rtol=0.0):
        raise ValueError(f"{label} basis is not an exact signed permutation")
    return permutation.to(dtype=torch.int64), signs.to(dtype=torch.int8)


def _atomic_energies(model: torch.nn.Module) -> tuple[list[int], list[float]]:
    """Extract ordered element IDs and their upstream atomic reference energies.

    Parameters
    ----------
    model : torch.nn.Module
        Upstream MACE module exposing ``atomic_numbers`` and atomic energies.

    Returns
    -------
    tuple[list[int], list[float]]
        Element IDs and their scalar reference energies in matching source order.

    Raises
    ------
    ValueError
        If the model's atomic-energy entries do not match its element table.
    """
    elements = [int(value) for value in model.atomic_numbers.detach().cpu().tolist()]
    values = model.atomic_energies_fn.atomic_energies.detach().cpu()
    if values.ndim == 1:
        selected = values
    elif values.shape[0] == 1:
        selected = values[0]
    else:
        selected = values[:, 0]
    if len(elements) != len(selected):
        raise ValueError("atomic_energies length does not match atomic_numbers")
    return elements, [float(value) for value in selected]


def _scale_shift(model: torch.nn.Module, builder: Mapping[str, Any]) -> tuple[float, float]:
    """Read the model's scalar energy scale and shift with builder fallbacks.

    Parameters
    ----------
    model : torch.nn.Module
        Upstream MACE module whose explicit scale or shift takes precedence.
    builder : Mapping[str, Any]
        Configuration extracted by MACE's public model-config helper.

    Returns
    -------
    tuple[float, float]
        Scalar energy scale and shift.
    """
    scale, shift = getattr(model, "scale", None), getattr(model, "shift", None)
    if isinstance(scale, torch.Tensor):
        scale = float(scale.detach().cpu().reshape(-1)[0])
    if isinstance(shift, torch.Tensor):
        shift = float(shift.detach().cpu().reshape(-1)[0])
    if scale is None:
        scale = builder.get("atomic_inter_scale", 1.0)
    if shift is None:
        shift = builder.get("atomic_inter_shift", 0.0)
    if hasattr(scale, "reshape"):
        scale = float(scale.reshape(-1)[0])
    if hasattr(shift, "reshape"):
        shift = float(shift.reshape(-1)[0])
    return float(scale), float(shift)


def _config(model: torch.nn.Module) -> dict[str, Any]:
    """Build the native MACE configuration from supported upstream metadata.

    Parameters
    ----------
    model : torch.nn.Module
        Upstream MACE module being exported.
    Returns
    -------
    dict[str, Any]
        Native construction fields including elements, irreps, cutoff, interaction
        count, radial widths, calibration, and distance options.

    Raises
    ------
    ValueError
        If MACE cannot describe the source model or it uses graph conditioning that
        this converter does not support.
    """
    builder = extract_config_mace_model(model)
    if builder.get("error"):
        raise ValueError(str(builder["error"]))
    if (
        builder.get("embedding_specs")
        or getattr(model, "embedding_specs", None)
        or hasattr(model, "joint_embedding")
    ):
        raise ValueError("MACE-MPA-0 conversion does not support graph conditioning")
    elements, atomic_energies = _atomic_energies(model)
    scale, shift = _scale_shift(model, builder)
    return {
        "atomic_numbers": elements,
        "hidden_irreps": str(builder["hidden_irreps"]),
        "num_radial_basis": int(builder["num_bessel"]),
        "cutoff_exponent": int(builder["num_polynomial_cutoff"]),
        "cutoff": float(builder["r_max"]),
        "num_interactions": int(builder["num_interactions"]),
        "correlation": int(builder["correlation"]),
        "radial_mlp_hidden_channels": [
            int(value)
            for value in (builder.get("radial_MLP") or builder.get("radial_mlp") or (64, 64, 64))
        ],
        "avg_num_neighbors": float(builder["avg_num_neighbors"]),
        "self_atomic_energies": atomic_energies,
        "energy_scale": scale,
        "atomic_energy_bias": shift,
        "distance_transform": str(builder.get("distance_transform") or "None"),
        "pair_repulsion": bool(
            builder.get("pair_repulsion") or getattr(model, "pair_repulsion", False)
        ),
    }


def _projections(
    model: torch.nn.Module, config: Mapping[str, Any], tensors: dict[str, torch.Tensor]
) -> list[dict[str, int]]:
    """Collect the symmetric-contraction channel layout for each product layer.

    Parameters
    ----------
    model : torch.nn.Module
        Trusted upstream MACE module corresponding to the exported configuration.
    config : Mapping[str, Any]
        Derived MACE configuration containing hidden irreps, correlation, and
        interaction count; these fields determine the layer layouts.
    tensors : dict[str, torch.Tensor]
        Export tensor mapping supplied alongside the model state. This function
        reads configuration only and does not modify the mapping.

    Returns
    -------
    list[dict[str, int]]
        Records with ``layer_index`` and maximum contraction channel ``kmax``.
    """
    hidden = o3.Irreps(str(config["hidden_irreps"]))
    pairs = get_kmax_pairs(
        len(hidden.slices()) - 1,
        int(config["correlation"]),
        int(config["num_interactions"]),
        False,
    )
    layouts: list[dict[str, int]] = []
    for layer_index, kmax in pairs:
        layouts.append({"layer_index": layer_index, "kmax": kmax})
    return layouts


def _tensor_product_weight_signs(model: torch.nn.Module, tensors: dict[str, torch.Tensor]) -> None:
    """Export the old-to-current CG sign for every radial tensor-product weight.

    MACE 0.4.4's ``e3nn`` convention and current ``cue.O3`` can differ by a
    sign for an allowed O3 coupling.  The radial network produces one weight per
    flattened descriptor segment, so multiplying its final output column by the
    matching sign preserves the upstream tensor product exactly.  These tiny
    vectors live only in the temporary conversion export.

    Parameters
    ----------
    model : torch.nn.Module
        Trusted upstream MACE module whose tensor-product descriptors are inspected.
    tensors : dict[str, torch.Tensor]
        Export state mapping, updated with one temporary sign vector per interaction.

    Raises
    ------
    ValueError
        If descriptor metadata, path ordering, coefficient signs, or weight widths
        cannot be represented by the native signed-path conversion.
    """
    for layer_index, interaction in enumerate(model.interactions):
        conv_tp = interaction.conv_tp
        required = ("irreps_in1", "irreps_in2", "irreps_out", "weight_numel")
        if not all(hasattr(conv_tp, attribute) for attribute in required):
            raise ValueError(
                f"interaction {layer_index} tensor product has no supported irrep metadata"
            )
        irreps_in1 = str(conv_tp.irreps_in1)
        irreps_in2 = str(conv_tp.irreps_in2)
        irreps_out = str(conv_tp.irreps_out)

        def descriptor(
            group: type,
            irreps_in1: str = irreps_in1,
            irreps_in2: str = irreps_in2,
            irreps_out: str = irreps_out,
        ) -> cue.EquivariantPolynomial:
            """Construct a flattened channelwise tensor-product descriptor.

            Parameters
            ----------
            group : type
                Upstream or current O(3) irrep group implementation.
            irreps_in1 : str
                First input representation string.
            irreps_in2 : str
                Second input representation string.
            irreps_out : str
                Output representation string.

            Returns
            -------
            cue.EquivariantPolynomial
                Descriptor with coefficient modes flattened and singleton modes
                squeezed.
            """
            return (
                cue.descriptors.channelwise_tensor_product(
                    cue.Irreps(group, irreps_in1),
                    cue.Irreps(group, irreps_in2),
                    cue.Irreps(group, irreps_out),
                )
                .flatten_coefficient_modes()
                .squeeze_modes()
            )

        old_descriptor = descriptor(O3_e3nn)
        current_descriptor = descriptor(cue.O3)
        if old_descriptor.inputs[0].dim != current_descriptor.inputs[0].dim:
            raise ValueError(f"interaction {layer_index} tensor-product weight size changed")
        if old_descriptor.inputs[0].dim != conv_tp.weight_numel:
            raise ValueError(
                f"interaction {layer_index} tensor-product weight order is unsupported"
            )

        old_paths = [
            path
            for _operation, product in old_descriptor.polynomial.operations
            for path in product.paths
        ]
        current_paths = [
            path
            for _operation, product in current_descriptor.polynomial.operations
            for path in product.paths
        ]
        if len(old_paths) != len(current_paths):
            raise ValueError(f"interaction {layer_index} tensor-product paths changed")
        signs = np.ones(conv_tp.weight_numel, dtype=np.float32)
        assigned = np.zeros(conv_tp.weight_numel, dtype=bool)
        for old_path, current_path in zip(old_paths, current_paths, strict=True):
            if old_path.indices != current_path.indices:
                raise ValueError(f"interaction {layer_index} tensor-product path order changed")
            ratio = np.asarray(old_path.coefficients) / np.asarray(current_path.coefficients)
            sign = np.rint(ratio)
            if not np.allclose(ratio, sign, atol=1e-7, rtol=0.0) or not np.all(np.abs(sign) == 1):
                raise ValueError(
                    f"interaction {layer_index} tensor-product basis is not sign-related"
                )
            coefficient_index = old_path.indices[0]
            if assigned[coefficient_index] and signs[coefficient_index] != sign.flat[0]:
                raise ValueError(
                    f"interaction {layer_index} tensor-product segment has mixed signs"
                )
            signs[coefficient_index] = sign.flat[0]
            assigned[coefficient_index] = True
        # Some upstream radial tables reserve coefficients for paths absent
        # from this descriptor.  They never contribute, so their initial
        # unit sign is the correct no-op conversion.
        tensors[f"__nvalchemi_export__.conv_tp_sign.{layer_index}"] = torch.from_numpy(signs)


def _symmetric_transform_keys(
    *, layer_index: int, contraction_index: int, suffix: str
) -> tuple[str, str]:
    """Name the temporary permutation and sign vectors for one weight chunk.

    Parameters
    ----------
    layer_index : int
        Product-layer index.
    contraction_index : int
        Symmetric-contraction channel index.
    suffix : str
        Upstream weight-chunk suffix.

    Returns
    -------
    tuple[str, str]
        Temporary keys for the path permutation and its sign vector.
    """
    prefix = f"{_SYMMETRIC_TRANSFORM_PREFIX}.{layer_index}.{contraction_index}.weights{suffix}"
    return f"{prefix}.permutation", f"{prefix}.sign"


def _symmetric_contraction_weight_transforms(
    model: torch.nn.Module, config: Mapping[str, Any], tensors: dict[str, torch.Tensor]
) -> None:
    """Add exact signed basis transforms for used symmetric-contraction chunks.

    Parameters
    ----------
    model : torch.nn.Module
        Trusted upstream MACE module providing contraction bases and weights.
    config : Mapping[str, Any]
        Derived MACE configuration containing the body-order correlation.
    tensors : dict[str, torch.Tensor]
        Export state mapping, updated with temporary permutation and sign vectors.

    Raises
    ------
    ValueError
        If a used chunk is missing or its basis or shape is not an exact supported
        signed permutation of the native basis.
    """
    correlation = int(config["correlation"])
    for layer_index, product in enumerate(model.products):
        contraction_module = product.symmetric_contractions
        upstream_outputs = list(contraction_module.irreps_out)
        for contraction_index, upstream_contraction in enumerate(contraction_module.contractions):
            coupling_irreps = cue.Irreps(cue.O3, str(upstream_contraction.coupling_irreps))
            output_irrep = cue.Irreps(cue.O3, str(upstream_outputs[contraction_index].ir))[0].ir
            for degree in range(correlation, 0, -1):
                suffix = "_max" if degree == correlation else f".{correlation - degree - 1}"
                source_key = (
                    f"products.{layer_index}.symmetric_contractions.contractions."
                    f"{contraction_index}.weights{suffix}"
                )
                zeroed_key = (
                    f"products.{layer_index}.symmetric_contractions.contractions."
                    f"{contraction_index}.weights{suffix.replace('.', '_')}_zeroed"
                )
                if bool(tensors.get(zeroed_key, torch.tensor(False))):
                    continue
                if source_key not in tensors:
                    raise ValueError(f"missing upstream symmetric-contraction weight {source_key}")
                permutation, signs = signed_permutation(
                    upstream_contraction.U_tensors(degree),
                    cue_symmetric_u_matrix(coupling_irreps, output_irrep, degree),
                    label=f"products.{layer_index}.symmetric_contractions.contractions.{contraction_index}.degree{degree}",
                )
                if (
                    tensors[source_key].ndim != 3
                    or tensors[source_key].shape[1] != permutation.numel()
                ):
                    raise ValueError(
                        f"{source_key} path shape does not match its symmetric-contraction basis"
                    )
                permutation_key, sign_key = _symmetric_transform_keys(
                    layer_index=layer_index,
                    contraction_index=contraction_index,
                    suffix=suffix,
                )
                tensors[permutation_key] = permutation
                tensors[sign_key] = signs


def _normalize_source_model(model: torch.nn.Module) -> tuple[str, ...]:
    """Validate source floating tensors and normalize the in-memory model to FP32.

    Parameters
    ----------
    model : torch.nn.Module
        Trusted MACE model loaded from the source checkpoint. The module is
        modified in memory; its source file is never written.

    Returns
    -------
    tuple of str
        Sorted source floating dtypes before normalization, without the
        ``torch.`` prefix.

    Raises
    ------
    ValueError
        If source floating tensors are non-finite or use a dtype other than
        float32/float64, or if FP32 normalization overflows.
    """
    source_dtypes: set[str] = set()
    for name, value in model.state_dict().items():
        if not isinstance(value, torch.Tensor):
            continue
        if value.is_complex():
            raise ValueError(
                f"unsupported upstream complex tensor {name!r} with dtype {value.dtype}"
            )
        if not value.is_floating_point():
            continue
        if value.dtype not in _SUPPORTED_SOURCE_FLOAT_DTYPES:
            raise ValueError(
                f"unsupported upstream floating-point tensor {name!r} with dtype {value.dtype}; "
                "expected float32 or float64"
            )
        if not torch.isfinite(value).all():
            raise ValueError(f"non-finite upstream floating-point tensor {name!r}")
        source_dtypes.add(str(value.dtype).removeprefix("torch."))
    if not source_dtypes:
        raise ValueError("upstream MACE model has no floating-point state")

    model.float()
    for name, value in model.state_dict().items():
        if not isinstance(value, torch.Tensor) or not value.is_floating_point():
            continue
        if value.dtype != torch.float32:
            raise ValueError(
                f"MACE FP32 normalization left tensor {name!r} with dtype {value.dtype}"
            )
        if not torch.isfinite(value).all():
            raise ValueError(f"MACE FP32 normalization produced non-finite tensor {name!r}")
    normalized_dtypes = ", ".join(sorted(source_dtypes))
    print(
        f"MACE source normalized to float32 (source dtypes: {normalized_dtypes}; "
        f"policy: {_FP32_NORMALIZATION_POLICY})",
        file=sys.stderr,
    )
    return tuple(sorted(source_dtypes))


def export(source: Path, state_output: Path, metadata_output: Path, *, schema_version: int) -> None:
    """Export trusted upstream MACE state and conversion metadata.

    This worker runs inside the locked upstream environment. It loads the trusted
    upstream pickle, filters configuration-only entries from the tensor export,
    and writes the configuration and symmetric-contraction layout as JSON. Floating
    state is normalized to FP32 in memory; serialization preserves the resulting
    integer and boolean dtypes.

    Parameters
    ----------
    source : pathlib.Path
        Trusted upstream MACE model pickle.
    state_output : pathlib.Path
        Destination for the detached CPU safetensors state and temporary basis maps.
    metadata_output : pathlib.Path
        Destination for model configuration and contraction-layout metadata.
    schema_version : int
        Export schema version supplied by the installed conversion driver.
    Raises
    ------
    ValueError
        If the pickle does not contain a supported upstream MACE module or its
        tensor-product bases cannot be mapped exactly.
    """
    model = torch.load(source, map_location="cpu", weights_only=False)
    if hasattr(model, "model"):
        model = model.model
    if not isinstance(model, torch.nn.Module) or not type(model).__module__.startswith("mace."):
        raise ValueError("source is not a supported upstream MACE model")
    source_precision = _normalize_source_model(model)
    source_state = model.state_dict()
    config = _config(model)
    tensors = {
        name: value.detach().cpu().contiguous()
        for name, value in source_state.items()
        if isinstance(name, str)
        and isinstance(value, torch.Tensor)
        and not name.startswith("spherical_harmonics")
        and name not in _CONFIGURATION_STATE
    }
    if not tensors:
        raise ValueError("upstream MACE model has no tensor state")
    layouts = _projections(model, config, tensors)
    _tensor_product_weight_signs(model, tensors)
    _symmetric_contraction_weight_transforms(model, config, tensors)
    state_output.parent.mkdir(parents=True, exist_ok=True)
    metadata_output.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(state_output))
    metadata_output.write_text(
        json.dumps(
            {
                "schema_version": schema_version,
                "family": "mace",
                "source_model_class": type(model).__name__,
                "source_precision": list(source_precision),
                "normalization_policy": _FP32_NORMALIZATION_POLICY,
                "config": config,
                "symmetric_contractions": layouts,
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
    """Export one verified MACE checkpoint and its basis-transform metadata.

    Parameters
    ----------
    job : dict[str, object]
        Exact shared extractor job with absolute ``source`` and ``output_dir``
        paths, a JSON-object ``options`` value, and a positive
        ``export_schema_version``.

    Returns
    -------
    None
        Writes the CPU tensor state and JSON construction/packing metadata under
        ``output_dir``.

    Raises
    ------
    ValueError
        If the job, source precision, or exported MACE layout is unsupported.

    Notes
    -----
    Trusted upstream loading, basis analysis, and output errors propagate to the
    shared conversion driver.
    """
    source, state_output, metadata_output, version = _job_paths(job)
    export(source, state_output, metadata_output, schema_version=version)
