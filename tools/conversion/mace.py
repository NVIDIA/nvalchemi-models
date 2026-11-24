# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Convert upstream ``e3nn``-based MACE checkpoints to the native nvalchemi_models format.

This module loads a trusted upstream MACE model, derives the equivalent
:class:`~nvalchemi_models.models.mace.MACEConfig`, and remaps the upstream
``state_dict`` onto a ready-to-train native model.  It requires CUDA and the
upstream ``mace-torch`` package.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

from nvalchemi_models.models._checkpoint import canonical_model_inventory
from nvalchemi_models.models.mace import MACEConfig, MACEModel
from nvalchemi_models.models.mace.checkpoint import MACEConstruction
from tools.converter import ConversionResult, Coverage, ExportBundle

_SYMMETRIC_TRANSFORM_PREFIX = "__nvalchemi_export__.symmetric_contraction"

_RADIAL_SOURCE_ALIASES = {
    "radial_embedding.basis.cutoff": "radial_embedding.bessel_fn.r_max",
    "radial_embedding.basis.frequencies": "radial_embedding.bessel_fn.bessel_weights",
    "radial_embedding.basis.prefactor": "radial_embedding.bessel_fn.prefactor",
    "radial_embedding.cutoff.cutoff": "radial_embedding.cutoff_fn.r_max",
    "radial_embedding.cutoff.order": "radial_embedding.cutoff_fn.p",
    "radial_embedding.transform.a": "radial_embedding.distance_transform.a",
    "radial_embedding.transform.p": "radial_embedding.distance_transform.p",
    "radial_embedding.transform.q": "radial_embedding.distance_transform.q",
    "radial_embedding.transform.covalent_radii": (
        "radial_embedding.distance_transform.covalent_radii"
    ),
}


@dataclass(frozen=True)
class MappingResult:
    """Auditable result of transferring an exported MACE state to native tensors.

    Attributes
    ----------
    state : dict[str, torch.Tensor]
        Native parameter and buffer values produced by the transfer.
    consumed_source : frozenset[str]
        Exported source keys used or explicitly consumed by conversion.
    dropped_source : Mapping[str, str]
        Exported source keys omitted with explicit reasons.
    mapped_native : frozenset[str]
        Native keys copied or transformed from source tensors.
    reconstructed_native : frozenset[str]
        Native keys initialized from configuration or the target model.
    """

    state: dict[str, torch.Tensor]
    consumed_source: frozenset[str]
    dropped_source: Mapping[str, str]
    mapped_native: frozenset[str]
    reconstructed_native: frozenset[str]


def adapt_shape(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Adapt one explicitly singleton-dimension-only tensor layout.

    Arbitrary tensors with equal element counts are not reshaped.  Such a reshape
    can preserve a checkpoint inventory while changing which coefficient belongs
    to which equivariant path.

    Parameters
    ----------
    source : torch.Tensor
        Upstream tensor to transfer.
    target : torch.Tensor
        Reference tensor whose shape defines the required layout.

    Returns
    -------
    torch.Tensor
        Detached CPU source data with the target shape. Only singleton dimensions
        are added or removed; the source dtype is preserved.

    Raises
    ------
    ValueError
        If removing singleton dimensions does not make the tensor shapes equal.
    """
    if tuple(source.shape) == tuple(target.shape):
        return source.detach().cpu()
    source_shape = tuple(size for size in source.shape if size != 1)
    target_shape = tuple(size for size in target.shape if size != 1)
    if source_shape == target_shape:
        return source.reshape(target.shape).detach().cpu()
    raise ValueError(
        f"shape mismatch for tensor: source={tuple(source.shape)}, target={tuple(target.shape)}"
    )


def adapt_covalent_radii(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Copy a shorter covalent-radii vector into the (longer) target table.

    Falls back to :func:`adapt_shape` when the tensors are not 1-D or the source is
    longer than the target.

    Parameters
    ----------
    source : torch.Tensor
        Upstream covalent-radii values.
    target : torch.Tensor
        Native covalent-radii table, including any trailing entries absent upstream.

    Returns
    -------
    torch.Tensor
        CPU tensor with the adapted source values. The one-dimensional prefix
        path returns independent storage with the target shape and dtype; the
        :func:`adapt_shape` fallback preserves the source dtype.

    Raises
    ------
    ValueError
        If the fallback singleton-dimension adaptation cannot reconcile the shapes.
    """
    if source.ndim != 1 or target.ndim != 1 or source.numel() > target.numel():
        return adapt_shape(source, target)
    adapted = target.detach().to(device="cpu", copy=True)
    adapted[: source.numel()] = source.detach().cpu().to(dtype=adapted.dtype)
    return adapted


def _fctp_scalar_categorical_weight_to_linear_table(
    weight: torch.Tensor,
    *,
    irreps_in: Any,
    num_species: int,
    irreps_out: Any,
    linear_weight_numel: int,
) -> torch.Tensor:
    """Arrange scalar-categorical FCTP coefficients as per-species linear rows.

    Parameters
    ----------
    weight : torch.Tensor
        Flattened upstream FCTP weight coefficients.
    irreps_in : Any
        Input irreps descriptor used to identify matching input/output blocks.
    num_species : int
        Number of scalar categorical species represented by the native weight rows.
    irreps_out : Any
        Output irreps descriptor whose matching blocks select converted paths.
    linear_weight_numel : int
        Expected number of coefficients in each native species row.

    Returns
    -------
    torch.Tensor
        Coefficients arranged as a two-dimensional ``(species, paths)`` table.

    Raises
    ------
    ValueError
        If species irreps, coefficient count, or native path width is incompatible.
    """
    if num_species <= 0:
        raise ValueError("species-conditioned FCTP requires one or more scalar categories")
    segments = [
        (mul_in, mul_out)
        for mul_in, ir_in in irreps_in.items
        for mul_out, ir_out in irreps_out.items
        if ir_in == ir_out
    ]
    expected_numel = sum(mul_in * num_species * mul_out for mul_in, mul_out in segments)
    if weight.numel() != expected_numel:
        raise ValueError("FCTP weight does not match scalar-categorical descriptor segments")
    expected_width = expected_numel // num_species
    if linear_weight_numel != expected_width:
        raise ValueError("linear weight does not match scalar-categorical descriptor paths")

    offset = 0
    tables: list[torch.Tensor] = []
    for mul_in, mul_out in segments:
        count = mul_in * num_species * mul_out
        segment = weight.reshape(-1)[offset : offset + count].reshape(mul_in, num_species, mul_out)
        tables.append(segment.permute(1, 0, 2).reshape(num_species, -1))
        offset += count
    return torch.cat(tables, dim=1)


def _convert_indexed_skip_weight(
    source: torch.Tensor,
    target: torch.Tensor,
    *,
    target_module: torch.nn.Module,
) -> torch.Tensor:
    """Map an upstream FCTP skip weight into the native species-table layout.

    Parameters
    ----------
    source : torch.Tensor
        Exported FCTP skip coefficients.
    target : torch.Tensor
        Native skip-weight tensor defining the destination shape.
    target_module : torch.nn.Module
        Native FCTP module providing its irreps and path dimensions.

    Returns
    -------
    torch.Tensor
        Detached CPU tensor matching the native skip-weight layout.

    Raises
    ------
    ValueError
        If the source cannot be represented by the native scalar-categorical path
        layout.
    """
    if tuple(source.shape) == tuple(target.shape):
        return source.detach().cpu()
    return (
        _fctp_scalar_categorical_weight_to_linear_table(
            source,
            irreps_in=target_module.irreps_in,
            num_species=target_module.num_species,
            irreps_out=target_module.irreps_out,
            linear_weight_numel=target_module.linear_weight_numel,
        )
        .detach()
        .cpu()
    )


def pack_symmetric_contraction_weight(
    source: Mapping[str, torch.Tensor],
    *,
    layer_index: int,
    kmax: int,
    correlation: int,
    use_reduced_cg: bool,
    consumed_source: set[str],
    dropped_source: dict[str, str],
) -> torch.Tensor:
    """Pack per-correlation upstream symmetric-contraction weights into one tensor.

    Remaps each upstream e3nn basis chunk into the current ``cue.O3`` basis, then
    concatenates ``weights_max`` / ``weights.<i>`` chunks for every ``k`` channel
    into the single weight tensor the native contraction expects.

    Parameters
    ----------
    source : Mapping[str, torch.Tensor]
        Upstream state dict.
    layer_index : int
        Index of the product layer.
    kmax : int
        Maximum ``k`` channel index.
    correlation : int
        Body-order correlation degree.
    use_reduced_cg : bool
        Whether the reduced CG basis is in use (affects skipping zeroed weights).
    consumed_source : set of str
        Audit set updated with each packed weight and checked zero marker or signed
        basis metadata.
    dropped_source : dict[str, str]
        Audit mapping updated when a zero-marked weight is verified to contain only
        zeros and omitted from the packed tensor.

    Returns
    -------
    torch.Tensor
        The concatenated weight tensor.

    Raises
    ------
    ValueError
        If a required weight chunk or signed basis transform is missing or invalid,
        or a checked zero marker is malformed or disagrees with its tensor.
    """
    suffixes = ["_max"] + [f".{i}" for i in range(correlation - 1)]
    chunks: list[torch.Tensor] = []
    for k in range(kmax + 1):
        for suffix in suffixes:
            key = f"products.{layer_index}.symmetric_contractions.contractions.{k}.weights{suffix}"
            zeroed_key = (
                f"products.{layer_index}.symmetric_contractions.contractions."
                f"{k}.weights{suffix.replace('.', '_')}_zeroed"
            )
            zeroed = False
            if zeroed_key in source:
                zero_marker = source[zeroed_key]
                if zero_marker.dtype is not torch.bool or zero_marker.numel() != 1:
                    raise ValueError(f"invalid symmetric-contraction zero marker {zeroed_key!r}")
                consumed_source.add(zeroed_key)
                zeroed = bool(zero_marker.item())
            if not use_reduced_cg and zeroed:
                if key in source:
                    weight = source[key]
                    if not bool(torch.isfinite(weight).all()) or torch.count_nonzero(weight).item():
                        raise ValueError(
                            f"symmetric-contraction zero marker disagrees with weight {key!r}"
                        )
                    dropped_source[key] = (
                        "weight is marked zeroed by the source and verified to contain only zeros"
                    )
                continue
            if key not in source:
                raise ValueError(f"cannot convert tensor {key}: no upstream source")
            transform_prefix = f"{_SYMMETRIC_TRANSFORM_PREFIX}.{layer_index}.{k}.weights{suffix}"
            chunks.append(
                _remap_symmetric_contraction_weight_chunk(
                    source[key],
                    source=source,
                    layer_index=layer_index,
                    contraction_index=k,
                    suffix=suffix,
                )
            )
            consumed_source.update(
                {
                    key,
                    f"{transform_prefix}.permutation",
                    f"{transform_prefix}.sign",
                }
            )
    if not chunks:
        raise ValueError(
            f"cannot convert products.{layer_index}.symmetric_contractions.weight: "
            "no upstream source"
        )
    return torch.cat(chunks, dim=1)


def _remap_symmetric_contraction_weight_chunk(
    chunk: torch.Tensor,
    *,
    source: Mapping[str, torch.Tensor],
    layer_index: int,
    contraction_index: int,
    suffix: str,
) -> torch.Tensor:
    """Reorder and sign one symmetric-contraction chunk into the native basis.

    Parameters
    ----------
    chunk : torch.Tensor
        Upstream contraction weights with path coefficients on axis 1.
    source : Mapping[str, torch.Tensor]
        Export envelope containing the exact signed path permutation for this chunk.
    layer_index : int
        Product-layer index used to select the exported transform.
    contraction_index : int
        Contraction-channel index used to select the exported transform.
    suffix : str
        Source weight-chunk suffix, such as ``_max`` or ``.0``.

    Returns
    -------
    torch.Tensor
        Weight chunk reordered and signed to match the current ``cue.O3`` basis.

    Raises
    ------
    ValueError
        If the transform is missing or its rank, dimensions, permutation, or signs
        are invalid.
    """
    prefix = f"{_SYMMETRIC_TRANSFORM_PREFIX}.{layer_index}.{contraction_index}.weights{suffix}"
    permutation_key = f"{prefix}.permutation"
    sign_key = f"{prefix}.sign"
    if permutation_key not in source or sign_key not in source:
        raise ValueError(f"missing symmetric-contraction basis transform for {prefix}")
    permutation = source[permutation_key].detach().cpu()
    signs = source[sign_key].detach().cpu()
    if chunk.ndim != 3 or permutation.ndim != 1 or signs.ndim != 1:
        raise ValueError(f"invalid symmetric-contraction basis transform for {prefix}")
    if permutation.numel() != chunk.shape[1] or signs.numel() != chunk.shape[1]:
        raise ValueError(f"symmetric-contraction basis transform shape mismatch for {prefix}")
    if permutation.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"symmetric-contraction permutation must be integral for {prefix}")
    if permutation.numel() and (
        int(permutation.min()) < 0 or int(permutation.max()) >= chunk.shape[1]
    ):
        raise ValueError(f"symmetric-contraction permutation is out of bounds for {prefix}")
    if permutation.unique().numel() != permutation.numel():
        raise ValueError(f"symmetric-contraction permutation is not one-to-one for {prefix}")
    signs_float = signs.to(dtype=chunk.dtype)
    if not torch.all(torch.abs(signs_float) == 1):
        raise ValueError(f"symmetric-contraction signs must be ±1 for {prefix}")
    remapped = torch.empty_like(chunk)
    remapped[:, permutation.to(dtype=torch.int64), :] = chunk * signs_float[None, :, None]
    return remapped


def _convert_tensor_product_weight(
    source: Mapping[str, torch.Tensor],
    *,
    source_key: str,
    target: torch.Tensor,
    layer_index: int,
) -> torch.Tensor:
    """Apply the exported path signs to a radial tensor-product terminal weight.

    Parameters
    ----------
    source : Mapping[str, torch.Tensor]
        Exported state and tensor-product path signs.
    source_key : str
        Key of the upstream weight to convert.
    target : torch.Tensor
        Native weight defining the accepted singleton-only shape adaptation.
    layer_index : int
        Interaction index selecting the path-sign vector.

    Returns
    -------
    torch.Tensor
        Converted CPU tensor in the current ``cue.O3`` basis.

    Raises
    ------
    ValueError
        If the sign vector is missing or incompatible with the converted weight.
    """
    sign_key = f"__nvalchemi_export__.conv_tp_sign.{layer_index}"
    if sign_key not in source:
        raise ValueError(f"missing upstream tensor-product signs for interactions.{layer_index}")
    try:
        converted = adapt_shape(source[source_key], target)
    except ValueError as exc:
        raise ValueError(
            f"tensor-product weight shape mismatch for {source_key}: "
            f"source={tuple(source[source_key].shape)}, target={tuple(target.shape)}"
        ) from exc
    signs = source[sign_key].detach().cpu().to(dtype=converted.dtype)
    if signs.ndim != 1 or converted.shape[-1] != signs.numel():
        raise ValueError(
            f"tensor-product sign shape mismatch for {source_key}: "
            f"weight={tuple(converted.shape)}, signs={tuple(signs.shape)}"
        )
    return converted * signs


def _validate_source_scalar(
    source: Mapping[str, torch.Tensor], key: str, expected: float, *, label: str
) -> None:
    """Require one finite exported scalar to match its declared construction value.

    Parameters
    ----------
    source : Mapping[str, torch.Tensor]
        Exported MACE state.
    key : str
        Exact source key to check.
    expected : float
        Scalar value declared by the native construction.
    label : str
        Configuration field named in errors.

    Raises
    ------
    ValueError
        If the tensor is not a finite scalar or differs from ``expected``.
    """
    tensor = source[key]
    if tensor.numel() != 1 or tensor.is_complex() or not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"MACE source configuration tensor {key!r} is not a finite scalar")
    if float(tensor.detach().cpu().item()) != float(expected):
        raise ValueError(f"MACE source tensor {key!r} does not match construction field {label!r}")


def _account_noncanonical_source(
    source: Mapping[str, torch.Tensor],
    consumed_source: set[str],
    config: MACEConfig,
    symmetric_contractions: Mapping[int, int],
) -> dict[str, str]:
    """Validate or explain exported MACE entries without native state counterparts.

    Parameters
    ----------
    source : Mapping[str, torch.Tensor]
        Complete upstream state and temporary basis metadata.
    consumed_source : set[str]
        Source entries already used to build native tensors; validated construction
        values are added to this set.
    config : MACEConfig
        Typed native construction used to check duplicated scalar state.
    symmetric_contractions : Mapping[int, int]
        Declared maximum contraction-channel index per product layer; used to
        restrict omission of generated source basis matrices to known channels.

    Returns
    -------
    dict[str, str]
        Specific reasons for safely omitted zero-sized, unit-mask, generated, or
        unused source entries.

    Raises
    ------
    ValueError
        If a recognized entry has the wrong value or unsupported shape, or if an
        entry has no explicit conversion rule.
    """
    dropped: dict[str, str] = {}
    configured_scalars = {
        "num_interactions": (float(config.num_interactions), "num_interactions"),
        "r_max": (float(config.cutoff), "cutoff"),
        "scale_shift.scale": (float(config.energy_scale), "energy_scale"),
        "scale_shift.shift": (float(config.atomic_energy_bias), "atomic_energy_bias"),
    }
    for key, (expected, label) in configured_scalars.items():
        if key in source and key not in consumed_source:
            _validate_source_scalar(source, key, expected, label=label)
            consumed_source.add(key)

    unused_repulsion_cutoff = {
        "pair_repulsion_fn.r_max": (float(config.cutoff), "cutoff"),
        "pair_repulsion_fn.cutoff.p": (float(config.cutoff_exponent), "cutoff_exponent"),
        "pair_repulsion_fn.cutoff.r_max": (float(config.cutoff), "cutoff"),
    }
    for key, (expected, label) in unused_repulsion_cutoff.items():
        if key not in source or key in consumed_source:
            continue
        _validate_source_scalar(source, key, expected, label=label)
        dropped[key] = (
            "unused legacy ZBL cutoff state; upstream ZBLBasis.forward derives its "
            "envelope from covalent radii and does not call this cutoff child"
        )

    for key in source:
        if key in consumed_source or key in dropped:
            continue
        value = source[key]
        if re.fullmatch(
            r"(?:node_embedding\.linear|interactions\.\d+\.(?:linear|linear_up)|"
            r"products\.\d+\.linear|readouts\.\d+\.linear(?:_\d+)?)\.bias",
            key,
        ):
            if value.numel() != 0:
                raise ValueError(f"unsupported non-empty source bias tensor {key!r}")
            dropped[key] = "empty source bias tensor; this fixed MACE layer has no bias values"
            continue
        if re.fullmatch(r"interactions\.\d+\.conv_tp\.weight", key):
            if value.numel() != 0:
                raise ValueError(f"unsupported static tensor-product weight {key!r}")
            dropped[key] = (
                "empty source tensor-product weight; edge weights are supplied by the "
                "radial network"
            )
            continue
        if re.fullmatch(
            r"(?:node_embedding\.linear\.output_mask|"
            r"interactions\.\d+\.(?:conv_tp|linear|linear_up|skip_tp)\.output_mask|"
            r"products\.\d+\.linear\.output_mask|"
            r"readouts\.\d+\.linear(?:_\d+)?\.output_mask)",
            key,
        ):
            if (
                value.ndim != 1
                or value.numel() == 0
                or not bool(torch.isfinite(value).all())
                or not torch.equal(value, torch.ones_like(value))
            ):
                raise ValueError(f"unsupported non-unit source channel mask {key!r}")
            dropped[key] = (
                "all-ones structural source mask; native equivariant layers encode "
                "the same configured paths without a separate mask tensor"
            )
            continue
        wigner = re.fullmatch(
            r"interactions\.\d+\.conv_tp\._compiled_main_left_right\._w3j_(\d+)_(\d+)_(\d+)",
            key,
        )
        if wigner is not None:
            dimensions = tuple(2 * int(degree) + 1 for degree in wigner.groups())
            if (
                tuple(value.shape) != dimensions
                or not value.is_floating_point()
                or not bool(torch.isfinite(value).all())
            ):
                raise ValueError(f"unsupported generated MACE coupling tensor {key!r}")
            dropped[key] = (
                "generated e3nn Wigner coupling cache; native equivariant operations "
                "construct coupling coefficients from the configured irreps"
            )
            continue
        u_matrix = re.fullmatch(
            r"products\.(\d+)\.symmetric_contractions\.contractions\.(\d+)\.U_matrix_(\d+)",
            key,
        )
        if u_matrix is not None:
            layer_index = int(u_matrix.group(1))
            contraction_index = int(u_matrix.group(2))
            degree = int(u_matrix.group(3))
            if (
                layer_index not in symmetric_contractions
                or contraction_index > symmetric_contractions[layer_index]
                or degree < 1
                or degree > config.correlation
                or value.numel() == 0
                or value.ndim not in {degree + 1, degree + 2}
                or not value.is_floating_point()
                or not bool(torch.isfinite(value).all())
            ):
                raise ValueError(f"unsupported generated MACE contraction matrix {key!r}")
            dropped[key] = (
                "generated source symmetric-contraction basis matrix; native contraction "
                "constructs its basis from the configured irreps while learned weights "
                "are transferred separately"
            )
    return dropped


def convert_upstream_state_to_native_state(
    source: Mapping[str, torch.Tensor],
    target: Mapping[str, torch.Tensor],
    config: MACEConfig,
    *,
    target_model: torch.nn.Module,
    symmetric_contractions: Mapping[int, int],
) -> MappingResult:
    """Remap an upstream state dict onto the native module layout.

    Iterates over the target tensors and, for each, finds or constructs the
    corresponding upstream tensor. Symmetric-contraction weights are packed, the
    atomic-energy shift is reset, ``e0`` is upcast to ``float64``, pair-repulsion
    coefficients are scaled by the energy scale, and buffers absent upstream are
    taken from the target. The returned audit sets distinguish copied or transformed
    values from values reconstructed from the target model.

    Parameters
    ----------
    source : Mapping[str, torch.Tensor]
        Upstream state dict.
    target : Mapping[str, torch.Tensor]
        Native target state dict (defines the required keys and shapes).
    config : MACEConfig
        The derived native configuration.
    target_model : torch.nn.Module
        The native model (used to resolve per-layer contraction parameters and
        buffer names).
    symmetric_contractions : Mapping[int, int]
        Maximum exported contraction-block index (``kmax``) per product layer,
        used to pack separate upstream contraction weights.

    Returns
    -------
    MappingResult
        ``state`` contains the converted native tensors. ``consumed_source`` lists
        exported keys accounted for by the transfer; ``mapped_native`` lists native
        keys copied or transformed from source tensors; and ``reconstructed_native``
        lists native keys initialized from the target model or configuration.

    Raises
    ------
    ValueError
        If a required target tensor has no upstream source or cannot be reshaped.
    RuntimeError
        If any native target key is left unmapped or unreconstructed.
    """
    unsupported_dtype = next(
        (
            (name, tensor.dtype)
            for name, tensor in source.items()
            if not name.startswith("__nvalchemi_export__.")
            and tensor.is_floating_point()
            and tensor.dtype != torch.float32
        ),
        None,
    )
    if unsupported_dtype is not None:
        name, dtype = unsupported_dtype
        raise ValueError(
            f"unsupported upstream floating-point tensor {name!r} with dtype {dtype}; "
            "reconvert from a float32 upstream model"
        )
    family = "MACE-MPA-0"
    converted: dict[str, torch.Tensor] = {}
    consumed_source: set[str] = set()
    dropped_source: dict[str, str] = {}
    mapped_native: set[str] = set()
    reconstructed_native: set[str] = set()
    target_buffer_names = {name for name, _buffer in target_model.named_buffers()}

    def copy_source(source_key: str, destination: torch.Tensor, *, target_key: str) -> torch.Tensor:
        """Mark one upstream key consumed and reshape it to the target layout.

        Parameters
        ----------
        source_key : str
            Upstream state-dictionary key.
        destination : torch.Tensor
            Native target tensor whose shape defines the required layout.
        target_key : str
            Native key used in conversion errors.

        Returns
        -------
        torch.Tensor
            Detached CPU source tensor adapted to ``destination`` shape.

        Raises
        ------
        ValueError
            If the upstream state does not contain ``source_key``.
        """
        if source_key not in source:
            raise ValueError(f"cannot convert {family} tensor {target_key}: no upstream source")
        consumed_source.add(source_key)
        return adapt_shape(source[source_key], destination)

    def copy_cutoff_order(
        source_key: str, destination: torch.Tensor, *, target_key: str
    ) -> torch.Tensor:
        """Copy the configured integer polynomial order to its native integer buffer."""
        _validate_source_scalar(
            source,
            source_key,
            float(config.cutoff_exponent),
            label="cutoff_exponent",
        )
        if destination.numel() != 1 or destination.is_floating_point():
            raise ValueError(f"native MACE cutoff order has an unsupported dtype for {target_key}")
        consumed_source.add(source_key)
        return torch.full_like(destination, int(config.cutoff_exponent)).detach().cpu()

    for key, target_tensor in target.items():
        if key == "pair_repulsion_fn.envelope.p":
            source_key = "pair_repulsion_fn.p"
            converted[key] = copy_cutoff_order(source_key, target_tensor, target_key=key)
            mapped_native.add(key)
            continue

        if key == "pair_repulsion_fn.envelope.covalent_radii":
            source_key = "pair_repulsion_fn.covalent_radii"
            if source_key not in source:
                raise ValueError(f"cannot convert {family} tensor {key}: no upstream source")
            consumed_source.add(source_key)
            converted[key] = adapt_covalent_radii(source[source_key], target_tensor)
            mapped_native.add(key)
            continue

        if key in _RADIAL_SOURCE_ALIASES:
            source_key = _RADIAL_SOURCE_ALIASES[key]
            if source_key in {
                "radial_embedding.bessel_fn.r_max",
                "radial_embedding.cutoff_fn.r_max",
            }:
                _validate_source_scalar(source, source_key, float(config.cutoff), label="cutoff")
            if key == "radial_embedding.cutoff.order":
                converted[key] = copy_cutoff_order(source_key, target_tensor, target_key=key)
            else:
                converted[key] = copy_source(source_key, target_tensor, target_key=key)
            mapped_native.add(key)
            continue

        if (
            key in target_buffer_names
            and not target_tensor.is_floating_point()
            and not target_tensor.is_complex()
        ):
            converted[key] = target_tensor.detach().cpu()
            reconstructed_native.add(key)
            continue

        if key.endswith(".skip_tp.weight"):
            target_module = target_model.get_submodule(key.removesuffix(".weight"))
            if key not in source:
                raise ValueError(f"cannot convert {family} tensor {key}: no upstream source")
            consumed_source.add(key)
            converted[key] = _convert_indexed_skip_weight(
                source[key],
                target_tensor,
                target_module=target_module,
            )
            mapped_native.add(key)
            continue

        conv_weight = re.fullmatch(r"interactions\.(\d+)\.conv_tp_weights\.layer(\d+)\.weight", key)
        if conv_weight is not None:
            layer_index, weight_layer = (int(value) for value in conv_weight.groups())
            mlp = target_model.get_submodule(f"interactions.{layer_index}.conv_tp_weights")
            if weight_layer != len(mlp.hs) - 2:
                converted[key] = copy_source(key, target_tensor, target_key=key)
            else:
                if key not in source:
                    raise ValueError(f"cannot convert {family} tensor {key}: no upstream source")
                consumed_source.update({key, f"__nvalchemi_export__.conv_tp_sign.{layer_index}"})
                converted[key] = _convert_tensor_product_weight(
                    source,
                    source_key=key,
                    target=target_tensor,
                    layer_index=layer_index,
                )
            mapped_native.add(key)
            continue

        if key.endswith(".symmetric_contractions.weight"):
            if key in source:
                converted[key] = copy_source(key, target_tensor, target_key=key)
                mapped_native.add(key)
                continue
            match = re.match(r"products\.(\d+)\.symmetric_contractions\.weight$", key)
            if match is None:
                raise ValueError(f"cannot convert {family} tensor {key}: no upstream source")
            layer_index = int(match.group(1))
            kmax = symmetric_contractions.get(layer_index)
            if kmax is None:
                raise ValueError(f"cannot convert {family} tensor {key}: no upstream source")
            packed = pack_symmetric_contraction_weight(
                source,
                layer_index=layer_index,
                kmax=kmax,
                correlation=config.correlation,
                use_reduced_cg=False,
                consumed_source=consumed_source,
                dropped_source=dropped_source,
            )
            converted[key] = adapt_shape(packed, target_tensor)
            mapped_native.add(key)
            continue

        if key.endswith(".symmetric_contractions.projection"):
            match = re.match(r"products\.(\d+)\.symmetric_contractions\.projection$", key)
            if match is None:
                raise ValueError(f"cannot convert {family} tensor {key}: no upstream source")
            layer_index = int(match.group(1))
            converted[key] = target_tensor.detach().cpu()
            reconstructed_native.add(key)
            continue

        if key in {"energy_head.scale", "energy_head.bias"}:
            # Upstream MPA stores this as model-level calibration rather than
            # an EnergyHead state tensor. _mace_upstream_worker records its
            # value in the clean native config, which constructs this table.
            converted[key] = target_tensor.detach().cpu()
            reconstructed_native.add(key)
            continue

        if key == "energy_head.atomic_energy_shift.weight":
            converted[key] = target_tensor.detach().cpu()
            reconstructed_native.add(key)
            continue

        if key == "energy_head.e0":
            if key in source:
                converted[key] = copy_source(key, target_tensor, target_key=key).to(
                    dtype=torch.float64
                )
                mapped_native.add(key)
            else:
                converted[key] = target_tensor.detach().cpu().to(dtype=torch.float64)
                reconstructed_native.add(key)
            continue

        if key == "node_embedding.weight":
            source_key = "node_embedding.linear.weight"
            source_weight = source.get(source_key)
            if source_weight is None or source_weight.ndim != 1:
                raise ValueError("MACE node embedding must export as one flat categorical table")
            if source_weight.numel() != target_tensor.numel():
                raise ValueError(
                    "MACE node embedding table size differs: "
                    f"source={source_weight.numel()}, target={target_tensor.numel()}"
                )
            consumed_source.add(source_key)
            converted[key] = source_weight.reshape_as(target_tensor).detach().cpu()
            mapped_native.add(key)
            continue

        if key == "pair_repulsion_fn.c":
            if key in source:
                pair_coefficients = copy_source(key, target_tensor, target_key=key)
                mapped_native.add(key)
            else:
                pair_coefficients = target_tensor.detach().cpu()
                reconstructed_native.add(key)
            converted[key] = pair_coefficients * float(config.energy_scale)
            continue

        if key not in source:
            if key in target_buffer_names:
                converted[key] = target_tensor.detach().cpu()
                reconstructed_native.add(key)
                continue
            raise ValueError(f"cannot convert {family} tensor {key}: no upstream source")
        try:
            if key.endswith("covalent_radii"):
                converted[key] = adapt_covalent_radii(
                    copy_source(key, target_tensor, target_key=key), target_tensor
                )
            else:
                converted[key] = copy_source(key, target_tensor, target_key=key)
        except ValueError as exc:
            raise ValueError(
                f"shape mismatch for {key}: source={tuple(source[key].shape)}, "
                f"target={tuple(target_tensor.shape)}"
            ) from exc
        mapped_native.add(key)

    missing = set(target) - mapped_native - reconstructed_native
    if missing:
        raise RuntimeError(f"unmapped native MACE tensors: {sorted(missing)}")
    dropped_source.update(
        _account_noncanonical_source(source, consumed_source, config, symmetric_contractions)
    )
    unaccounted_source = set(source) - consumed_source - set(dropped_source)
    if unaccounted_source:
        raise ValueError(f"unaccounted MACE source tensors: {sorted(unaccounted_source)}")
    return MappingResult(
        state=converted,
        consumed_source=frozenset(consumed_source),
        dropped_source=dropped_source,
        mapped_native=frozenset(mapped_native),
        reconstructed_native=frozenset(reconstructed_native),
    )


def _symmetric_contraction_layout(metadata: Mapping[str, object]) -> dict[int, int]:
    """Read the upstream worker's explicit symmetric-contraction packing map."""
    raw_layouts = metadata.get("symmetric_contractions", [])
    if not isinstance(raw_layouts, list):
        raise ValueError("MACE exporter symmetric-contraction layout is invalid")
    layouts: dict[int, int] = {}
    for value in raw_layouts:
        if (
            not isinstance(value, Mapping)
            or set(value) != {"layer_index", "kmax"}
            or type(value["layer_index"]) is not int
            or type(value["kmax"]) is not int
            or value["layer_index"] in layouts
        ):
            raise ValueError("MACE exporter symmetric-contraction layout is invalid")
        layouts[value["layer_index"]] = value["kmax"]
    return layouts


def map_export(bundle: ExportBundle, options: Mapping[str, object]) -> ConversionResult:
    """Map one MACE export to a typed native construction and canonical state.

    Parameters
    ----------
    bundle : ExportBundle
        Export metadata, source tensors, and the worker-declared symmetric
        contraction layout.
    options : mapping of str to object
        Recipe options. MACE currently accepts no options.

    Returns
    -------
    ConversionResult
        Native construction, mapped and deterministically reconstructed state,
        parameter trainability, and two-sided tensor coverage.

    Raises
    ------
    ValueError
        If options, export metadata, or source tensor mappings are unsupported
        or inconsistent with the native model.
    RuntimeError
        If the source state leaves native tensors unmapped.

    Notes
    -----
    This mapper constructs the native MACE model on CUDA while validating the
    source-to-target mapping.
    """
    if options:
        raise ValueError(f"MACE recipe does not support options: {sorted(options)}")
    metadata = bundle.metadata
    if metadata.get("family") != "mace":
        raise ValueError("upstream export is not a MACE checkpoint")
    config_value = metadata.get("config")
    if not isinstance(config_value, Mapping):
        raise ValueError("MACE export is missing its native configuration")
    config = MACEConfig.model_validate(config_value)
    construction = MACEConstruction(config=config)
    model = MACEModel.from_construction(construction, device="cuda", validate_inputs=False)
    inventory = canonical_model_inventory(model, excluded_name_markers=(".f.m.graphs.",))
    model_state = model.state_dict()
    target = {name: model_state[name] for name in inventory}
    result = convert_upstream_state_to_native_state(
        bundle.tensors,
        target,
        config,
        target_model=model,
        symmetric_contractions=_symmetric_contraction_layout(metadata),
    )
    reasons: dict[str, str] = {}
    for name in result.reconstructed_native:
        if name.endswith(".symmetric_contractions.projection"):
            reasons[name] = "fixed equivariant projection constructed from MACE configuration"
        elif name in {"energy_head.scale", "energy_head.bias"}:
            reasons[name] = "atomic-energy calibration constructed from MACE configuration"
        elif name == "energy_head.atomic_energy_shift.weight":
            reasons[name] = "source atomic energies encoded in MACE construction configuration"
        elif name == "energy_head.e0":
            reasons[name] = "MACE configuration's deterministic reference energy default"
        elif name in target and name in {buffer_name for buffer_name, _ in model.named_buffers()}:
            reasons[name] = "deterministic native buffer derived from MACE construction"
        else:
            raise ValueError(f"MACE reconstruction has no declared rule: {name}")
    coverage = Coverage(
        consumed_source=result.consumed_source,
        dropped_source=result.dropped_source,
        mapped_target=result.mapped_native,
        reconstructed_target=reasons,
    )
    parameter_trainability = {
        name: entry["requires_grad"]
        for name, entry in inventory.items()
        if entry["kind"] == "parameter"
    }
    return ConversionResult(
        model_type="mace",
        construction_version=1,
        construction=construction,
        state_dict=result.state,
        coverage=coverage,
        parameter_trainability=parameter_trainability,
    )
