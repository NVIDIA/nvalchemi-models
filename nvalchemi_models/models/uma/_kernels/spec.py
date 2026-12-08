# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compile-time model geometry shared by architecture-specific UMA kernels.

The spec contains model facts only.  SM80/SM90 launch policy and tile choices stay
in their respective backends, while both architectures derive the same tensor
layouts and immutable lookup tables from this module.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

BF16X6_PATH_WIDTH = 128
_KEY_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*\Z")


def _prefix_offsets(widths: tuple[int, ...]) -> tuple[int, ...]:
    offsets: list[int] = []
    offset = 0
    for width in widths:
        offsets.append(offset)
        offset += width
    return tuple(offsets)


def _require_int(name: str, value: object, *, minimum: int) -> None:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")


@dataclass(frozen=True, slots=True)
class UMASpec:
    """Immutable UMA model geometry used to specialize native kernels."""

    key: str
    lmax: int
    mmax: int
    sphere_channels: int
    hidden_channels: int
    edge_channels: int
    num_distance_basis: int
    num_layers: int
    edge_degree_rescale: float = 5.0

    def __post_init__(self) -> None:
        """Validate the prepared model geometry and layout."""
        if type(self.key) is not str:
            raise TypeError("key must be a str")
        if _KEY_PATTERN.fullmatch(self.key) is None:
            raise ValueError("key must be a non-empty lowercase kebab-case identifier")

        _require_int("lmax", self.lmax, minimum=1)
        _require_int("mmax", self.mmax, minimum=0)
        if self.mmax > self.lmax:
            raise ValueError("mmax must be <= lmax")
        for name in (
            "sphere_channels",
            "hidden_channels",
            "edge_channels",
            "num_distance_basis",
            "num_layers",
        ):
            _require_int(name, getattr(self, name), minimum=1)

        # The current fused epilogues assign exactly one 128-channel row to a
        # native path.  Edge inputs may have a tail; channel axes may not.
        for name in ("sphere_channels", "hidden_channels"):
            value = getattr(self, name)
            if value != BF16X6_PATH_WIDTH:
                raise ValueError(f"{name} must equal BF16X6_PATH_WIDTH={BF16X6_PATH_WIDTH}")

        if isinstance(self.edge_degree_rescale, bool) or not isinstance(
            self.edge_degree_rescale, int | float
        ):
            raise TypeError("edge_degree_rescale must be a real number")
        if not math.isfinite(float(self.edge_degree_rescale)):
            raise ValueError("edge_degree_rescale must be finite")
        if self.edge_degree_rescale <= 0:
            raise ValueError("edge_degree_rescale must be positive")

    @property
    def cache_key(self) -> tuple[int | float, ...]:
        """Complete geometry identity for generated-code caches."""
        return (
            self.lmax,
            self.mmax,
            self.sphere_channels,
            self.hidden_channels,
            self.edge_channels,
            self.num_distance_basis,
            self.num_layers,
            float(self.edge_degree_rescale),
        )

    @property
    def degree_row_counts(self) -> tuple[int, ...]:
        """Full real-spherical-harmonic rows for each degree."""
        return tuple(2 * degree + 1 for degree in range(self.lmax + 1))

    @property
    def degree_row_offsets(self) -> tuple[int, ...]:
        """Return the degree row offsets metadata for this kernel contract."""
        return tuple(degree * degree for degree in range(self.lmax + 1))

    @property
    def full_rows(self) -> int:
        """Return the full rows metadata for this kernel contract."""
        return (self.lmax + 1) ** 2

    @property
    def retained_degree_row_counts(self) -> tuple[int, ...]:
        """Rows retained by the model's ``mmax`` truncation, per degree."""
        return tuple(2 * min(degree, self.mmax) + 1 for degree in range(self.lmax + 1))

    @property
    def retained_degree_row_starts(self) -> tuple[int, ...]:
        """First retained row within each full degree block."""
        return tuple(degree - min(degree, self.mmax) for degree in range(self.lmax + 1))

    @property
    def reduced_rows(self) -> int:
        """Return the reduced rows metadata for this kernel contract."""
        return sum(self.retained_degree_row_counts)

    @property
    def m_degree_counts(self) -> tuple[int, ...]:
        """Number of degrees represented by each non-negative order."""
        return tuple(self.lmax - order + 1 for order in range(self.mmax + 1))

    @property
    def m_row_counts(self) -> tuple[int, ...]:
        """M-major real row counts; positive and negative rows share a mode."""
        counts = self.m_degree_counts
        return (counts[0],) + tuple(2 * count for count in counts[1:])

    @property
    def m_row_offsets(self) -> tuple[int, ...]:
        """Return the m row offsets metadata for this kernel contract."""
        return _prefix_offsets(self.m_row_counts)

    @staticmethod
    def _full_lm_index(degree: int, order: int) -> int:
        return degree * degree + degree + order

    @property
    def m_positive_full_indices(self) -> tuple[tuple[int, ...], ...]:
        """L-major indices for m >= 0, grouped by absolute order."""
        return tuple(
            tuple(self._full_lm_index(degree, order) for degree in range(order, self.lmax + 1))
            for order in range(self.mmax + 1)
        )

    @property
    def m_negative_full_indices(self) -> tuple[tuple[int, ...], ...]:
        """L-major indices for m < 0; the m=0 entry is empty."""
        return ((),) + tuple(
            tuple(self._full_lm_index(degree, -order) for degree in range(order, self.lmax + 1))
            for order in range(1, self.mmax + 1)
        )

    @property
    def m_full_index_groups(self) -> tuple[tuple[int, ...], ...]:
        """Return the m full index groups metadata for this kernel contract."""
        positive = self.m_positive_full_indices
        negative = self.m_negative_full_indices
        return tuple(positive[order] + negative[order] for order in range(self.mmax + 1))

    @property
    def full_l_to_m_indices(self) -> tuple[int, ...]:
        """Gather full L-major rows into the model's reduced M-major order."""
        return tuple(index for group in self.m_full_index_groups for index in group)

    @property
    def m_to_l_indices(self) -> tuple[int, ...]:
        """Gather reduced M-major rows into reduced L-major order."""
        m_labels: list[tuple[int, int]] = []
        for order in range(self.mmax + 1):
            m_labels.extend((degree, order) for degree in range(order, self.lmax + 1))
            if order:
                m_labels.extend((degree, -order) for degree in range(order, self.lmax + 1))
        m_positions = {label: index for index, label in enumerate(m_labels)}
        return tuple(
            m_positions[(degree, order)]
            for degree in range(self.lmax + 1)
            for order in range(-min(degree, self.mmax), min(degree, self.mmax) + 1)
        )

    @property
    def l_to_m_indices(self) -> tuple[int, ...]:
        """Inverse permutation of :attr:`m_to_l_indices`."""
        inverse = [0] * self.reduced_rows
        for l_index, m_index in enumerate(self.m_to_l_indices):
            inverse[m_index] = l_index
        return tuple(inverse)

    @property
    def compact_wigner_forward_shapes(self) -> tuple[tuple[int, int], ...]:
        """Per-degree ``(retained output, full input)`` block shapes."""
        return tuple(
            zip(
                self.retained_degree_row_counts,
                self.degree_row_counts,
                strict=True,
            )
        )

    @property
    def compact_wigner_inverse_shapes(self) -> tuple[tuple[int, int], ...]:
        """Per-degree ``(full output, retained input)`` block shapes."""
        return tuple((full, retained) for retained, full in self.compact_wigner_forward_shapes)

    @property
    def compact_wigner_offsets(self) -> tuple[int, ...]:
        """Return the compact wigner offsets metadata for this kernel contract."""
        widths = tuple(rows * columns for rows, columns in self.compact_wigner_forward_shapes)
        return _prefix_offsets(widths)

    @property
    def compact_wigner_width(self) -> int:
        """Return the compact wigner width metadata for this kernel contract."""
        return sum(rows * columns for rows, columns in self.compact_wigner_forward_shapes)

    @property
    def edge_input_width(self) -> int:
        """Return the edge input width metadata for this kernel contract."""
        return self.num_distance_basis + 2 * self.edge_channels

    @property
    def edge_degree_radial_width(self) -> int:
        """Return the edge degree radial width metadata for this kernel contract."""
        return (self.lmax + 1) * self.sphere_channels

    @property
    def edge_degree_linear_shapes(self) -> tuple[tuple[int, int], ...]:
        """``(input, output)`` shapes for the three edge-degree linears."""
        return (
            (self.edge_input_width, self.hidden_channels),
            (self.hidden_channels, self.hidden_channels),
            (self.hidden_channels, self.edge_degree_radial_width),
        )

    @property
    def conv1_input_widths(self) -> tuple[int, ...]:
        """Return the conv1 input widths metadata for this kernel contract."""
        paired_channels = 2 * self.sphere_channels
        return tuple(rows * paired_channels for rows in self.m_row_counts)

    @property
    def conv1_value_output_widths(self) -> tuple[int, ...]:
        """Return the conv1 value output widths metadata for this kernel contract."""
        return tuple(rows * self.hidden_channels for rows in self.m_row_counts)

    @property
    def conv1_gate_width(self) -> int:
        """Return the conv1 gate width metadata for this kernel contract."""
        return self.lmax * self.hidden_channels

    @property
    def conv1_raw_output_widths(self) -> tuple[int, ...]:
        """Return the conv1 raw output widths metadata for this kernel contract."""
        values = self.conv1_value_output_widths
        return (values[0] + self.conv1_gate_width,) + values[1:]

    @property
    def conv1_gemm_shapes(self) -> tuple[tuple[int, int], ...]:
        """Return the conv1 gemm shapes metadata for this kernel contract."""
        return tuple(zip(self.conv1_input_widths, self.conv1_raw_output_widths, strict=True))

    @property
    def conv1_activated_width(self) -> int:
        """Return the conv1 activated width metadata for this kernel contract."""
        return self.reduced_rows * self.hidden_channels

    @property
    def conv1_auxiliary_width(self) -> int:
        # One scalar SiLU row plus lmax sigmoid-gate rows.
        """Return the conv1 auxiliary width metadata for this kernel contract."""
        return (self.lmax + 1) * self.hidden_channels

    @property
    def conv1_gate_index(self) -> tuple[int, ...]:
        """Gate row selected by each non-scalar activated M-major row."""
        indices = list(range(self.lmax))
        for order in range(1, self.mmax + 1):
            per_sign = list(range(order - 1, self.lmax))
            indices.extend(per_sign)
            indices.extend(per_sign)
        return tuple(indices)

    @property
    def conv1_radial_split_widths(self) -> tuple[int, ...]:
        """Return the conv1 radial split widths metadata for this kernel contract."""
        widths = self.conv1_input_widths
        return (widths[0],) + tuple(width // 2 for width in widths[1:])

    @property
    def conv1_radial_width(self) -> int:
        """Return the conv1 radial width metadata for this kernel contract."""
        return sum(self.conv1_radial_split_widths)

    @property
    def radial_w1_shape(self) -> tuple[int, int]:
        """Return the radial w1 shape metadata for this kernel contract."""
        return self.num_layers * self.hidden_channels, self.edge_input_width

    @property
    def radial_fc2_shape(self) -> tuple[int, int, int]:
        """Return the radial fc2 shape metadata for this kernel contract."""
        return self.num_layers, self.hidden_channels, self.hidden_channels

    @property
    def radial_fc3_shape(self) -> tuple[int, int, int]:
        """Return the radial fc3 shape metadata for this kernel contract."""
        return self.num_layers, self.conv1_radial_width, self.hidden_channels

    @property
    def conv1_weight_block_counts(self) -> tuple[int, ...]:
        """Return the conv1 weight block counts metadata for this kernel contract."""
        inputs = self.conv1_input_widths
        outputs = self.conv1_raw_output_widths
        real_count = (inputs[0] // BF16X6_PATH_WIDTH) * (outputs[0] // BF16X6_PATH_WIDTH)
        complex_counts = tuple(
            3 * (input_width // (2 * BF16X6_PATH_WIDTH)) * (output_width // (2 * BF16X6_PATH_WIDTH))
            for input_width, output_width in zip(inputs[1:], outputs[1:], strict=True)
        )
        return (real_count,) + complex_counts

    @property
    def conv1_weight_block_ranges(self) -> tuple[tuple[int, int], ...]:
        """Return the conv1 weight block ranges metadata for this kernel contract."""
        starts = self.conv1_weight_block_offsets
        return tuple(
            (start, start + count)
            for start, count in zip(starts, self.conv1_weight_block_counts, strict=True)
        )

    @property
    def conv1_weight_block_offsets(self) -> tuple[int, ...]:
        """Return the conv1 weight block offsets metadata for this kernel contract."""
        return _prefix_offsets(self.conv1_weight_block_counts)

    @property
    def conv1_packed_weight_blocks(self) -> int:
        """Return the conv1 packed weight blocks metadata for this kernel contract."""
        return sum(self.conv1_weight_block_counts)

    @property
    def conv1_raw_block_offsets(self) -> tuple[int, ...]:
        """Return the conv1 raw block offsets metadata for this kernel contract."""
        block_counts = tuple(width // BF16X6_PATH_WIDTH for width in self.conv1_raw_output_widths)
        return _prefix_offsets(block_counts)

    @property
    def conv1_gate_bundles(self) -> tuple[tuple[int, ...], ...]:
        """Raw-output tasks owned by each gate-affinity visitor bundle."""
        raw_offsets = self.conv1_raw_block_offsets
        bundles: list[tuple[int, ...]] = []
        for degree in range(1, self.lmax + 1):
            gate = degree - 1
            tasks = [gate]
            if degree == 1:
                tasks.append(self.lmax)  # scalar m=0 value
            tasks.append(self.lmax + degree)  # non-scalar m=0 value
            tasks.extend(
                raw_offsets[order] + degree - order
                for order in range(1, min(degree, self.mmax) + 1)
            )
            bundles.append(tuple(tasks))
        return tuple(bundles)

    @property
    def conv1_gate_bundle_path_counts(self) -> tuple[int, ...]:
        """Real GEMM paths executed by each gate bundle after Gaussian 3M."""
        input_blocks = tuple(width // BF16X6_PATH_WIDTH for width in self.conv1_input_widths)
        counts: list[int] = []
        for degree in range(1, self.lmax + 1):
            real_tasks = 3 if degree == 1 else 2  # gate, m0, and scalar once
            count = real_tasks * input_blocks[0]
            count += sum(
                3 * (input_blocks[order] // 2) for order in range(1, min(degree, self.mmax) + 1)
            )
            counts.append(count)
        return tuple(counts)

    @property
    def conv2_input_widths(self) -> tuple[int, ...]:
        """Return the conv2 input widths metadata for this kernel contract."""
        return tuple(rows * self.hidden_channels for rows in self.m_row_counts)

    @property
    def conv2_output_widths(self) -> tuple[int, ...]:
        """Return the conv2 output widths metadata for this kernel contract."""
        return tuple(rows * self.sphere_channels for rows in self.m_row_counts)

    @property
    def conv2_gemm_shapes(self) -> tuple[tuple[int, int], ...]:
        """Return the conv2 gemm shapes metadata for this kernel contract."""
        return tuple(zip(self.conv2_input_widths, self.conv2_output_widths, strict=True))

    @property
    def conv2_gaussian_weight_blocks(self) -> int:
        """Optional complex-factorized Conv2 pack size using Gaussian 3M."""
        input_blocks = tuple(width // BF16X6_PATH_WIDTH for width in self.conv2_input_widths)
        output_blocks = tuple(width // BF16X6_PATH_WIDTH for width in self.conv2_output_widths)
        count = input_blocks[0] * output_blocks[0]
        count += sum(
            3 * (inputs // 2) * (outputs // 2)
            for inputs, outputs in zip(input_blocks[1:], output_blocks[1:], strict=True)
        )
        return count

    @property
    def post_reduce_signed_orders(self) -> tuple[tuple[int, ...], ...]:
        """Return the post reduce signed orders metadata for this kernel contract."""
        return tuple(
            tuple(range(-min(degree, self.mmax), min(degree, self.mmax) + 1))
            for degree in range(self.lmax + 1)
        )

    @property
    def post_reduce_contribution_counts(self) -> tuple[int, ...]:
        """Full-real Conv2 input blocks feeding each inverse-Wigner degree."""
        input_blocks = tuple(width // BF16X6_PATH_WIDTH for width in self.conv2_input_widths)
        return tuple(
            sum(input_blocks[abs(order)] for order in orders)
            for orders in self.post_reduce_signed_orders
        )

    @property
    def post_reduce_physical_paths(self) -> int:
        """Return the post reduce physical paths metadata for this kernel contract."""
        return sum(self.post_reduce_contribution_counts)

    @property
    def post_reduce_aggregate_offsets(self) -> tuple[int, ...]:
        """Return the post reduce aggregate offsets metadata for this kernel contract."""
        widths = tuple(
            full_rows * contributions
            for full_rows, contributions in zip(
                self.degree_row_counts,
                self.post_reduce_contribution_counts,
                strict=True,
            )
        )
        return _prefix_offsets(widths)

    @property
    def post_reduce_logical_paths(self) -> int:
        """Return the post reduce logical paths metadata for this kernel contract."""
        return sum(
            full_rows * contributions
            for full_rows, contributions in zip(
                self.degree_row_counts,
                self.post_reduce_contribution_counts,
                strict=True,
            )
        )

    @property
    def dual_radial_w1_input_width(self) -> int:
        """Return the dual radial w1 input width metadata for this kernel contract."""
        return self.edge_input_width

    @property
    def dual_radial_w1_edge_width(self) -> int:
        """Return the dual radial w1 edge width metadata for this kernel contract."""
        return self.hidden_channels

    @property
    def dual_radial_w1_message_width(self) -> int:
        """Return the dual radial w1 message width metadata for this kernel contract."""
        return self.num_layers * self.hidden_channels

    @property
    def dual_radial_w1_output_width(self) -> int:
        """Return the dual radial w1 output width metadata for this kernel contract."""
        return self.dual_radial_w1_edge_width + self.dual_radial_w1_message_width

    @property
    def dual_radial_w1_input_blocks(self) -> int:
        """Return the dual radial w1 input blocks metadata for this kernel contract."""
        return math.ceil(self.dual_radial_w1_input_width / BF16X6_PATH_WIDTH)

    @property
    def dual_radial_w1_output_blocks(self) -> int:
        """Return the dual radial w1 output blocks metadata for this kernel contract."""
        return self.dual_radial_w1_output_width // BF16X6_PATH_WIDTH

    @property
    def dual_radial_w1_packed_weight_blocks(self) -> int:
        """Return the dual radial w1 packed weight blocks metadata for this kernel contract."""
        return self.dual_radial_w1_input_blocks * self.dual_radial_w1_output_blocks

    @property
    def dual_radial_w1_input_tail(self) -> int:
        """Return the dual radial w1 input tail metadata for this kernel contract."""
        return self.dual_radial_w1_input_width % BF16X6_PATH_WIDTH


UMA_S = UMASpec(
    key="uma-s",
    lmax=2,
    mmax=2,
    sphere_channels=128,
    hidden_channels=128,
    edge_channels=128,
    num_distance_basis=32,
    num_layers=4,
)

UMA_M = UMASpec(
    key="uma-m",
    lmax=4,
    mmax=2,
    sphere_channels=128,
    hidden_channels=128,
    edge_channels=128,
    num_distance_basis=128,
    num_layers=10,
)

_REGISTERED_SPECS = (UMA_S, UMA_M)
_SPECS_BY_KEY = {spec.key: spec for spec in _REGISTERED_SPECS}
_SPECS_BY_CACHE_KEY = {spec.cache_key: spec for spec in _REGISTERED_SPECS}
if len(_SPECS_BY_KEY) != len(_REGISTERED_SPECS):
    raise RuntimeError("registered UMA spec keys must be unique")
if len(_SPECS_BY_CACHE_KEY) != len(_REGISTERED_SPECS):
    raise RuntimeError("registered UMA model geometries must be unique")


def get_uma_spec(key: str) -> UMASpec:
    """Return a registered spec by its stable internal key."""
    if type(key) is not str:
        raise TypeError("key must be a str")
    try:
        return _SPECS_BY_KEY[key]
    except KeyError as exc:
        supported = ", ".join(sorted(_SPECS_BY_KEY))
        raise ValueError(f"unsupported UMA spec {key!r}; expected one of: {supported}") from exc


def canonicalize_uma_spec(spec: UMASpec) -> UMASpec:
    """Return the registry-owned instance for an exact registered geometry."""
    if not isinstance(spec, UMASpec):
        raise TypeError("spec must be a UMASpec")
    registered = get_uma_spec(spec.key)
    if registered.cache_key != spec.cache_key:
        raise ValueError(f"spec {spec.key!r} does not match its registered UMA geometry")
    return registered


def get_uma_specs_for_orders(lmax: int, mmax: int) -> tuple[UMASpec, ...]:
    """Return registered model contracts with the requested angular orders."""
    _require_int("lmax", lmax, minimum=1)
    _require_int("mmax", mmax, minimum=0)
    if mmax > lmax:
        raise ValueError("mmax must be <= lmax")
    return tuple(spec for spec in _REGISTERED_SPECS if spec.lmax == lmax and spec.mmax == mmax)


def _resolve_unique_spec(
    matches: tuple[UMASpec, ...],
    *,
    description: str,
) -> UMASpec:
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise ValueError(f"unsupported UMA {description}")
    keys = tuple(spec.key for spec in matches)
    raise ValueError(f"ambiguous UMA {description}; matched registered specs {keys}")


def resolve_compact_wigner_spec(compact_width: int) -> UMASpec:
    """Resolve the model contract owning one compact Wigner width."""
    _require_int("compact_width", compact_width, minimum=1)
    return _resolve_unique_spec(
        tuple(spec for spec in _REGISTERED_SPECS if spec.compact_wigner_width == compact_width),
        description=f"compact Wigner width {compact_width}",
    )


def resolve_edge_degree_uma_spec(
    *,
    full_rows: int,
    sphere_channels: int,
    m0_num_coefficients: int,
    radial_width: int,
    compact_wigner_width: int,
    rescale_factor: float,
) -> UMASpec:
    """Resolve the registered contract for an edge-degree runtime boundary."""
    return _resolve_unique_spec(
        tuple(
            spec
            for spec in _REGISTERED_SPECS
            if spec.full_rows == full_rows
            and spec.sphere_channels == sphere_channels
            and spec.m_degree_counts[0] == m0_num_coefficients
            and spec.edge_degree_radial_width == radial_width
            and spec.compact_wigner_width == compact_wigner_width
            and spec.edge_degree_rescale == rescale_factor
        ),
        description=(
            "edge-degree geometry "
            f"(rows={full_rows}, channels={sphere_channels}, "
            f"m0={m0_num_coefficients}, radial={radial_width}, "
            f"wigner={compact_wigner_width}, scale={rescale_factor})"
        ),
    )


def resolve_wigner_conv1_uma_spec(
    *,
    full_rows: int,
    sphere_channels: int,
    compact_wigner_width: int,
    radial_width: int,
) -> UMASpec:
    """Resolve the registered contract for a Wigner-to-Conv1 boundary."""
    return _resolve_unique_spec(
        tuple(
            spec
            for spec in _REGISTERED_SPECS
            if spec.full_rows == full_rows
            and spec.sphere_channels == sphere_channels
            and spec.compact_wigner_width == compact_wigner_width
            and spec.conv1_radial_width == radial_width
        ),
        description=(
            "Wigner Conv1 geometry "
            f"(rows={full_rows}, channels={sphere_channels}, "
            f"wigner={compact_wigner_width}, radial={radial_width})"
        ),
    )


def resolve_uma_spec(
    *,
    lmax: int,
    mmax: int,
    sphere_channels: int,
    hidden_channels: int,
    edge_channels: int,
    num_distance_basis: int,
    num_layers: int,
    edge_degree_rescale: float = 5.0,
) -> UMASpec:
    """Resolve an exact supported model contract without depending on model IDs."""
    candidate = UMASpec(
        key="candidate",
        lmax=lmax,
        mmax=mmax,
        sphere_channels=sphere_channels,
        hidden_channels=hidden_channels,
        edge_channels=edge_channels,
        num_distance_basis=num_distance_basis,
        num_layers=num_layers,
        edge_degree_rescale=edge_degree_rescale,
    )
    try:
        return _SPECS_BY_CACHE_KEY[candidate.cache_key]
    except KeyError as exc:
        raise ValueError(
            "unsupported UMA kernel geometry: "
            f"{candidate.cache_key}; supported keys are "
            f"{tuple(spec.key for spec in _REGISTERED_SPECS)}"
        ) from exc


__all__ = [
    "BF16X6_PATH_WIDTH",
    "UMA_M",
    "UMA_S",
    "UMASpec",
    "canonicalize_uma_spec",
    "get_uma_spec",
    "get_uma_specs_for_orders",
    "resolve_compact_wigner_spec",
    "resolve_edge_degree_uma_spec",
    "resolve_uma_spec",
    "resolve_wigner_conv1_uma_spec",
]
