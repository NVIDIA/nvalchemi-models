# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Static algebra for canonical MACE FastF32 tensor-product descriptors.

The backend deliberately reuses the production MACE scalar-path contract.
It derives only a compile-time ordering of those paths; it never prepares or
binds a topology table.  Every launch consumes the current directed-edge COO
arrays directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

from nvalchemi_models.models.mace._kernels.reciprocal_pairs.pair_vjp.specs import (
    DESCRIPTOR_SPECS,
    LAYER_SPECS,
    UniformPath,
    UniformPathSpec,
    descriptor_spec,
)

# Legacy constants retained for the existing C128 call sites.  Device code uses
# the descriptor-owned values below, so C96 and C128 share one implementation.
CHANNELS = 128
THREADS = 32
CHANNELS_PER_LANE = CHANNELS // THREADS
INTERACTIONS = (0, 1)
SCHEDULE = "one_warp_per_directed_edge_four_channels_per_lane"
FORWARD_THREADS = CHANNELS
FORWARD_SCHEDULE = "receiver_owned_two_output_bands_128_threads"


@dataclass(frozen=True, slots=True)
class WeightRun:
    """One descriptor-order run whose paths share one radial segment.

    ``output_slots`` maps each path back to ``outputs`` so the device kernel
    computes a repeated ``weight * grad_output`` product only once.
    """

    weight: int
    outputs: tuple[int, ...]
    paths: tuple[UniformPath, ...]
    output_slots: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class EdgeOwnedVJPSpec:
    """Compile-time descriptor algebra; no atom or edge count is captured."""

    descriptor: str
    algebra: str
    layer: int
    channels: int
    threads: int
    channel_groups: int
    weight_segments: int
    node_segments: int
    edge_segments: int
    output_segments: int
    paths: tuple[UniformPath, ...]
    weight_runs: tuple[WeightRun, ...]

    @property
    def weight_width(self) -> int:
        """Return the flattened reciprocal-pair weight width."""
        return self.weight_segments * self.channels

    @property
    def node_width(self) -> int:
        """Return the flattened node-feature width."""
        return self.node_segments * self.channels

    @property
    def edge_width(self) -> int:
        """Return the spherical-harmonic edge width."""
        return self.edge_segments

    @property
    def output_width(self) -> int:
        """Return the flattened output-adjoint width."""
        return self.output_segments * self.channels

    @property
    def path_count(self) -> int:
        """Return the number of scalar descriptor paths."""
        return len(self.paths)

    @property
    def product_count(self) -> int:
        """Return the number of cached weight-adjoint products."""
        return sum(len(run.outputs) for run in self.weight_runs)

    @property
    def maximum_products_per_run(self) -> int:
        """Return the largest reusable weight-adjoint product set."""
        return max(len(run.outputs) for run in self.weight_runs)


@dataclass(frozen=True, slots=True)
class ProductGroup:
    """Descriptor paths sharing one channel-wise ``weight * node`` product."""

    weight: int
    node: int
    paths: tuple[UniformPath, ...]


@dataclass(frozen=True, slots=True)
class PathBand:
    """One disjoint output band owned by a receiver CTA."""

    index: int
    output_start: int
    output_stop: int
    weight_start: int
    weight_stop: int
    paths: tuple[UniformPath, ...]
    product_groups: tuple[ProductGroup, ...]

    @property
    def path_count(self) -> int:
        """Return the descriptor paths evaluated by this band."""
        return len(self.paths)

    @property
    def product_count(self) -> int:
        """Return the unique channel-wise products evaluated by this band."""
        return len(self.product_groups)


@dataclass(frozen=True, slots=True)
class InteractionForwardSpec:
    """Compile-time receiver-owned forward algebra; contains no topology state."""

    descriptor: str
    algebra: str
    layer: int
    channels: int
    threads: int
    weight_segments: int
    node_segments: int
    edge_segments: int
    output_segments: int
    paths: tuple[UniformPath, ...]
    bands: tuple[PathBand, ...]

    @property
    def weight_width(self) -> int:
        """Return the flattened pair-weight width."""
        return self.weight_segments * self.channels

    @property
    def node_width(self) -> int:
        """Return the flattened node-feature width."""
        return self.node_segments * self.channels

    @property
    def edge_width(self) -> int:
        """Return the spherical-harmonic edge width."""
        return self.edge_segments

    @property
    def output_width(self) -> int:
        """Return the flattened receiver-output width."""
        return self.output_segments * self.channels

    @property
    def path_count(self) -> int:
        """Return the scalar descriptor path count."""
        return len(self.paths)

    @property
    def product_count(self) -> int:
        """Return the unique channel-wise product count across all bands."""
        return sum(band.product_count for band in self.bands)


def _validate_layer(layer: int) -> int:
    """Return a supported MACE interaction index without accepting booleans."""
    if isinstance(layer, bool) or not isinstance(layer, int) or layer not in INTERACTIONS:
        raise ValueError("layer must be 0 or 1")
    return layer


def _validate_locked_descriptor(spec: UniformPathSpec) -> None:
    """Reject a caller-provided approximation of a canonical descriptor."""
    if not isinstance(spec, UniformPathSpec):
        raise TypeError("spec must be a UniformPathSpec")
    locked = descriptor_spec(spec.descriptor, spec.channels)
    if spec != locked:
        raise ValueError(f"the backend accepts only canonical descriptor {spec.descriptor}")
    if spec.channels not in (96, 128) or spec.channels % THREADS:
        raise RuntimeError(f"descriptor {spec.descriptor} has an unsupported channel schedule")


@cache
def _derive_descriptor_vjp_spec(spec: UniformPathSpec) -> EdgeOwnedVJPSpec:
    """Derive reusable weight runs from one canonical descriptor.

    The descriptor already stores paths in weight-major runs.  Keeping that
    exact order is important for both arithmetic reproducibility and the
    intended register-reuse schedule.
    """
    _validate_locked_descriptor(spec)

    runs: list[WeightRun] = []
    begin = 0
    while begin < len(spec.paths):
        weight = spec.paths[begin].weight
        end = begin + 1
        while end < len(spec.paths) and spec.paths[end].weight == weight:
            end += 1
        paths = spec.paths[begin:end]
        outputs = tuple(dict.fromkeys(path.output for path in paths))
        output_to_slot = {output: slot for slot, output in enumerate(outputs)}
        runs.append(
            WeightRun(
                weight=weight,
                outputs=outputs,
                paths=paths,
                output_slots=tuple(output_to_slot[path.output] for path in paths),
            )
        )
        begin = end

    flattened = tuple(path for run in runs for path in run.paths)
    weights = tuple(run.weight for run in runs)
    if flattened != spec.paths:
        raise RuntimeError("weight-run derivation changed descriptor path order")
    if len(runs) != spec.weight_segments or set(weights) != set(range(spec.weight_segments)):
        raise RuntimeError("weight runs must cover every radial segment exactly once")
    if any(not run.outputs for run in runs):
        raise RuntimeError("every radial segment must own at least one output product")
    if sum(len(run.outputs) for run in runs) != spec.output_segments:
        raise RuntimeError("weight-run products must cover every output segment exactly once")
    if any(
        run.outputs[slot] != path.output
        for run in runs
        for path, slot in zip(run.paths, run.output_slots, strict=True)
    ):
        raise RuntimeError("a weight-run output slot does not map to its path")

    return EdgeOwnedVJPSpec(
        descriptor=spec.descriptor,
        algebra=spec.algebra.identity,
        layer=spec.layer,
        channels=spec.channels,
        threads=THREADS,
        channel_groups=spec.channels // THREADS,
        weight_segments=spec.weight_segments,
        node_segments=spec.node_segments,
        edge_segments=spec.edge_segments,
        output_segments=spec.output_segments,
        paths=spec.paths,
        weight_runs=tuple(runs),
    )


def derive_interaction_vjp_spec(
    layer: int,
    spec: UniformPathSpec | None = None,
) -> EdgeOwnedVJPSpec:
    """Return cached edge-owned VJP algebra after validating ``layer``."""
    layer = _validate_layer(layer)
    if spec is None:
        spec = LAYER_SPECS[layer]
    if spec != LAYER_SPECS[layer]:
        raise ValueError(f"the backend accepts only production interaction {layer}")
    return _derive_descriptor_vjp_spec(spec)


def vjp_spec_for_descriptor(descriptor: str, channels: int) -> EdgeOwnedVJPSpec:
    """Return cached VJP algebra keyed by descriptor identity and channels."""
    return _derive_descriptor_vjp_spec(descriptor_spec(descriptor, channels))


def _group_forward_products(paths: tuple[UniformPath, ...]) -> tuple[ProductGroup, ...]:
    grouped: dict[tuple[int, int], list[UniformPath]] = {}
    for path in paths:
        grouped.setdefault((path.weight, path.node), []).append(path)
    groups = tuple(
        ProductGroup(weight=weight, node=node, paths=tuple(grouped_paths))
        for (weight, node), grouped_paths in grouped.items()
    )
    if tuple(path for group in groups for path in group.paths) != paths:
        raise RuntimeError("forward product grouping changed descriptor path order")
    return groups


def _forward_components(
    spec: UniformPathSpec,
) -> tuple[tuple[int, int, int, tuple[UniformPath, ...]], ...]:
    """Return disjoint contiguous output components, one per weight segment."""
    by_weight: dict[int, list[UniformPath]] = {weight: [] for weight in range(spec.weight_segments)}
    output_owner: dict[int, int] = {}
    for path in spec.paths:
        by_weight[path.weight].append(path)
        previous = output_owner.setdefault(path.output, path.weight)
        if previous != path.weight:
            raise RuntimeError("one output segment is shared by multiple weight segments")

    components: list[tuple[int, int, int, tuple[UniformPath, ...]]] = []
    for weight, paths_list in by_weight.items():
        paths = tuple(paths_list)
        if not paths:
            raise RuntimeError(f"one {spec.descriptor} weight segment owns no paths")
        outputs = sorted({path.output for path in paths})
        if outputs != list(range(outputs[0], outputs[-1] + 1)):
            raise RuntimeError("one weight segment owns non-contiguous outputs")
        components.append((outputs[0], outputs[-1] + 1, weight, paths))
    components.sort(key=lambda component: component[0])
    if [start for start, _, _, _ in components] != [
        0,
        *[stop for _, stop, _, _ in components[:-1]],
    ] or components[-1][1] != spec.output_segments:
        raise RuntimeError(f"weight components do not partition {spec.descriptor} outputs")
    return tuple(components)


def _make_forward_band(
    index: int,
    components: tuple[tuple[int, int, int, tuple[UniformPath, ...]], ...],
    spec: UniformPathSpec,
) -> PathBand:
    output_start = components[0][0]
    output_stop = components[-1][1]
    weights = sorted(component[2] for component in components)
    if weights != list(range(weights[0], weights[-1] + 1)):
        raise RuntimeError("one forward band requires a non-contiguous weight range")
    paths = tuple(path for path in spec.paths if output_start <= path.output < output_stop)
    if len(paths) != sum(len(component[3]) for component in components):
        raise RuntimeError("forward band derivation lost descriptor paths")
    return PathBand(
        index=index,
        output_start=output_start,
        output_stop=output_stop,
        weight_start=weights[0],
        weight_stop=weights[-1] + 1,
        paths=paths,
        product_groups=_group_forward_products(paths),
    )


@cache
def _derive_descriptor_forward_spec(spec: UniformPathSpec) -> InteractionForwardSpec:
    """Derive the validated receiver-owned schedule for one descriptor."""
    _validate_locked_descriptor(spec)
    components = _forward_components(spec)

    def split_score(cut: int) -> tuple[int, int, int]:
        left_paths = sum(len(component[3]) for component in components[:cut])
        left_outputs = components[cut - 1][1]
        return (
            abs(len(spec.paths) - 2 * left_paths),
            abs(spec.output_segments - 2 * left_outputs),
            cut,
        )

    if spec.algebra.identity == "simple_l3":
        bands = (_make_forward_band(0, components, spec),)
        expected = ((0, 16, 0, 4, 16, 4),)
    elif spec.algebra.identity == "mixed_l3":
        cut = min(range(1, len(components)), key=split_score)
        bands = (
            _make_forward_band(0, components[:cut], spec),
            _make_forward_band(1, components[cut:], spec),
        )
        expected = ((0, 21, 0, 7, 37, 15), (21, 40, 7, 10, 49, 7))
    else:  # pragma: no cover - canonical catalog is validated above
        raise RuntimeError(f"unsupported tensor-product algebra {spec.algebra.identity}")
    actual = tuple(
        (
            band.output_start,
            band.output_stop,
            band.weight_start,
            band.weight_stop,
            band.path_count,
            band.product_count,
        )
        for band in bands
    )
    if actual != expected:
        raise RuntimeError(f"{spec.descriptor} forward-band contract changed: {actual}")
    return InteractionForwardSpec(
        descriptor=spec.descriptor,
        algebra=spec.algebra.identity,
        layer=spec.layer,
        channels=spec.channels,
        threads=spec.channels,
        weight_segments=spec.weight_segments,
        node_segments=spec.node_segments,
        edge_segments=spec.edge_segments,
        output_segments=spec.output_segments,
        paths=spec.paths,
        bands=bands,
    )


def derive_interaction_forward_spec(
    layer: int,
    spec: UniformPathSpec | None = None,
) -> InteractionForwardSpec:
    """Return cached receiver-owned forward algebra after validating ``layer``."""
    layer = _validate_layer(layer)
    if spec is None:
        spec = LAYER_SPECS[layer]
    if spec != LAYER_SPECS[layer]:
        raise ValueError(f"the backend accepts only production interaction {layer}")
    return _derive_descriptor_forward_spec(spec)


def forward_spec_for_descriptor(descriptor: str, channels: int) -> InteractionForwardSpec:
    """Return cached forward algebra keyed by descriptor identity and channels."""
    return _derive_descriptor_forward_spec(descriptor_spec(descriptor, channels))


# Materialize both immutable checkpoint algebras once at module import.  The
# hot custom-op paths consume these objects directly; they never rebuild
# Python tuples or dictionaries while the GPU waits for its next launch.
INTERACTION0_VJP_SPEC = derive_interaction_vjp_spec(0)
INTERACTION1_VJP_SPEC = derive_interaction_vjp_spec(1)
INTERACTION_VJP_SPECS = (INTERACTION0_VJP_SPEC, INTERACTION1_VJP_SPEC)
INTERACTION0_FORWARD_SPEC = derive_interaction_forward_spec(0)
INTERACTION1_FORWARD_SPEC = derive_interaction_forward_spec(1)
INTERACTION_FORWARD_SPECS = (INTERACTION0_FORWARD_SPEC, INTERACTION1_FORWARD_SPEC)
DESCRIPTOR_VJP_SPECS = {
    descriptor: vjp_spec_for_descriptor(descriptor, spec.channels)
    for descriptor, spec in DESCRIPTOR_SPECS.items()
}
DESCRIPTOR_FORWARD_SPECS = {
    descriptor: forward_spec_for_descriptor(descriptor, spec.channels)
    for descriptor, spec in DESCRIPTOR_SPECS.items()
}


def vjp_spec_for_layer(layer: int) -> EdgeOwnedVJPSpec:
    """Return the canonical immutable VJP spec for ``layer``."""
    return INTERACTION_VJP_SPECS[_validate_layer(layer)]


def forward_spec_for_layer(layer: int) -> InteractionForwardSpec:
    """Return the canonical immutable forward spec for ``layer``."""
    return INTERACTION_FORWARD_SPECS[_validate_layer(layer)]


__all__ = (
    "CHANNELS",
    "CHANNELS_PER_LANE",
    "DESCRIPTOR_FORWARD_SPECS",
    "DESCRIPTOR_VJP_SPECS",
    "FORWARD_SCHEDULE",
    "FORWARD_THREADS",
    "INTERACTIONS",
    "INTERACTION0_FORWARD_SPEC",
    "INTERACTION0_VJP_SPEC",
    "INTERACTION1_FORWARD_SPEC",
    "INTERACTION1_VJP_SPEC",
    "INTERACTION_FORWARD_SPECS",
    "INTERACTION_VJP_SPECS",
    "SCHEDULE",
    "THREADS",
    "EdgeOwnedVJPSpec",
    "InteractionForwardSpec",
    "PathBand",
    "ProductGroup",
    "WeightRun",
    "derive_interaction_forward_spec",
    "derive_interaction_vjp_spec",
    "forward_spec_for_layer",
    "forward_spec_for_descriptor",
    "vjp_spec_for_layer",
    "vjp_spec_for_descriptor",
)
