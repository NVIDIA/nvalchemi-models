# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Frozen UMA plans and predictor-local routes, with call-local graph schedules."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field

import torch
from torch.nn import functional as F

from nvalchemi_models._kernels.fastf32.validation import (
    is_compiler_visible_tracing as _is_compiler_visible_tracing,
)
from nvalchemi_models.nn._radial.basis import ShiftedGaussianBasis

from .composition import _unique_coefficients, canonical_banks, system_signature
from .radial_tangent import (
    DistanceAdjoint,
    gaussian_tangent,
    has_global_module_hooks,
    tail_pair,
    uses_stock_module_call,
)


def _tail(radial, hidden):
    """Run the middle radial layers, including the standard Torch FP32 FC2."""
    for index in range(1, len(radial) - 1):
        hidden = radial[index](hidden)
    return hidden


def _row_scale(values):
    """Compiler-visible metadata from the radial activation producer."""
    amax = values.detach().abs().amax(dim=-1)
    exponent = (amax.view(torch.int32) >> 23) & 255
    shift = (140 - exponent).clamp(-100, 100)
    scale = ((shift + 127) << 23).view(torch.float32)
    scale = torch.where(amax == 0, 256.0, scale)
    return torch.where(exponent == 255, 1.0, scale)


@dataclass(frozen=True)
class _FP32Linear:
    """A frozen checkpoint linear or task-row view used by the energy head."""

    weight: torch.Tensor
    bias: torch.Tensor | None
    guards: tuple = field(init=False, repr=False)

    def __post_init__(self):
        from nvalchemi_models.models.uma._kernels._prepared import (
            TensorGuard as _TensorGuard,
        )

        tensors = (("weight", self.weight),) + (() if self.bias is None else (("bias", self.bias),))
        object.__setattr__(
            self,
            "guards",
            tuple(
                _TensorGuard.capture(f"UMA FP32 head {name}", tensor) for name, tensor in tensors
            ),
        )

    def __call__(self, values):
        if values.dtype != torch.float32 or torch.is_autocast_enabled(values.device.type):
            raise ValueError("UMA FP32 heads require FP32 inputs with autocast disabled")
        return F.linear(values, self.weight, self.bias)


def _prepare_routes(backbone, coefficients, spec):
    from nvalchemi_models.models.uma._kernels.conv1 import prepare_uma_conv1
    from nvalchemi_models.models.uma._kernels.post_reduce import prepare_uma_post_reduce_conv2

    pairs = []
    for block in backbone.blocks:
        first, second = block.edge_wise.so2_conv_1, block.edge_wise.so2_conv_2
        conv1 = prepare_uma_conv1(
            canonical_banks(first, coefficients),
            first.fc_m0.bias,
            spec=spec,
            retain_source_guards=True,
        )
        conv2 = prepare_uma_post_reduce_conv2(
            canonical_banks(second, coefficients),
            bias=second.fc_m0.bias,
            spec=spec,
            retain_source_guards=True,
        )
        pairs.append((conv1, conv2))
    return tuple(pairs)


class NativeFastF32:
    """Numerical plan records owned by registered captured execution modules.

    Construction prepares static weights only. Each predictor receives a private
    copy of this container and binds its own routes before numerical execution.
    No geometry, reciprocal edges, receiver CSR, or edge schedule survives a call.
    """

    def __init__(self, model, spec, options):
        from nvalchemi_models._kernels.fastf32.linear import prepare_dense_linear
        from nvalchemi_models.models.uma._kernels._registry import get_backend
        from nvalchemi_models.models.uma._kernels.dispatch import (
            supports_radial_element_partials,
        )
        from nvalchemi_models.models.uma._kernels.dual_radial_w1 import prepare_uma_dual_radial_w1
        from nvalchemi_models.models.uma._kernels.radial_wigner import PreparedRadialWigner

        self.spec = spec
        self.validate_inputs = model.validate_inputs
        backend = get_backend(model.device)
        self.row_scaling = spec.key == "uma-s" and backend.name == "sm90"
        self.edge_tile_rows = backend.conv1_route_tile_rows
        self.signature = None
        self.pairs = None
        self.head = None
        self.reference_counts = None
        self.reference_charge = None
        self.reference_spin = None
        self.reference_task = None
        self.route_ids = None
        edge_radial = model.backbone.edge_degree_embedding.rad_func
        radials = tuple(block.edge_wise.so2_conv_1.rad_func for block in model.backbone.blocks)
        edge_first = edge_radial[0]
        message_weight = torch.cat(tuple(radial[0].weight for radial in radials), 0).mT.contiguous()
        message_bias = torch.cat(tuple(radial[0].bias for radial in radials), 0).contiguous()
        self.stem = prepare_uma_dual_radial_w1(
            edge_first.weight.mT, edge_first.bias, message_weight, message_bias, spec=spec
        )
        self.element_partials = None
        if supports_radial_element_partials(backend, spec):
            from nvalchemi_models.models.uma._kernels.radial_element_partials import (
                PreparedElementPartials,
            )

            self.element_partials = PreparedElementPartials(
                self.stem,
                model.backbone.source_embedding.weight,
                model.backbone.target_embedding.weight,
            )
        basis = model.backbone.distance_expansion
        self.radial_input_weight = (
            torch.cat(
                tuple(
                    radial[0].weight.detach()[:, : spec.num_distance_basis]
                    for radial in (edge_radial, *radials)
                )
            )
            if self.element_partials is not None and type(basis) is ShiftedGaussianBasis
            else None
        )
        self.edge_final = prepare_dense_linear(
            edge_radial[-1].weight.mT, bias=edge_radial[-1].bias, block_k=32, backward_block_k=32
        )
        if self.row_scaling:
            self.radial_final = ()
            self.radial_wigner = tuple(
                PreparedRadialWigner.from_fp32_weight(radial[-1].weight, radial[-1].bias)
                for radial in radials
            )
        else:
            self.radial_final = tuple(
                prepare_dense_linear(radial[-1].weight.mT, bias=radial[-1].bias, **options)
                for radial in radials
            )
            self.radial_wigner = (
                tuple(PreparedRadialWigner.from_grouped_plan(plan) for plan in self.radial_final)
                if spec.key == "uma-s"
                else None
            )
        # A merged checkpoint already owns its exact dense route and head.
        if model.is_merged:
            self.pairs = _prepare_routes(model.backbone, None, spec)
            self.head = self._prepare_head(model, None)

    def _prepare_head(self, model, task):
        if torch.get_float32_matmul_precision() != "highest":
            raise ValueError("UMA FP32 heads require highest float32 matmul precision")

        readout = model.energy_readout
        slot = None if readout.dense else int(model._public_to_readout[int(task)])
        plans = []
        for index in (0, 2):
            linear = readout.energy_block[index]
            weight = linear.weight if slot is None else linear.weight[slot]
            bias = linear.bias
            if (
                weight.dtype != torch.float32
                or weight.requires_grad
                or (bias is not None and (bias.dtype != torch.float32 or bias.requires_grad))
            ):
                raise ValueError("UMA FP32 heads require frozen FP32 weights and bias")
            plans.append(_FP32Linear(weight, bias))
        return tuple(plans)

    def for_new_batch(self, model):
        """Stage new routing while sharing immutable geometry-independent packs."""
        replacement = copy(self)
        replacement.signature = None
        replacement.reference_counts = None
        replacement.reference_charge = None
        replacement.reference_spin = None
        replacement.reference_task = None
        replacement.route_ids = None
        if not model.is_merged:
            replacement.pairs = None
            replacement.head = None
        return replacement

    @torch.no_grad()
    def bind(self, model, z, batch, ptr, charge, spin, task):
        """Prepare exact system route banks once; later calls use device checks."""
        if _is_compiler_visible_tracing():
            if self.pairs is None:
                raise RuntimeError(
                    "UMA FastF32 requires an eager call or make_predictor example "
                    "before compilation"
                )
            return
        if self.signature is not None:
            self.check_call(z, batch, ptr, charge, spin, task)
            return
        signature = system_signature(z, ptr, charge, spin, task, batch=batch)
        if self.pairs is None:
            system = model.backbone.system_embedding(charge, spin, task)
            coefficients = model.backbone.routing_coefficients(z, batch, ptr, system)
            coefficients, route_ids = _unique_coefficients(coefficients)
            pairs = _prepare_routes(model.backbone, coefficients, self.spec)
            head = self._prepare_head(model, task)
        else:
            pairs, head = self.pairs, self.head
            route_ids = torch.zeros(len(signature), dtype=torch.int32, device=z.device)
        counts = torch.zeros(
            (len(signature), model.config.element_table_size), dtype=torch.long, device=z.device
        )
        for graph, (composition, _, _, _) in enumerate(signature):
            for element, count in composition:
                counts[graph, element] = count
        # Publish only after every route and head plan has successfully prepared.
        self.pairs, self.head = pairs, head
        self.reference_counts = counts
        self.reference_charge = charge.detach().clone()
        self.reference_spin = spin.detach().clone()
        self.reference_task = task.detach().clone()
        self.route_ids = route_ids
        self.signature = signature

    def check_call(self, z, batch, ptr, charge, spin, task):
        """Check fixed routing identity without synchronizing metadata to host."""
        if self.signature is None:
            raise RuntimeError("UMA FastF32 must bind an eager example before compiled execution")
        torch._check(
            ptr.shape[0] == len(self.signature) + 1,
            lambda: "UMA FastF32 bound system count changed; load a fresh model",
        )
        if not self.validate_inputs:
            return
        reference = self.reference_counts
        counts = (
            torch.zeros_like(reference)
            .flatten()
            .scatter_add(
                0,
                batch * reference.shape[1] + z.to(torch.long),
                torch.ones_like(z, dtype=torch.long),
            )
            .reshape(reference.shape)
        )
        sizes = (ptr[1:] - ptr[:-1]).to(torch.long)
        torch._assert_async(
            torch.all(counts * reference.sum(1, keepdim=True) == reference * sizes[:, None]),
            "UMA FastF32 bound composition changed",
        )
        torch._assert_async(
            torch.all(charge == self.reference_charge), "UMA FastF32 bound charge changed"
        )
        torch._assert_async(
            torch.all(spin == self.reference_spin), "UMA FastF32 bound spin changed"
        )
        torch._assert_async(task == self.reference_task, "UMA FastF32 bound task changed")
        expected_batch = torch.searchsorted(
            ptr[1:].contiguous(),
            torch.arange(z.shape[0], device=z.device, dtype=torch.int32),
            right=True,
            out_int32=True,
        )
        torch._assert_async(
            torch.all(batch == expected_batch),
            "UMA FastF32 nodes must match contiguous system boundaries",
        )

    def prepare_call(
        self, backbone, distance, source_ids, target_ids, wigner, inverse, edges, ptr, nodes
    ):
        """Create radial activations and CSR around the current compact rotations."""
        from nvalchemi_models._kernels.fastf32.linear.route_schedule import (
            build_route_row_schedule_device,
        )

        torch._check(
            edges.shape[1] + 127 < (1 << 31),
            lambda: "UMA FastF32 edge count exceeds the int32 index range",
        )
        torch._check(
            nodes < (1 << 31),
            lambda: "UMA FastF32 node count exceeds the int32 index range",
        )
        targets = edges[1].contiguous()
        # Searchsorted uses a shape-derived node count, never ptr[-1].item().
        target_ptr = torch.searchsorted(
            targets,
            torch.arange(nodes + 1, device=edges.device, dtype=torch.int32),
            out_int32=True,
        ).contiguous()
        edge_rows = node_rows = None
        if self.pairs[0][0].route_count > 1 and edges.shape[1] > 0:
            edge_ptr = target_ptr.index_select(0, ptr)
            edge_rows = build_route_row_schedule_device(
                edge_ptr,
                self.route_ids,
                rows=edges.shape[1],
                row_capacity=edges.shape[1],
                route_count=self.pairs[0][0].route_count,
                tile_rows=self.edge_tile_rows,
            )
            node_rows = build_route_row_schedule_device(
                ptr,
                self.route_ids,
                rows=nodes,
                row_capacity=nodes,
                route_count=self.pairs[0][0].route_count,
            )
        if edges.shape[1] == 0:
            # The backbone evaluates its basis even when there are no radial rows.
            backbone.distance_expansion(distance)
            return NativeCall(
                self, backbone, edges, target_ptr, wigner, inverse, None, (), edge_rows, node_rows
            )
        edge_hidden, *radial = self._radial_activations(backbone, distance, source_ids, target_ids)
        radial_scales = tuple(_row_scale(value) for value in radial) if self.row_scaling else ()
        return NativeCall(
            self,
            backbone,
            edges,
            target_ptr,
            wigner,
            inverse,
            self.edge_final(edge_hidden),
            tuple(radial),
            edge_rows,
            node_rows,
            radial_scales,
        )

    def _radial_activations(self, backbone, distance, source_ids, target_ids):
        """Use the native W1 primal, with a distance tangent for first input adjoints."""
        basis = backbone.distance_expansion
        edge_radial = backbone.edge_degree_embedding.rad_func
        radials = tuple(block.edge_wise.so2_conv_1.rad_func for block in backbone.blocks)
        branches = (edge_radial, *radials)
        radial_input_weight = self.radial_input_weight
        hidden_channels = self.spec.hidden_channels
        use_tangent = (
            radial_input_weight is not None
            and distance.is_cuda
            and torch.is_grad_enabled()
            and distance.requires_grad
            # The analytic tangent differentiates stock, independent edge rows.
            and not has_global_module_hooks()
            and uses_stock_module_call(basis)
            and all(
                radial[1].normalized_shape == radial[4].normalized_shape == (hidden_channels,)
                and all(uses_stock_module_call(radial[index]) for index in range(1, 6))
                for radial in branches
            )
        )
        rbf = basis(distance.detach() if use_tangent else distance)
        if self.element_partials is None:
            edge_features = torch.cat(
                (rbf, backbone.source_embedding(source_ids), backbone.target_embedding(target_ids)),
                dim=1,
            )
            edge_hidden, all_hidden = self.stem(edge_features)
        else:
            edge_hidden, all_hidden = self.element_partials(
                rbf.contiguous(),
                source_ids.contiguous(),
                target_ids.contiguous(),
                plan=self.stem,
                source_parameter=backbone.source_embedding.weight,
                target_parameter=backbone.target_embedding.weight,
            )
        message_hidden = all_hidden.split(hidden_channels, 1)
        if not use_tangent:
            messages = tuple(
                _tail(radial, value) for radial, value in zip(radials, message_hidden, strict=True)
            )
            return (_tail(edge_radial, edge_hidden), *messages)

        rbf_tangent = gaussian_tangent(distance.detach(), rbf, basis.centers, basis.width)
        stem_tangents = F.linear(rbf_tangent, radial_input_weight).split(hidden_channels, 1)
        hidden = (edge_hidden, *message_hidden)
        values, tangents = zip(
            *(
                tail_pair(radial, value, tangent)
                for radial, value, tangent in zip(branches, hidden, stem_tangents, strict=True)
            ),
            strict=True,
        )
        return DistanceAdjoint.apply(distance, *values, *tangents)

    def readout(self, readout, values, slot):
        """Evaluate the prepared readout with standard Torch FP32 linears."""
        if self.head is None:
            raise RuntimeError("UMA FastF32 head has not been bound")
        # The scalar slice of [nodes, harmonics, channels] has a strided row gap.
        values = values.contiguous()
        for plan in self.head:
            values = F.silu(plan(values))
        final = readout.energy_block[4]
        weight = (
            final.weight
            if readout.dense
            else final.weight.index_select(0, slot.to(torch.long).reshape(1)).squeeze(0)
        )
        return F.linear(values, weight, final.bias).squeeze(-1)


@dataclass(frozen=True)
class NativeCall:
    """Call-local graph tensors shared by every native spectral block."""

    backend: NativeFastF32
    backbone: object
    edges: torch.Tensor
    target_ptr: torch.Tensor
    wigner: torch.Tensor
    inverse: torch.Tensor
    edge_output: object
    radial: tuple
    edge_rows: object
    node_rows: object
    radial_scales: tuple = ()

    def edge_degree(self, values):
        """Run the segmented matched edge-degree forward/adjoint pair."""
        from nvalchemi_models.models.uma._kernels.edge_degree import edge_degree_segmented_op

        if self.edges.shape[1] == 0:
            return values
        return edge_degree_segmented_op(
            values,
            self.edge_output,
            self.inverse,
            self.target_ptr,
            self.edges[1].contiguous(),
            self.backend.spec.key,
        )

    def edgewise(self, index, values):
        """Run matched radial/Wigner, Conv1+gate and post-reduced Conv2 paths."""
        from nvalchemi_models.models.uma._kernels.wigner_conv1 import uma_wigner_conv1

        if self.edges.shape[1] == 0:
            return values * 0.0
        backend = self.backend
        row_scale = None
        if backend.radial_wigner is not None:
            packed = backend.radial_wigner[index](
                self.radial[index],
                values,
                self.edges,
                self.wigner,
                source_row_scale=self.radial_scales[index] if self.radial_scales else None,
            )
            if self.radial_scales:
                *packed, row_scale = packed
        else:
            radial = backend.radial_final[index](self.radial[index])
            packed = uma_wigner_conv1(values, self.edges, self.wigner, radial, spec=backend.spec)
        first, second = backend.pairs[index]
        return second.run_boundary(
            first,
            *packed,
            self.inverse,
            self.target_ptr,
            edge_tiles=self.edge_rows,
            node_tiles=self.node_rows,
            row_scale=row_scale,
        )
