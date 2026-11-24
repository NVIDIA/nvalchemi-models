# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private cuEquivariance operation construction and execution helpers.

This module adapts cuEquivariance primitives to the native irreps interface and
adds the following implementation machinery:

- private factories that build cuEquivariance modules from
  :class:`~nvalchemi_models.nn._o3.irreps.Irreps`;
- :class:`EdgeTensorProductConvolution` and :class:`BucketedSegmentedPolynomial` --
  the message-passing convolution and a bucketing wrapper that pads the node
  (``num_atoms``) dimension to a fixed granularity, so cuEquivariance does not
  recompile its kernels for every distinct ``num_atoms``.
- :class:`ReshapeIrreps` -- native layout conversion for symmetric contractions.

Runtime design
--------------
The cuEquivariance ops use a consistent native runtime design:

- Convolution op: :class:`EdgeTensorProductConvolution` builds
  the message passing as a raw ``cuet.SegmentedPolynomial`` over a
  ``channelwise_tensor_product`` descriptor (``flatten_coefficient_modes`` +
  ``squeeze_modes``) with the per-edge tensor product *and* the sender gather /
  receiver scatter fused into one kernel. nvalchemi_models commits to this fused path
  *exclusively* and has no separate ``scatter_sum`` path.
- Bucketing: :class:`BucketedSegmentedPolynomial` pads the node (``num_atoms``)
  dimension to a fixed granularity so cuEquivariance does not recompile the conv
  kernel for every distinct ``num_atoms``.
- Kernel methods: nvalchemi_models pins methods via
  :class:`~nvalchemi_models.nn._cueq.config.CueqConfig`.
  Channel-wise products use ``uniform_1d`` when their segment shapes permit it
  and ``naive`` otherwise; cuEquivariance's ``fused_tp`` second derivative
  misroutes mixed operands after symbolic tracing.
"""

from __future__ import annotations

import cuequivariance as cue
import cuequivariance_torch as cuet
import torch
from torch import nn

from nvalchemi_models.nn._cueq.config import CueqConfig
from nvalchemi_models.nn._cueq.irreps import cue_irreps, local_irreps
from nvalchemi_models.nn._o3.irreps import Irreps
from nvalchemi_models.nn._o3.linear import EquivariantLinear


def channelwise_tensor_product_output_irreps(
    irreps_in1: Irreps,
    irreps_in2: Irreps,
    irreps_out: Irreps,
    *,
    cueq_config: CueqConfig,
) -> Irreps:
    """Return the ordered output irreps selected by cuEquivariance's descriptor.

    Parameters
    ----------
    irreps_in1 : Irreps
        First tensor-product input irreps.
    irreps_in2 : Irreps
        Second tensor-product input irreps.
    irreps_out : Irreps
        Requested output irreps used to build the descriptor.
    cueq_config : CueqConfig
        Group and operation configuration used for descriptor conversion.

    Returns
    -------
    Irreps
        Ordered local irreps produced by the flattened, squeezed descriptor.
    """
    descriptor = (
        cue.descriptors.channelwise_tensor_product(
            cue_irreps(cueq_config.group, irreps_in1),
            cue_irreps(cueq_config.group, irreps_in2),
            cue_irreps(cueq_config.group, irreps_out),
        )
        .flatten_coefficient_modes()
        .squeeze_modes()
    )
    return local_irreps(
        descriptor.outputs[0].irreps,
        irreps_out,
        group=cueq_config.group,
    )


def _bucket_extent(num_rows, bucket_size: int, always_pad: bool):
    """Round ``num_rows`` up to a multiple of ``bucket_size`` (optionally padding once).

    Parameters
    ----------
    num_rows : int
        Actual number of rows.
    bucket_size : int
        Bucket granularity (``>= 1``).
    always_pad : bool
        When ``True``, add one extra row before rounding so the padded extent is
        always strictly greater than ``num_rows`` (guaranteeing a dynamic shape).

    Returns
    -------
    int
        The padded row count.

    """
    if bucket_size == 1:
        return num_rows
    adjusted = num_rows + 1 if always_pad else num_rows
    return ((adjusted + bucket_size - 1) // bucket_size) * bucket_size


class BucketedSegmentedPolynomial(nn.Module):
    """Pad a segmented-polynomial's row dimension to a fixed bucket granularity.

    Wraps a cuEquivariance segmented polynomial so that the variable-length operand
    that also defines the output buffer (the node/``num_atoms`` dimension) is padded
    up to a multiple of ``bucket_size`` before the kernel runs, then sliced back to
    the real length. cuEquivariance specializes (compiles) kernels per shape, so
    bucketing collapses many distinct ``num_atoms`` onto a few padded sizes and
    thereby mitigates per-``num_atoms`` cuEquivariance recompilation.

    Parameters
    ----------
    segmented_polynomial : nn.Module
        The wrapped cuEquivariance segmented polynomial.
    bucket_size : int
        Row-count granularity to pad to (``>= 1``).
    always_pad : bool
        Whether to always add at least one bucket of padding.

    """

    def __init__(
        self,
        segmented_polynomial: nn.Module,
        *,
        bucket_size: int,
        always_pad: bool,
    ) -> None:
        """Initialize bucketing for a segmented polynomial and its row dimension."""
        super().__init__()
        if bucket_size < 1:
            raise ValueError("bucket_size must be >= 1")
        self.segmented_polynomial = segmented_polynomial
        self.bucket_size = bucket_size
        self.always_pad = always_pad

    @staticmethod
    def _bucket_target(
        inputs,
        input_indices,
        output_shapes,
        output_indices,
    ) -> tuple[int, int, torch.Tensor] | None:
        """Locate the input/output pair sharing a buffer that should be padded.

        Returns ``(input_index, output_index, input_tensor)`` for the operand whose
        tensor is reused as an output shape, or ``None`` when no such target exists
        (in which case the wrapper is a no-op).

        Parameters
        ----------
        inputs : sequence of torch.Tensor
            Segmented-polynomial operands.
        input_indices : mapping or None
            Mapping whose keys are operand positions eligible for bucketing.
        output_shapes : mapping or None
            Mapping from output positions to the tensors that define their row
            shapes.
        output_indices : sequence of int or None
            Output positions to compare with the input operand keys.

        Returns
        -------
        tuple of int, int, and torch.Tensor or None
            Input position, output position, and shared row tensor, or ``None``
            when the wrapped call has no operand/output row alias to bucket.
        """
        if input_indices is None or output_indices is None or output_shapes is None:
            return None
        if not hasattr(input_indices, "keys") or not hasattr(output_shapes, "get"):
            return None
        for output_index in output_indices:
            output_shape = output_shapes.get(output_index)
            if output_shape is None:
                continue
            for input_index in input_indices:
                if input_index >= len(inputs):
                    continue
                input_tensor = inputs[input_index]
                if input_tensor is output_shape:
                    return input_index, output_index, input_tensor
        return None

    @staticmethod
    def _slice_output(outputs, output_index: int, real_rows):
        """Slice one padded output back to its original row count.

        Parameters
        ----------
        outputs : torch.Tensor, list, or tuple
            Segmented-polynomial output or collection of outputs.
        output_index : int
            Output position to slice when ``outputs`` is a collection.
        real_rows : int
            Number of rows present before padding.

        Returns
        -------
        torch.Tensor, list, or tuple
            Output with the selected tensor sliced to ``real_rows``. Unsupported
            output structures are returned unchanged.
        """
        if isinstance(outputs, list):
            sliced = list(outputs)
            sliced[output_index] = sliced[output_index][:real_rows]
            return sliced
        if isinstance(outputs, tuple):
            sliced = list(outputs)
            sliced[output_index] = sliced[output_index][:real_rows]
            return tuple(sliced)
        if output_index == 0 and torch.is_tensor(outputs):
            return outputs[:real_rows]
        return outputs

    def forward(
        self,
        inputs,
        input_indices=None,
        output_shapes=None,
        output_indices=None,
    ):
        """Run the wrapped polynomial with the bucketed operand padded then sliced.

        The arguments mirror the underlying cuEquivariance segmented-polynomial
        call (operand ``inputs`` plus index/shape mappings). When a bucketing
        target is found, the relevant operand is zero-padded to a bucket multiple
        before the kernel and the corresponding output is sliced back afterwards.

        Parameters
        ----------
        inputs : sequence of torch.Tensor
            Operands passed to the wrapped segmented polynomial.
        input_indices : mapping or None, optional
            Operand-index mapping used to identify gather/scatter rows.
        output_shapes : mapping or None, optional
            Output-index mapping to row-shape tensors.
        output_indices : sequence of int or None, optional
            Output positions eligible for slicing after the wrapped call.

        Returns
        -------
        Any
            The wrapped polynomial's output structure, with the bucketed output
            restored to the original row count when a target is found.
        """
        target = self._bucket_target(inputs, input_indices, output_shapes, output_indices)
        if target is None:
            return self.segmented_polynomial(
                inputs,
                input_indices,
                output_shapes,
                output_indices,
            )

        input_index, output_index, input_tensor = target
        real_rows = input_tensor.shape[0]
        padded_rows = _bucket_extent(real_rows, self.bucket_size, self.always_pad)
        pad_rows = padded_rows - real_rows
        padded_input = torch.cat(
            (input_tensor, input_tensor.new_zeros((pad_rows, *input_tensor.shape[1:]))), dim=0
        )
        padded_inputs = list(inputs)
        padded_inputs[input_index] = padded_input
        padded_output_shapes = dict(output_shapes)
        padded_output_shapes[output_index] = padded_input

        outputs = self.segmented_polynomial(
            padded_inputs,
            input_indices,
            padded_output_shapes,
            output_indices,
        )
        return self._slice_output(outputs, output_index, real_rows)


class EdgeTensorProductConvolution(nn.Module):
    """Channel-wise tensor-product convolution used inside interaction blocks.

    Computes per-edge messages from sender node features and edge attributes,
    weighted by radial weights, and scatters them onto receiver nodes. The
    underlying segmented polynomial is optionally wrapped in
    :class:`BucketedSegmentedPolynomial` according to ``cueq_config``.

    Parameters
    ----------
    segmented_polynomial : nn.Module
        The channel-wise tensor-product segmented polynomial.
    cueq_config : CueqConfig
        Controls bucketing of the convolution.
    irreps_in1 : Irreps or None, optional
        Irreps of sender node features. ``None`` leaves this metadata unset.
    irreps_in2 : Irreps or None, optional
        Irreps of edge attributes. ``None`` leaves this metadata unset.
    irreps_out : Irreps or None, optional
        Output message irreps. ``None`` leaves this metadata unset.
    weight_numel : int or None, optional
        Number of radial weights consumed per edge. ``None`` derives the count
        from the segmented-polynomial descriptor.
    transpose_in1 : torch.nn.Module or None, optional
        Optional layout conversion applied to sender features before the fused
        operation.
    transpose_in2 : torch.nn.Module or None, optional
        Optional layout conversion applied to edge attributes before the fused
        operation.
    transpose_out : torch.nn.Module or None, optional
        Optional layout conversion applied to the node output.

    Attributes
    ----------
    weight_numel : int
        Number of radial weights consumed per edge.

    Notes
    -----
    The fused tensor-product + gather/scatter forward uses ``uniform_1d`` operand
    wiring and layers :class:`BucketedSegmentedPolynomial` on top to avoid
    per-``num_atoms`` kernel recompilation. The implementation provides no
    non-fused fallback.

    """

    def __init__(
        self,
        segmented_polynomial: nn.Module,
        *,
        cueq_config: CueqConfig,
        irreps_in1: Irreps | None = None,
        irreps_in2: Irreps | None = None,
        irreps_out: Irreps | None = None,
        weight_numel: int | None = None,
        transpose_in1: nn.Module | None = None,
        transpose_in2: nn.Module | None = None,
        transpose_out: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if weight_numel is None:
            num_segment = segmented_polynomial.m.buffer_num_segments[0]
            num_operands = segmented_polynomial.m.operand_extent
            weight_numel = num_segment * num_operands
        self.weight_numel = weight_numel
        self.transpose_in1 = transpose_in1
        self.transpose_in2 = transpose_in2
        self.transpose_out = transpose_out
        if (
            cueq_config.tensor_product_bucketing_enabled
            and cueq_config.tensor_product_bucket_size != 1
        ):
            self.segmented_polynomial = BucketedSegmentedPolynomial(
                segmented_polynomial,
                bucket_size=cueq_config.tensor_product_bucket_size,
                always_pad=cueq_config.tensor_product_always_pad,
            )
        else:
            self.segmented_polynomial = segmented_polynomial
        self.irreps_in1 = irreps_in1
        self.irreps_in2 = irreps_in2
        self.irreps_out = irreps_out

    def forward(
        self,
        node_feats: torch.Tensor,
        edge_attrs: torch.Tensor,
        tp_weights: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """Compute and scatter per-edge tensor-product messages onto receivers.

        Parameters
        ----------
        node_feats : torch.Tensor
            Sender node features of shape ``(num_nodes, irreps_in.dim)``.
        edge_attrs : torch.Tensor
            Edge attributes (spherical harmonics) of shape
            ``(num_edges, irreps_sh.dim)``.
        tp_weights : torch.Tensor
            Radial weights of shape ``(num_edges, weight_numel)``.
        edge_index : torch.Tensor
            Edge index of shape ``(2, num_edges)``; row 0 sender, row 1 receiver.

        Returns
        -------
        torch.Tensor
            Aggregated node messages of shape ``(num_nodes, irreps_out.dim)``.

        """
        if self.transpose_in1 is not None:
            node_feats = self.transpose_in1(node_feats)
        if self.transpose_in2 is not None:
            edge_attrs = self.transpose_in2(edge_attrs)
        sender = edge_index[0]
        receiver = edge_index[1]
        output = self.segmented_polynomial(
            [tp_weights, node_feats, edge_attrs],
            {1: sender},
            {0: node_feats},
            {0: receiver},
        )[0]
        if self.transpose_out is not None:
            output = self.transpose_out(output)
        return output


def make_equivariant_linear(
    irreps_in: Irreps,
    irreps_out: Irreps,
    *,
    cueq_config: CueqConfig,
    shared_weights: bool = True,
) -> nn.Module:
    """Build an ordinary shared-weight native equivariant linear.

    Parameters
    ----------
    irreps_in, irreps_out : Irreps
        Input and output irreps.
    cueq_config : CueqConfig
        Layout and kernel-method source.
    shared_weights : bool, default True
        Whether weights are shared across the batch.

    Returns
    -------
    EquivariantLinear
        The constructed ordinary equivariant linear module.

    """
    if not shared_weights:
        raise ValueError("native equivariant linear requires shared weights")
    return EquivariantLinear(
        irreps_in,
        irreps_out,
        layout=cueq_config.layout_str,
    )


def make_edge_tensor_product_convolution(
    irreps_in1: Irreps,
    irreps_in2: Irreps,
    irreps_out: Irreps,
    *,
    cueq_config: CueqConfig,
) -> EdgeTensorProductConvolution:
    """Build a fused channel-wise tensor-product convolution.

    Parameters
    ----------
    irreps_in1, irreps_in2, irreps_out : Irreps
        Operand and output irreps of the tensor product.
    cueq_config : CueqConfig
        Layout, dtype, and kernel-method source.

    Returns
    -------
    EdgeTensorProductConvolution
        The convolution module.

    """
    descriptor = (
        cue.descriptors.channelwise_tensor_product(
            cue_irreps(cueq_config.group, irreps_in1),
            cue_irreps(cueq_config.group, irreps_in2),
            cue_irreps(cueq_config.group, irreps_out),
        )
        .flatten_coefficient_modes()
        .squeeze_modes()
    )
    descriptor_output_irreps = local_irreps(
        descriptor.outputs[0].irreps,
        irreps_out,
        group=cueq_config.group,
    )
    if descriptor_output_irreps != irreps_out:
        raise ValueError(
            "requested channelwise tensor-product output irreps differ from "
            f"cuEquivariance descriptor output: requested {irreps_out}, "
            f"descriptor {descriptor_output_irreps}"
        )
    method = cueq_config.tensor_product_method
    if method == "uniform_1d" and not descriptor.all_same_segment_shape():
        method = "naive"
    transpose_in1 = None
    transpose_in2 = None
    transpose_out = None
    if cueq_config.layout != cue.ir_mul:
        transpose_in1 = cuet.TransposeIrrepsLayout(
            descriptor.inputs[1].irreps,
            source=cueq_config.layout,
            target=descriptor.inputs[1].layout,
        )
        transpose_in2 = cuet.TransposeIrrepsLayout(
            descriptor.inputs[2].irreps,
            source=cueq_config.layout,
            target=descriptor.inputs[2].layout,
        )
        transpose_out = cuet.TransposeIrrepsLayout(
            descriptor.outputs[0].irreps,
            source=descriptor.outputs[0].layout,
            target=cueq_config.layout,
        )
    segmented_polynomial = cuet.SegmentedPolynomial(
        descriptor.polynomial,
        math_dtype=cueq_config.math_dtype,
        method=method,
    )
    return EdgeTensorProductConvolution(
        segmented_polynomial,
        cueq_config=cueq_config,
        irreps_in1=irreps_in1,
        irreps_in2=irreps_in2,
        irreps_out=descriptor_output_irreps,
        weight_numel=descriptor.inputs[0].dim,
        transpose_in1=transpose_in1,
        transpose_in2=transpose_in2,
        transpose_out=transpose_out,
    )


def make_symmetric_contraction(
    irreps_in: Irreps,
    irreps_out: Irreps,
    correlation: int,
    *,
    cueq_config: CueqConfig,
    num_elements: int | None = None,
    original_mace: bool = True,
) -> nn.Module:
    """Build a cuEquivariance symmetric contraction.

    The symmetric contraction forms the high body-order (many-body) features that
    distinguish high-order equivariant representations.

    Parameters
    ----------
    irreps_in, irreps_out : Irreps
        Input and output irreps.
    correlation : int
        Contraction (body-order) degree.
    cueq_config : CueqConfig
        Layout, dtype, and kernel-method source.
    num_elements : int or None
        Number of distinct species (weight sets); ``None`` for an unindexed
        contraction.
    original_mace : bool, default True
        Whether to apply the original MACE symmetric-contraction convention.

    Returns
    -------
    cuequivariance_torch.SymmetricContraction
        The contraction module.

    """
    return cuet.SymmetricContraction(
        cue_irreps(cueq_config.group, irreps_in),
        cue_irreps(cueq_config.group, irreps_out),
        layout_in=cue.ir_mul,
        layout_out=cueq_config.layout,
        contraction_degree=correlation,
        num_elements=num_elements,
        dtype=cueq_config.dtype,
        math_dtype=cueq_config.math_dtype,
        method=cueq_config.symmetric_contraction_method,
        original_mace=original_mace,
    )


class ReshapeIrreps(nn.Module):
    """Reshape a flat irreps tensor into a ``(batch, ir_dim, mul)`` style layout.

    Converts a flat ``(batch, irreps.dim)`` feature tensor into the grouped layout
    (``ir_mul`` or ``mul_ir``, per ``cueq_config``) expected by the symmetric
    contraction. A fast contiguous path is used when all multiplicities are equal.

    Parameters
    ----------
    irreps : Irreps
        Irreps describing the input feature layout.
    cueq_config : CueqConfig
        Source of the target layout (``"ir_mul"`` or ``"mul_ir"``).

    """

    def __init__(self, irreps: Irreps, cueq_config: CueqConfig) -> None:
        """Initialize reshaping from flat features to the requested irrep layout."""
        super().__init__()
        self.irreps = irreps
        self.cueq_config = cueq_config
        self.dims = [ir.dim for _, ir in irreps.items]
        self.muls = [mul for mul, _ in irreps.items]
        self._uniform_mul = len(set(self.muls)) == 1
        self._total_dim = sum(self.dims)
        self._single_mul = self.muls[0] if self.muls else 0

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        """Reshape flat features into the configured grouped irrep layout.

        Parameters
        ----------
        tensor : torch.Tensor
            Flat features with shape ``(batch, irreps.dim)``.

        Returns
        -------
        torch.Tensor
            Features grouped according to ``cueq_config.layout_str`` while
            preserving the batch and total feature dimensions.
        """
        layout = self.cueq_config.layout_str
        if tensor.is_contiguous():
            batch = tensor.shape[0]
            if layout == "ir_mul" and self._uniform_mul:
                return tensor.view(batch, self._total_dim, self._single_mul)
            if layout == "mul_ir" and len(self.muls) == 1:
                return tensor.view(batch, self._single_mul, self._total_dim)

        ix = 0
        out: list[torch.Tensor] = []
        batch, _ = tensor.shape
        for mul, dim in zip(self.muls, self.dims, strict=True):
            field = tensor[:, ix : ix + mul * dim]
            ix += mul * dim
            if layout == "mul_ir":
                field = field.reshape(batch, mul, dim)
            else:
                field = field.reshape(batch, dim, mul)
            out.append(field)
        if layout == "mul_ir":
            return torch.cat(out, dim=-1)
        return torch.cat(out, dim=-2)
