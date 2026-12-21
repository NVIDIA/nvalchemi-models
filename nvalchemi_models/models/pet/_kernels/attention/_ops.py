# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Connect ``FusedPETAttention`` to the CUDA kernels and PyTorch autograd.

The layer calls :func:`prepare_dense_plans` when it is created. The plans hold
the weights for the forward and backward projections and select FP32, FP16x3,
or BF16x6 GEMMs. The device backend supplies the attention core separately.

At runtime, ``FusedPETAttention.forward()`` calls :func:`split_pet_attention`
to compute the packed attention output. When the layer can fuse the edge
residual add into the output projection, ``forward_residual()`` calls
:func:`split_pet_attention_residual` and gets separate center and edge outputs.
Both ops run the QKV projection, attention core, and output projection as
separate kernels. Each path has its own autograd callbacks and fake
implementations for ``torch.compile``.
"""

from __future__ import annotations

__all__ = (
    "ALIGNMENT",
    "DensePlans",
    "core_math_unsupported_reason",
    "NUM_HEADS",
    "attention_unsupported_reason",
    "prepare_dense_plans",
    "release_dense_plans",
    "retain_dense_plans",
    "slack_rows",
    "split_pet_attention",
    "split_pet_attention_dx",
    "split_pet_attention_residual",
    "split_pet_attention_residual_dx",
)

import itertools
from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import torch
from torch import Tensor

from nvalchemi_models._kernels.fastf32.validation import (
    check_guard_versions,
    validate_cuda_autocast_disabled,
)
from nvalchemi_models.models.pet._kernels._attention_backend import AttentionBackend
from nvalchemi_models.models.pet._kernels.attention import _backends
from nvalchemi_models.models.pet._kernels.attention._backends import (
    attention_backend_unsupported_reason,
    backend_for,
    load_backend,
)

_LIB = "nvalchemi_pet"
ALIGNMENT = 16
_INT32_MAX = 2**31 - 1
NUM_HEADS = 8
SUPPORTED_HEAD_DIM = {192: 24, 256: 32, 384: 48, 512: 64}
MAX_SLOTS = 64


def attention_unsupported_reason(
    d_model: int, num_heads: int, device: torch.device | None = None
) -> str | None:
    """Return a reason if the width, head count, or device is unsupported.

    Parameters
    ----------
    d_model : int
        Model width.
    num_heads : int
        Number of attention heads.
    device : torch.device or None, optional
        CUDA device to check. Defaults to ``None``, which uses the current CUDA device.

    Returns
    -------
    str or None
        Reason the configuration is unsupported, or ``None`` if supported.
    """
    if num_heads != NUM_HEADS:
        return f"fused PET attention needs {NUM_HEADS} heads, got {num_heads}"
    if d_model not in SUPPORTED_HEAD_DIM:
        return (
            f"fused PET attention supports d_model in {tuple(SUPPORTED_HEAD_DIM)} "
            f"(head_dim in {tuple(SUPPORTED_HEAD_DIM.values())}), got {d_model}"
        )
    return attention_backend_unsupported_reason(device)


# Cache the declaration and runtime per device after the first successful lookup.
# Opt-in backends are not cached, so their environment switch stays live; an
# entry is used only while the registry it came from is still the registry.
_DEVICE_KERNELS: dict[torch.device, tuple[dict, tuple[AttentionBackend, ModuleType]]] = {}


def _get_attention_runtime(device: torch.device) -> tuple[AttentionBackend, ModuleType]:
    """Return the declaration and runtime module selected for this CUDA device."""
    cached = _DEVICE_KERNELS.get(device)
    if cached is not None and cached[0] is _backends.BACKENDS:
        return cached[1]
    registry = _backends.BACKENDS
    backend = backend_for(device)
    runtime = (backend, load_backend(backend))
    if backend.opt_in is None and device.index is not None:
        _DEVICE_KERNELS[device] = (registry, runtime)
    return runtime


# ---------------
# Argument checks
# ---------------


def _check_rows(tensor: Tensor, d_model: int, name: str) -> None:
    if tensor.dtype != torch.float32 or not tensor.is_cuda:
        raise TypeError(f"{name} must be a float32 CUDA tensor")
    if tensor.ndim != 2 or tensor.shape[1] != d_model:
        raise ValueError(f"{name} must have shape [rows, {d_model}]")
    if not tensor.is_contiguous() or tensor.data_ptr() % ALIGNMENT:
        raise ValueError(f"{name} must be contiguous and {ALIGNMENT}-byte aligned")
    if tensor.shape[0] > _INT32_MAX // d_model:
        raise ValueError(f"{name} row count exceeds the int32 address range")


def _check_layout(unpack: Tensor, bias: Tensor, pack: Tensor | None, rows: int) -> None:
    if unpack.dtype != torch.int64 or unpack.ndim != 2 or not unpack.is_contiguous():
        raise ValueError("layout.unpack_indices must be a contiguous int64 [N, K'+1] tensor")
    atoms, slots = unpack.shape
    if not 1 <= slots <= MAX_SLOTS:
        raise ValueError(f"fused PET attention supports 1..{MAX_SLOTS} slots, got K'+1={slots}")
    if atoms < 1 or rows < atoms:
        raise ValueError("token buffer must hold at least the N central rows")
    if bias.dtype != torch.float32 or tuple(bias.shape) != (atoms, slots):
        raise ValueError("layout.attention_bias must be float32 [N, 1, 1, K'+1]")
    if not bias.is_contiguous():
        raise ValueError("layout.attention_bias must be contiguous")
    if pack is not None and (pack.dtype != torch.int64 or tuple(pack.shape) != (rows,)):
        raise ValueError("layout.pack_indices must be int64 [N+E]")
    if pack is not None and not pack.is_contiguous():
        raise ValueError("layout.pack_indices must be contiguous")


# ----------------
# Dense GEMM plans
# ----------------

GEMM_SCHEMES = ("fp32", "fp16x3", "bf16x6")


class _Fp32Plan:
    """Multiply by a fixed FP32 matrix using PyTorch's matmul precision settings."""

    def __init__(self, matrix: Tensor, bias: Tensor | None = None) -> None:
        self.matrix = matrix
        self.bias = bias

    def __call__(
        self, source: Tensor, residual: Tensor | None = None, out: Tensor | None = None
    ) -> Tensor:
        result = torch.mm(source, self.matrix, out=out)
        if self.bias is not None:
            result.add_(self.bias)
        if residual is not None:
            result.add_(residual)
        return result


class _Fp16x3Plan:
    """Multiply by a fixed matrix using FP16x3.

    Pack the transpose of ``M [in, out]`` once for repeated calls to ``x @ M``.
    The kernel adds any bias and residual before writing the result. An
    optional ``out`` tensor can be a row slice of a larger buffer.
    """

    def __init__(self, matrix: Tensor, bias: Tensor | None = None) -> None:
        from nvalchemi_models._kernels.fastf32.fp16x3 import gemm_fp16x3, pack_fp16x3_weights

        self.hi, self.lo, self.inv = pack_fp16x3_weights(matrix.detach().t().contiguous())
        self.bias = None if bias is None else bias.detach().contiguous().clone()
        self._gemm = gemm_fp16x3

    def __call__(
        self, source: Tensor, residual: Tensor | None = None, out: Tensor | None = None
    ) -> Tensor:
        if residual is None and out is None:
            return self._gemm(source, self.hi, self.lo, self.inv, self.bias)
        return self._gemm(source, self.hi, self.lo, self.inv, self.bias, residual=residual, out=out)


@dataclass(frozen=True, slots=True)
class DensePlans:
    """Store the prepared weights for the forward and backward projections.

    In the forward pass, ``qkv`` computes ``X W_qkv^T`` and the attention
    kernel adds ``b_qkv``. Then ``out`` computes ``O W_out^T`` and adds the
    output bias. The caller adds it separately if ``out_bias`` is set.

    In the backward pass, ``out_t`` computes ``dO = dY W_out`` and ``qkv_t``
    computes ``dX = dQKV W_qkv``. Their weights are prepared in the orientation
    the same GEMM kernels expect. ``core`` selects the attention arithmetic,
    with ``None`` using the backend default.
    """

    scheme: str
    b_qkv: Tensor
    out_bias: Tensor | None
    qkv: Any
    out: Any
    out_t: Any
    qkv_t: Any
    core: str | None = None


# Handles are plain ints so the ops stay graph-capturable, which means a traced
# graph holds a handle without holding a reference. Each module holding a
# handle counts once (a deep copy shares its source's handle), and a handle any
# graph has captured (seen by a fake kernel) is pinned: it outlives its modules,
# because the graph may outlive them (nvalchemi predictors trace a deep copy and
# drop it).
_PLANS: dict[int, DensePlans] = {}
_PLAN_REFS: dict[int, int] = {}
_PINNED_PLANS: set[int] = set()
_PLAN_IDS = itertools.count()


def prepare_dense_plans(
    w_qkv: Tensor,
    b_qkv: Tensor,
    w_out: Tensor,
    b_out: Tensor,
    options: dict | None = None,
    gemm: str = "bf16x6",
    core: str | None = None,
) -> int:
    """Build and register the four projection plans for one attention layer.

    Model preparation calls this once for each attention layer converted to
    ``FusedPETAttention``. The forward and backward custom ops use the returned
    integer handle to look up the same plans in the registry when they run.

    Parameters
    ----------
    w_qkv : torch.Tensor, shape (3 * d_model, d_model)
        Input projection weight.
    b_qkv : torch.Tensor, shape (3 * d_model,)
        Bias for the QKV projection.
    w_out : torch.Tensor, shape (d_model, d_model)
        Output projection weight.
    b_out : torch.Tensor, shape (d_model,)
        Output projection bias.
    options : dict or None, optional
        BF16x6 tuning options. Defaults to ``None`` for device defaults.
    gemm : str, optional
        Projection arithmetic. Options are ``fp32``, ``fp16x3``, and ``bf16x6``. Defaults to
        ``bf16x6``.
    core : str or None, optional
        Core arithmetic. Defaults to ``None``, which uses the backend's default.

    Returns
    -------
    int
        Handle to the prepared plans, with one reference for the caller.
    """
    with torch.no_grad(), torch.inference_mode(False):
        w_qkv, w_out = w_qkv.detach(), w_out.detach()
        bq = b_qkv.detach().contiguous().clone()
        output_bias = b_out
        projection_options = {}
        prepare_projection: Callable[..., Any]
        if gemm == "fp16x3":
            from nvalchemi_models._kernels.fastf32.fp16x3 import fp16x3_unsupported_reason

            reason = fp16x3_unsupported_reason(w_qkv.device)
            if reason is not None:
                raise RuntimeError(reason)
            prepare_projection = _Fp16x3Plan
        elif gemm == "bf16x6":
            from nvalchemi_models._kernels.fastf32.linear import prepare_dense_linear
            from nvalchemi_models.models.pet._kernels._backends import fastf32_defaults

            projection_options = (
                fastf32_defaults(w_qkv.device) if options is None else dict(options)
            )
            output_bias = b_out.detach()
            prepare_projection = prepare_dense_linear
        elif gemm == "fp32":
            w_qkv, w_out = w_qkv.clone(), w_out.clone()
            output_bias = b_out.detach().clone()
            prepare_projection = _Fp32Plan
        else:
            raise ValueError(f"gemm must be one of {GEMM_SCHEMES}, got {gemm!r}")

        # Each plan computes x @ M and expects M in [input, output] order.
        plans = DensePlans(
            scheme=gemm,
            b_qkv=bq,
            out_bias=None,
            qkv=prepare_projection(w_qkv.t(), **projection_options),
            out=prepare_projection(w_out.t(), bias=output_bias, **projection_options),
            out_t=prepare_projection(w_out, **projection_options),
            qkv_t=prepare_projection(w_qkv, **projection_options),
            core=core,
        )
    handle = next(_PLAN_IDS)
    _PLANS[handle] = plans
    _PLAN_REFS[handle] = 1
    return handle


def retain_dense_plans(handle: int) -> None:
    """Keep the plans for one more module. Release the handle once per module.

    Parameters
    ----------
    handle : int
        Handle returned by :func:`prepare_dense_plans`.

    Returns
    -------
    None
    """
    _plans(handle)
    _PLAN_REFS[handle] += 1


def release_dense_plans(handle: int) -> None:
    """Release one reference to the projection plans.

    Plans pinned by a traced graph stay available after the last release.

    Parameters
    ----------
    handle : int
        Handle returned by :func:`prepare_dense_plans`.

    Returns
    -------
    None
    """
    refs = _PLAN_REFS.get(handle, 0) - 1
    if refs > 0:
        _PLAN_REFS[handle] = refs
        return
    _PLAN_REFS.pop(handle, None)
    if handle not in _PINNED_PLANS:
        _PLANS.pop(handle, None)


def _pin_plans(handle: int) -> None:
    """Keep the plans alive for the process once a traced graph uses them."""
    if handle >= 0:
        _plans(handle)
        _PINNED_PLANS.add(handle)


def _plans(handle: int) -> DensePlans:
    plans = _PLANS.get(handle)
    if plans is None:
        raise RuntimeError("fused PET attention dense plans were released; rebuild the module")
    return plans


# -----------------------
# Attention core dispatch
# -----------------------


def run_core_forward(
    qkv: Tensor,
    b_qkv: Tensor,
    unpack: Tensor,
    bias: Tensor,
    pack: Tensor,
    scale: float,
    head_dim: int,
    math: str | None = None,
) -> Tensor:
    """Compute packed attention outputs of shape ``[N+E, d]``.

    Parameters
    ----------
    qkv : torch.Tensor, shape (N + E, 3 * d_model)
        Packed queries, keys, and values before projection bias.
    b_qkv : torch.Tensor, shape (3 * d_model,)
        Bias for the QKV projection.
    unpack : torch.Tensor, shape (N, S)
        Int64 map from each atom's S attention slots to packed rows.
    bias : torch.Tensor, shape (N, S)
        FP32 attention bias for each atom and slot.
    pack : torch.Tensor, shape (N + E,)
        Int64 map from packed rows to flattened attention slots.
    scale : float
        Multiplier for query-key dot products.
    head_dim : int
        Number of features per attention head.
    math : str or None, optional
        Core arithmetic. Defaults to ``None``, which uses the backend's default.

    Returns
    -------
    torch.Tensor, shape (N + E, d_model)
        Attention output before the output projection.
    """
    d_model = int(qkv.shape[1]) // 3
    _check_rows(qkv, 3 * d_model, "qkv")
    _check_layout(unpack, bias, pack, int(qkv.shape[0]))
    backend, kernels = _get_attention_runtime(qkv.device)
    math = backend.core_maths[0] if math is None else math
    return kernels.core_forward(qkv, b_qkv, unpack, bias, pack, scale, head_dim, math=math)


def run_core_dx(
    qkv: Tensor,
    b_qkv: Tensor,
    d_o: Tensor,
    unpack: Tensor,
    bias: Tensor,
    pack: Tensor,
    scale: float,
    head_dim: int,
    math: str | None = None,
) -> tuple[Tensor, Tensor]:
    """Compute gradients for the QKV projection and attention bias.

    Parameters
    ----------
    qkv : torch.Tensor, shape (N + E, 3 * d_model)
        Packed queries, keys, and values before projection bias.
    b_qkv : torch.Tensor, shape (3 * d_model,)
        Bias for the QKV projection.
    d_o : torch.Tensor, shape (N + E, d_model)
        Gradient of the core output, computed as ``dY W_out``.
    unpack : torch.Tensor, shape (N, S)
        Int64 map from each atom's S attention slots to packed rows.
    bias : torch.Tensor, shape (N, S)
        FP32 attention bias for each atom and slot.
    pack : torch.Tensor, shape (N + E,)
        Int64 map from packed rows to flattened attention slots.
    scale : float
        Multiplier for query-key dot products.
    head_dim : int
        Number of features per attention head.
    math : str or None, optional
        Core arithmetic. Defaults to ``None``, which uses the backend's default.

    Returns
    -------
    dqkv : torch.Tensor, shape (N + E, 3 * d_model)
        QKV gradients, with zeros in unused rows.
    grad_bias : torch.Tensor, shape (N, S)
        Gradient of the attention bias, summed over heads.
    """
    d_model = int(d_o.shape[1])
    _check_rows(qkv, 3 * d_model, "qkv")
    _check_rows(d_o, d_model, "grad_attention")
    if d_o.shape[0] != qkv.shape[0]:
        raise ValueError("qkv and grad_attention must have the same row count")
    _check_layout(unpack, bias, pack, int(qkv.shape[0]))
    backend, kernels = _get_attention_runtime(qkv.device)
    math = backend.core_maths[0] if math is None else math
    dqkv, dbias = kernels.core_dx(qkv, b_qkv, d_o, unpack, bias, pack, scale, head_dim, math=math)
    return dqkv, dbias.sum(dim=1)


def core_math_unsupported_reason(
    math: str, device: torch.device | None = None, *, head_dim: int | None = None
) -> str | None:
    """Explain why an attention core mode is unsupported, or return ``None``.

    Parameters
    ----------
    math : str
        Requested attention core arithmetic.
    device : torch.device or None, optional
        CUDA device to check. Defaults to ``None``, which uses the current CUDA device.
    head_dim : int or None, optional
        Number of features per head. Defaults to ``None`` to check only the device.

    Returns
    -------
    str or None
        Reason the configuration is unsupported, or ``None`` if supported.
    """
    device = torch.device("cuda", torch.cuda.current_device()) if device is None else device
    backend, _ = _get_attention_runtime(device)
    maths = backend.core_maths
    if math not in maths:
        return f"the attention core on this device runs {maths}, not {math!r}"
    if math == "bf16x6" and head_dim is not None and head_dim % 16 != 0:
        return f"the BF16x6 attention core needs head_dim divisible by 16, got {head_dim}"
    return None


# ----------------
# Packed attention
# ----------------


def slack_rows(unpack: Tensor, pack: Tensor) -> Tensor:
    """Return a boolean mask of shape ``[N+E, 1]`` for unused token rows.

    A row is unused when its recorded slot maps back to another row. The
    attention module uses this mask to zero those rows in the output.

    Parameters
    ----------
    unpack : torch.Tensor, shape (N, S)
        Int64 map from each atom's S attention slots to packed rows.
    pack : torch.Tensor, shape (N + E,)
        Int64 map from packed rows to flattened attention slots.

    Returns
    -------
    torch.Tensor, shape (N + E, 1)
        Boolean mask with ``True`` for unused token rows.
    """
    owner = unpack.reshape(-1).index_select(0, pack)
    return (owner != torch.arange(pack.shape[0], device=pack.device)).unsqueeze(1)


def run_split_forward(
    x: Tensor,
    unpack: Tensor,
    bias: Tensor,
    pack: Tensor,
    plans: DensePlans,
    scale: float,
    head_dim: int,
    save_qkv: bool,
) -> tuple[Tensor, Tensor]:
    """Run the projections and attention core on packed token rows.

    Parameters
    ----------
    x : torch.Tensor, shape (N + E, d_model)
        Packed token rows, with central atoms first.
    unpack : torch.Tensor, shape (N, S)
        Int64 map from each atom's S attention slots to packed rows.
    bias : torch.Tensor, shape (N, S)
        FP32 attention bias for each atom and slot.
    pack : torch.Tensor, shape (N + E,)
        Int64 map from packed rows to flattened attention slots.
    plans : DensePlans
        Prepared projection plans and attention core selection.
    scale : float
        Multiplier for query-key dot products.
    head_dim : int
        Number of features per attention head.
    save_qkv : bool
        Whether to retain the QKV projection for backward.

    Returns
    -------
    output : torch.Tensor, shape (N + E, d_model)
        Projected attention output in packed row order.
    saved_qkv : torch.Tensor
        QKV with shape ``(N + E, 3 * d_model)`` if saved, or ``(0, 3 * d_model)`` otherwise.
    """
    d_model = int(x.shape[1])
    _check_rows(x, d_model, "tokens")
    _check_layout(unpack, bias, pack, int(x.shape[0]))
    with torch.no_grad():
        qkv = plans.qkv(x)
        o = run_core_forward(qkv, plans.b_qkv, unpack, bias, pack, scale, head_dim, plans.core)
        kept = qkv if save_qkv else qkv.new_empty((0, 3 * d_model))
        del qkv
        out = plans.out(o)
        del o
        if plans.out_bias is not None:
            out.add_(plans.out_bias)
    # Slack rows hold the output bias here; FusedPETAttention zeroes them in
    # traceable code, where Inductor fuses the mask into the consumer instead of
    # a separate pass over the [N+E, d] output inside this opaque op.
    return out, kept


@torch.library.custom_op(f"{_LIB}::split_pet_attention", mutates_args=(), device_types="cuda")
def split_pet_attention(
    tokens: Tensor,
    unpack: Tensor,
    bias: Tensor,
    pack: Tensor,
    plans: int,
    save_qkv: bool,
    scale: float,
    head_dim: int,
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
) -> tuple[Tensor, Tensor]:
    """Project QKV, run attention, and project the result back to the model width.

    Return ``(output, saved_qkv)``. The saved tensor holds QKV if ``save_qkv``
    is true and is empty otherwise. Unused output rows contain the output bias,
    so use :func:`slack_rows` to mask them. The attention backward gives those
    rows zero QKV gradients.

    Parameters
    ----------
    tokens : torch.Tensor, shape (N + E, d_model)
        Packed token rows, with central atoms first.
    unpack : torch.Tensor, shape (N, S)
        Int64 map from each atom's S attention slots to packed rows.
    bias : torch.Tensor, shape (N, S)
        FP32 attention bias for each atom and slot.
    pack : torch.Tensor, shape (N + E,)
        Int64 map from packed rows to flattened attention slots.
    plans : int
        Handle returned by :func:`prepare_dense_plans`.
    save_qkv : bool
        Whether to retain the QKV projection for backward.
    scale : float
        Multiplier for query-key dot products.
    head_dim : int
        Number of features per attention head.
    guard_tensors : list of torch.Tensor
        Source weights and biases used to prepare the plans.
    guard_sentinels : list of torch.Tensor
        Version markers for the tensors in ``guard_tensors``.

    Returns
    -------
    output : torch.Tensor, shape (N + E, d_model)
        Projected attention output in packed row order.
    saved_qkv : torch.Tensor
        QKV with shape ``(N + E, 3 * d_model)`` if saved, or ``(0, 3 * d_model)`` otherwise.
    """
    validate_cuda_autocast_disabled()
    check_guard_versions(guard_tensors, guard_sentinels)
    return run_split_forward(
        tokens.detach(), unpack, bias, pack, _plans(plans), scale, head_dim, save_qkv
    )


@split_pet_attention.register_fake
def _fake_split_pet_attention(
    tokens, unpack, bias, pack, plans, save_qkv, scale, head_dim, guard_tensors, guard_sentinels
):
    _pin_plans(plans)
    rows = tokens.shape[0] if save_qkv else 0
    return tokens.new_empty(tokens.shape), tokens.new_empty((rows, 3 * tokens.shape[1]))


def run_split_dx(
    x: Tensor,
    qkv: Tensor,
    dy: Tensor,
    unpack: Tensor,
    bias: Tensor,
    pack: Tensor,
    plans: DensePlans,
    scale: float,
    head_dim: int,
) -> tuple[Tensor, Tensor]:
    """Backpropagate through the packed attention output.

    Parameters
    ----------
    x : torch.Tensor, shape (N + E, d_model)
        Packed token rows, with central atoms first.
    qkv : torch.Tensor
        Packed QKV, or an empty tensor to recompute it from the tokens.
    dy : torch.Tensor, shape (N + E, d_model)
        Gradient of the packed output after the output projection.
    unpack : torch.Tensor, shape (N, S)
        Int64 map from each atom's S attention slots to packed rows.
    bias : torch.Tensor, shape (N, S)
        FP32 attention bias for each atom and slot.
    pack : torch.Tensor, shape (N + E,)
        Int64 map from packed rows to flattened attention slots.
    plans : DensePlans
        Prepared projection plans and attention core selection.
    scale : float
        Multiplier for query-key dot products.
    head_dim : int
        Number of features per attention head.

    Returns
    -------
    grad_tokens : torch.Tensor, shape (N + E, d_model)
        Gradient of the input tokens.
    grad_bias : torch.Tensor, shape (N, S)
        Gradient of the attention bias, summed over heads.
    """
    d_model = int(x.shape[1])
    _check_rows(x, d_model, "tokens")
    _check_rows(dy, d_model, "grad_output")
    if dy.shape[0] != x.shape[0]:
        raise ValueError("tokens and grad_output must have the same row count")
    with torch.no_grad():
        if qkv.numel() == 0:
            qkv = plans.qkv(x)
        d_o = plans.out_t(dy)
        dqkv, dbias = run_core_dx(
            qkv, plans.b_qkv, d_o, unpack, bias, pack, scale, head_dim, plans.core
        )
        del qkv, d_o
        return plans.qkv_t(dqkv), dbias


@torch.library.custom_op(f"{_LIB}::split_pet_attention_dx", mutates_args=(), device_types="cuda")
def split_pet_attention_dx(
    tokens: Tensor,
    saved_qkv: Tensor,
    grad_output: Tensor,
    unpack: Tensor,
    bias: Tensor,
    pack: Tensor,
    plans: int,
    scale: float,
    head_dim: int,
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
) -> tuple[Tensor, Tensor]:
    """Return gradients for the input tokens and attention bias.

    Project the output gradient as ``dO = dY W_out``. The attention backward
    computes ``dQKV`` and ``dBias``, then the input projection computes
    ``dX = dQKV W_qkv``. Recompute QKV if ``saved_qkv`` is empty.

    Parameters
    ----------
    tokens : torch.Tensor, shape (N + E, d_model)
        Packed token rows, with central atoms first.
    saved_qkv : torch.Tensor
        Packed QKV, or an empty tensor to recompute it from the tokens.
    grad_output : torch.Tensor, shape (N + E, d_model)
        Gradient of the packed output after the output projection.
    unpack : torch.Tensor, shape (N, S)
        Int64 map from each atom's S attention slots to packed rows.
    bias : torch.Tensor, shape (N, S)
        FP32 attention bias for each atom and slot.
    pack : torch.Tensor, shape (N + E,)
        Int64 map from packed rows to flattened attention slots.
    plans : int
        Handle returned by :func:`prepare_dense_plans`.
    scale : float
        Multiplier for query-key dot products.
    head_dim : int
        Number of features per attention head.
    guard_tensors : list of torch.Tensor
        Source weights and biases used to prepare the plans.
    guard_sentinels : list of torch.Tensor
        Version markers for the tensors in ``guard_tensors``.

    Returns
    -------
    grad_tokens : torch.Tensor, shape (N + E, d_model)
        Gradient of the input tokens.
    grad_bias : torch.Tensor, shape (N, S)
        Gradient of the attention bias, summed over heads.
    """
    validate_cuda_autocast_disabled()
    check_guard_versions(guard_tensors, guard_sentinels)
    return run_split_dx(
        tokens.detach(),
        saved_qkv.detach(),
        grad_output.detach().contiguous(),
        unpack,
        bias,
        pack,
        _plans(plans),
        scale,
        head_dim,
    )


@split_pet_attention_dx.register_fake
def _fake_split_pet_attention_dx(
    tokens,
    saved_qkv,
    grad_output,
    unpack,
    bias,
    pack,
    plans,
    scale,
    head_dim,
    guard_tensors,
    guard_sentinels,
):
    _pin_plans(plans)
    return tokens.new_empty(tokens.shape), bias.new_empty(bias.shape)


def _split_setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    tokens, unpack, bias, pack, plans, _save, scale, head_dim, guards, sentinels = inputs
    # tokens are alive upstream; saved_qkv is empty unless the caller asked to keep it.
    ctx.save_for_backward(tokens, output[1], unpack, bias, pack, *guards, *sentinels)
    ctx.mark_non_differentiable(output[1])
    ctx.plans = plans
    ctx.scale = scale
    ctx.head_dim = head_dim
    ctx.guard_count = len(guards)


def _split_backward(ctx: Any, grad_output: Tensor, _grad_saved: Any) -> tuple[Any, ...]:
    tokens, saved_qkv, unpack, bias, pack, *rest = ctx.saved_tensors
    count = ctx.guard_count
    if ctx.needs_input_grad[1] or ctx.needs_input_grad[3]:
        raise RuntimeError("fused PET attention: unpack_indices and pack_indices take no gradient")
    grad_tokens = grad_bias = None
    if ctx.needs_input_grad[0] or ctx.needs_input_grad[2]:
        grad_tokens, grad_bias = split_pet_attention_dx(
            tokens,
            saved_qkv,
            grad_output.contiguous(),
            unpack,
            bias,
            pack,
            ctx.plans,
            ctx.scale,
            ctx.head_dim,
            list(rest[:count]),
            list(rest[count:]),
        )
        grad_tokens = grad_tokens if ctx.needs_input_grad[0] else None
        grad_bias = grad_bias if ctx.needs_input_grad[2] else None
    guard_grads = [None] * count
    return (grad_tokens, None, grad_bias, *([None] * 5), guard_grads, guard_grads)


split_pet_attention.register_autograd(_split_backward, setup_context=_split_setup_context)


# -----------------------------------
# Packed attention with edge residual
# -----------------------------------


def run_split_residual_forward(
    x: Tensor,
    residual: Tensor | None,
    unpack: Tensor,
    bias: Tensor,
    pack: Tensor,
    plans: DensePlans,
    scale: float,
    head_dim: int,
    save_qkv: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    """Project central and edge rows separately and return them with saved QKV.

    If supplied, add the residual inside the projection for the edge rows.
    The attention kernel gives unused rows zero values before projection, so
    unused edge outputs contain the output bias plus any residual. The caller
    ignores those rows.

    Parameters
    ----------
    x : torch.Tensor, shape (N + E, d_model)
        Packed token rows, with central atoms first.
    residual : torch.Tensor, shape (E, d_model), or None
        Edge residual to add to the output, or ``None`` to skip the add.
    unpack : torch.Tensor, shape (N, S)
        Int64 map from each atom's S attention slots to packed rows.
    bias : torch.Tensor, shape (N, S)
        FP32 attention bias for each atom and slot.
    pack : torch.Tensor, shape (N + E,)
        Int64 map from packed rows to flattened attention slots.
    plans : DensePlans
        Prepared projection plans and attention core selection.
    scale : float
        Multiplier for query-key dot products.
    head_dim : int
        Number of features per attention head.
    save_qkv : bool
        Whether to retain the QKV projection for backward.

    Returns
    -------
    center : torch.Tensor, shape (N, d_model)
        Projected attention output for central atoms.
    edges : torch.Tensor, shape (E, d_model)
        Projected attention output for edges, including any residual.
    saved_qkv : torch.Tensor
        QKV with shape ``(N + E, 3 * d_model)`` if saved, or ``(0, 3 * d_model)`` otherwise.
    """
    d_model = int(x.shape[1])
    _check_rows(x, d_model, "tokens")
    _check_layout(unpack, bias, pack, int(x.shape[0]))
    atoms = int(unpack.shape[0])
    if residual is not None:
        _check_rows(residual, d_model, "residual")
        if residual.shape[0] != x.shape[0] - atoms:
            raise ValueError("residual must have one row per edge row (N+E - N)")
    with torch.no_grad():
        qkv = plans.qkv(x)
        o = run_core_forward(qkv, plans.b_qkv, unpack, bias, pack, scale, head_dim, plans.core)
        kept = qkv if save_qkv else qkv.new_empty((0, 3 * d_model))
        del qkv
        center = plans.out(o[:atoms])
        rows = plans.out(o[atoms:], residual=residual)
        if plans.out_bias is not None:
            center.add_(plans.out_bias)
            rows.add_(plans.out_bias)
    return center, rows, kept


@torch.library.custom_op(
    f"{_LIB}::split_pet_attention_residual", mutates_args=(), device_types="cuda"
)
def split_pet_attention_residual(
    tokens: Tensor,
    residual: Tensor | None,
    unpack: Tensor,
    bias: Tensor,
    pack: Tensor,
    plans: int,
    save_qkv: bool,
    scale: float,
    head_dim: int,
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
) -> tuple[Tensor, Tensor, Tensor]:
    """Return the central outputs, edge outputs, and saved QKV.

    If supplied, ``residual [E, d]`` is added inside the edge output projection.
    The outputs are separate tensors so backward can use their gradients
    directly. Unused edge rows contain the output bias plus any residual, and
    attention backward gives those rows zero QKV gradients.

    Parameters
    ----------
    tokens : torch.Tensor, shape (N + E, d_model)
        Packed token rows, with central atoms first.
    residual : torch.Tensor, shape (E, d_model), or None
        Edge residual to add to the output, or ``None`` to skip the add.
    unpack : torch.Tensor, shape (N, S)
        Int64 map from each atom's S attention slots to packed rows.
    bias : torch.Tensor, shape (N, S)
        FP32 attention bias for each atom and slot.
    pack : torch.Tensor, shape (N + E,)
        Int64 map from packed rows to flattened attention slots.
    plans : int
        Handle returned by :func:`prepare_dense_plans`.
    save_qkv : bool
        Whether to retain the QKV projection for backward.
    scale : float
        Multiplier for query-key dot products.
    head_dim : int
        Number of features per attention head.
    guard_tensors : list of torch.Tensor
        Source weights and biases used to prepare the plans.
    guard_sentinels : list of torch.Tensor
        Version markers for the tensors in ``guard_tensors``.

    Returns
    -------
    center : torch.Tensor, shape (N, d_model)
        Projected attention output for central atoms.
    edges : torch.Tensor, shape (E, d_model)
        Projected attention output for edges, including any residual.
    saved_qkv : torch.Tensor
        QKV with shape ``(N + E, 3 * d_model)`` if saved, or ``(0, 3 * d_model)`` otherwise.
    """
    validate_cuda_autocast_disabled()
    check_guard_versions(guard_tensors, guard_sentinels)
    return run_split_residual_forward(
        tokens.detach(),
        None if residual is None else residual.detach().contiguous(),
        unpack,
        bias,
        pack,
        _plans(plans),
        scale,
        head_dim,
        save_qkv,
    )


@split_pet_attention_residual.register_fake
def _fake_split_pet_attention_residual(
    tokens,
    residual,
    unpack,
    bias,
    pack,
    plans,
    save_qkv,
    scale,
    head_dim,
    guard_tensors,
    guard_sentinels,
):
    _pin_plans(plans)
    atoms, width = unpack.shape[0], tokens.shape[1]
    saved = tokens.shape[0] if save_qkv else 0
    return (
        tokens.new_empty((atoms, width)),
        tokens.new_empty((tokens.shape[0] - atoms, width)),
        tokens.new_empty((saved, 3 * width)),
    )


def run_split_residual_dx(
    x: Tensor,
    qkv: Tensor,
    grad_center: Tensor,
    grad_rows: Tensor,
    unpack: Tensor,
    bias: Tensor,
    pack: Tensor,
    plans: DensePlans,
    scale: float,
    head_dim: int,
) -> tuple[Tensor, Tensor]:
    """Compute token and bias gradients from separate central and edge gradients.

    The two projections for ``dO = dY W_out`` write into their own slices of
    one output buffer. This lets backward use both gradient tensors directly
    without copying them into a packed input first.

    Parameters
    ----------
    x : torch.Tensor, shape (N + E, d_model)
        Packed token rows, with central atoms first.
    qkv : torch.Tensor
        Packed QKV, or an empty tensor to recompute it from the tokens.
    grad_center : torch.Tensor, shape (N, d_model)
        Gradient of the central atom output.
    grad_rows : torch.Tensor, shape (E, d_model)
        Gradient of the edge output.
    unpack : torch.Tensor, shape (N, S)
        Int64 map from each atom's S attention slots to packed rows.
    bias : torch.Tensor, shape (N, S)
        FP32 attention bias for each atom and slot.
    pack : torch.Tensor, shape (N + E,)
        Int64 map from packed rows to flattened attention slots.
    plans : DensePlans
        Prepared projection plans and attention core selection.
    scale : float
        Multiplier for query-key dot products.
    head_dim : int
        Number of features per attention head.

    Returns
    -------
    grad_tokens : torch.Tensor, shape (N + E, d_model)
        Gradient of the input tokens.
    grad_bias : torch.Tensor, shape (N, S)
        Gradient of the attention bias, summed over heads.
    """
    d_model = int(x.shape[1])
    atoms = int(unpack.shape[0])
    _check_rows(x, d_model, "tokens")
    _check_rows(grad_center, d_model, "grad_center")
    _check_rows(grad_rows, d_model, "grad_rows")
    if grad_center.shape[0] != atoms or grad_rows.shape[0] != x.shape[0] - atoms:
        raise ValueError("grad_center and grad_rows must have N and N+E - N rows")
    with torch.no_grad():
        if qkv.numel() == 0:
            qkv = plans.qkv(x)
        d_o = x.new_empty(x.shape)
        plans.out_t(grad_center, out=d_o[:atoms])
        plans.out_t(grad_rows, out=d_o[atoms:])
        dqkv, dbias = run_core_dx(
            qkv, plans.b_qkv, d_o, unpack, bias, pack, scale, head_dim, plans.core
        )
        del qkv, d_o
        return plans.qkv_t(dqkv), dbias


@torch.library.custom_op(
    f"{_LIB}::split_pet_attention_residual_dx", mutates_args=(), device_types="cuda"
)
def split_pet_attention_residual_dx(
    tokens: Tensor,
    saved_qkv: Tensor,
    grad_center: Tensor,
    grad_rows: Tensor,
    unpack: Tensor,
    bias: Tensor,
    pack: Tensor,
    plans: int,
    scale: float,
    head_dim: int,
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
) -> tuple[Tensor, Tensor]:
    """Return token and attention bias gradients from central and edge gradients.

    Parameters
    ----------
    tokens : torch.Tensor, shape (N + E, d_model)
        Packed token rows, with central atoms first.
    saved_qkv : torch.Tensor
        Packed QKV, or an empty tensor to recompute it from the tokens.
    grad_center : torch.Tensor, shape (N, d_model)
        Gradient of the central atom output.
    grad_rows : torch.Tensor, shape (E, d_model)
        Gradient of the edge output.
    unpack : torch.Tensor, shape (N, S)
        Int64 map from each atom's S attention slots to packed rows.
    bias : torch.Tensor, shape (N, S)
        FP32 attention bias for each atom and slot.
    pack : torch.Tensor, shape (N + E,)
        Int64 map from packed rows to flattened attention slots.
    plans : int
        Handle returned by :func:`prepare_dense_plans`.
    scale : float
        Multiplier for query-key dot products.
    head_dim : int
        Number of features per attention head.
    guard_tensors : list of torch.Tensor
        Source weights and biases used to prepare the plans.
    guard_sentinels : list of torch.Tensor
        Version markers for the tensors in ``guard_tensors``.

    Returns
    -------
    grad_tokens : torch.Tensor, shape (N + E, d_model)
        Gradient of the input tokens.
    grad_bias : torch.Tensor, shape (N, S)
        Gradient of the attention bias, summed over heads.
    """
    validate_cuda_autocast_disabled()
    check_guard_versions(guard_tensors, guard_sentinels)
    return run_split_residual_dx(
        tokens.detach(),
        saved_qkv.detach(),
        grad_center.detach().contiguous(),
        grad_rows.detach().contiguous(),
        unpack,
        bias,
        pack,
        _plans(plans),
        scale,
        head_dim,
    )


@split_pet_attention_residual_dx.register_fake
def _fake_split_pet_attention_residual_dx(
    tokens,
    saved_qkv,
    grad_center,
    grad_rows,
    unpack,
    bias,
    pack,
    plans,
    scale,
    head_dim,
    guard_tensors,
    guard_sentinels,
):
    _pin_plans(plans)
    return tokens.new_empty(tokens.shape), bias.new_empty(bias.shape)


def _residual_setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    tokens, _residual, unpack, bias, pack, plans, _save, scale, head_dim, guards, sentinels = inputs
    ctx.save_for_backward(tokens, output[2], unpack, bias, pack, *guards, *sentinels)
    ctx.mark_non_differentiable(output[2])
    ctx.plans = plans
    ctx.scale = scale
    ctx.head_dim = head_dim
    ctx.guard_count = len(guards)


def _residual_backward(
    ctx: Any, grad_center: Tensor | None, grad_rows: Tensor | None, _grad_saved: Any
) -> tuple[Any, ...]:
    tokens, saved_qkv, unpack, bias, pack, *rest = ctx.saved_tensors
    count = ctx.guard_count
    if ctx.needs_input_grad[2] or ctx.needs_input_grad[4]:
        raise RuntimeError("fused PET attention: layout.unpack / layout.pack take no gradient")
    atoms, width = unpack.shape[0], tokens.shape[1]
    if grad_center is None:
        grad_center = tokens.new_zeros((atoms, width))
    if grad_rows is None:
        grad_rows = tokens.new_zeros((tokens.shape[0] - atoms, width))
    grad_tokens = grad_bias = None
    if ctx.needs_input_grad[0] or ctx.needs_input_grad[3]:
        grad_tokens, grad_bias = split_pet_attention_residual_dx(
            tokens,
            saved_qkv,
            grad_center.contiguous(),
            grad_rows.contiguous(),
            unpack,
            bias,
            pack,
            ctx.plans,
            ctx.scale,
            ctx.head_dim,
            list(rest[:count]),
            list(rest[count:]),
        )
        grad_tokens = grad_tokens if ctx.needs_input_grad[0] else None
        grad_bias = grad_bias if ctx.needs_input_grad[3] else None
    # The residual enters the edge rows unchanged: its gradient is theirs.
    grad_residual = grad_rows if ctx.needs_input_grad[1] else None
    guard_grads = [None] * count
    return (grad_tokens, grad_residual, None, grad_bias, *([None] * 5), guard_grads, guard_grads)


split_pet_attention_residual.register_autograd(
    _residual_backward, setup_context=_residual_setup_context
)
