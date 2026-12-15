# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP32-emulating tensor-core matmuls for frozen PET inference.

``apply_matmul_precision`` returns a frozen copy of a model whose eligible
``nn.Linear`` layers run on tensor cores while keeping FP32-level accuracy:

- ``"bf16x6"``: nvalchemi_models FastF32 (each FP32 value split into three
  BF16 parts, six products), sm80 and sm90, widths divisible by 128.
- ``"fp16x3"``: FP16x3 (two power-of-two-scaled FP16 parts, three products at
  the FP16 rate), per-architecture backends (sm80, sm90; sm120 opt-in),
  widths divisible by 32. SwiGLU ``PETFeedForward`` blocks also become
  ``FP16x3GatedFeedForward`` (the sigmoid gate and its gradient run in the
  backend's GEMM output operations; ``fp16x3_swiglu=False`` keeps two ``FP16x3Linear``).
  With ``fp16x3_residual=True``, Pre-LN transformer stacks fuse residual adds
  and write the next layer's token buffer directly. Folded combinations use
  the same option to fuse their residual and write in edge order.

Ineligible layers (for example width-1 output heads or ``Linear(4, d)``)
stay FP32 and are listed with the reason. Unsupported hardware raises; there
is no silent fallback. State-dict keys are unchanged. The result supports
energies and first derivatives (forces, stress) only.

``fused`` additionally replaces attention blocks with optimized split execution
before the Linear swap, on the device's registered backend (``"attention"``:
:mod:`nvalchemi_models.models.pet._kernels.attention`). Feed-forward blocks have no fused
kernel: with ``"fp16x3"`` their SwiGLU runs in the GEMM output operations instead,
which measured faster than a fused FFN kernel on H100, A100 and RTX PRO 6000.
Linears inside an optimized attention block keep their FP32 source weights;
the block prepares its own projection plans, so these Linears are not swapped again.

``fold`` first applies the exact inference rewrites of
:mod:`nvalchemi_models.models.pet._folding` (folded edge tokens and pairwise combination), so the
folded Linears are then fused or swapped like any other. Folded models do not
keep the canonical state-dict keys.
"""

from __future__ import annotations

__all__ = (
    "FASTF32_DEFAULTS_BY_ARCH",
    "FusedBlock",
    "MatmulPrecision",
    "PrecisionReport",
    "apply_matmul_precision",
    "fastf32_defaults",
)

import copy
from dataclasses import dataclass, field
from typing import Literal

import torch
from torch import nn

from nvalchemi_models.models.pet._kernels._backends import (
    FASTF32_DEFAULTS_BY_ARCH,
    fastf32_defaults,
)

MatmulPrecision = Literal["fp32", "bf16x6", "fp16x3"]

_BF16X6_ARCHES = ((8, 0), (9, 0))
_BF16X6_WIDTH = 128


@dataclass(frozen=True)
class PrecisionReport:
    """Which layers a precision scheme replaced, and why others were kept."""

    scheme: MatmulPrecision
    swapped: tuple[str, ...] = ()
    skipped: dict[str, str] = field(default_factory=dict)
    fused: tuple[str, ...] = ()
    folded: tuple[str, ...] = ()
    #: SwiGLU feed-forward blocks on FP16x3 GEMMs with SwiGLU output operations.
    swiglu: tuple[str, ...] = ()
    #: Transformer stacks and folded combinations whose residual adds run in the
    #: FP16x3 GEMM output operations.
    residual: tuple[str, ...] = ()

    def summary(self) -> str:
        lines = [f"{self.scheme}: {len(self.swapped)} Linear layers swapped"]
        if self.folded:
            lines.append(f"  folded: {', '.join(self.folded)}")
        if self.fused:
            lines.append(f"  fused blocks: {len(self.fused)}")
        if self.swiglu:
            lines.append(f"  FP16x3 fused SwiGLU FFNs: {len(self.swiglu)}")
        if self.residual:
            lines.append(f"  FP16x3 fused residual blocks: {len(self.residual)}")
        lines += [f"  kept FP32 {name}: {reason}" for name, reason in self.skipped.items()]
        return "\n".join(lines)


def _bf16x6_unsupported_reason(device: torch.device) -> str | None:
    capability = torch.cuda.get_device_capability(device)
    if capability not in _BF16X6_ARCHES:
        return f"FastF32 BF16x6 needs sm80 or sm90, got sm{capability[0]}{capability[1]}"
    try:
        from nvalchemi_models._kernels.fastf32 import linear  # noqa: F401
    except Exception as error:  # pragma: no cover - optional dependency
        return f"nvalchemi_models FastF32 is unavailable: {error}"
    return None


def _eligibility(module: nn.Linear, scheme: MatmulPrecision) -> str | None:
    """Return why ``module`` stays FP32 under ``scheme``, or ``None`` if it is swapped."""
    if type(module) is not nn.Linear:
        return f"not exactly nn.Linear ({type(module).__name__})"
    multiple = _BF16X6_WIDTH if scheme == "bf16x6" else 32
    if module.in_features % multiple or module.out_features % multiple:
        return f"({module.in_features} -> {module.out_features}) not divisible by {multiple}"
    return None


def _frozen_copy(model: nn.Module) -> nn.Module:
    """Return an eval-mode copy with frozen parameters, leaving ``model`` untouched."""
    if hasattr(model, "export_construction"):
        # Native models rebuild from their construction record (they do not
        # deepcopy); the copy owns new parameter storage.
        device = next(model.parameters()).device
        copied = type(model).from_construction(
            model.export_construction(), device=device, validate_inputs=model.validate_inputs
        )
        copied.load_state_dict(model.state_dict())
    else:
        copied = copy.deepcopy(model)
    return copied.eval().requires_grad_(False)


FusedBlock = Literal["attention"]


def _apply_fp16x3_swiglu(model: nn.Module) -> list[str]:
    """Replace supported SwiGLU ``PETFeedForward`` blocks with fused output operations.

    PET's ``"swiglu"`` is the sigmoid-gated block (``value * sigmoid(gate)``).
    """
    from nvalchemi_models._kernels.fastf32.fp16x3.gated_feed_forward import (
        FP16x3GatedFeedForward,
        fp16x3_swiglu_unsupported_reason,
    )
    from nvalchemi_models.models.pet._layers import PETFeedForward

    targets = [
        (name, module)
        for name, module in model.named_modules()
        if type(module) is PETFeedForward
        and module.activation == "swiglu"
        and type(module.w_in) is nn.Linear
        and type(module.w_out) is nn.Linear
        and fp16x3_swiglu_unsupported_reason(
            module.w_out.out_features, module.w_out.in_features, module.w_in.weight.device
        )
        is None
    ]
    for name, module in targets:
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        block = FP16x3GatedFeedForward.from_linears(module.w_in, module.w_out, "sigmoid")
        setattr(parent, child, block)
    return [name for name, _ in targets]


def _apply_fp16x3_residual(model: nn.Module) -> list[str]:
    """Fuse Pre-LN transformer residual adds into GEMM output operations, in place.

    A ``PETTransformer`` whose layers are all Pre-LN with feed-forward blocks
    that add a residual in their output GEMM opts into the fused schedule.
    A folded combination uses a mapped write to add its residual and restore
    edge order in the same GEMM.
    """
    from nvalchemi_models.models.pet._folding import FoldedCombination
    from nvalchemi_models.models.pet._layers import PETTransformer

    targets = [
        (name, module)
        for name, module in model.named_modules()
        if type(module) is PETTransformer
        and len(module.layers) > 0
        and all(
            layer.transformer_type == "pre_ln"
            and getattr(layer.mlp, "supports_fused_output", False)
            for layer in module.layers
        )
    ]
    for _, module in targets:
        module.fuse_residuals = True
    combinations = [
        (name, module)
        for name, module in model.named_modules()
        if type(module) is FoldedCombination and hasattr(module.output_linear, "_forward_mapped")
    ]
    for _, module in combinations:
        module.fused_residual = True
    return [name for name, _ in targets + combinations]


def _apply_fused(
    model: nn.Module, fused: tuple[FusedBlock, ...], options: dict, scheme: MatmulPrecision
) -> list[str]:
    """Replace the requested blocks in place; return their module paths."""
    paths: list[str] = []
    for block in fused:
        if block == "attention":
            from nvalchemi_models.models.pet._kernels.attention import apply_fused_attention
            from nvalchemi_models.models.pet._kernels.attention._ops import GEMM_SCHEMES

            attention_options = dict(options.get("attention", {}))
            if attention_options.get("gemm") is None and scheme in GEMM_SCHEMES:
                attention_options["gemm"] = scheme
            paths += apply_fused_attention(model, **attention_options)
        else:
            raise ValueError(f"unknown fused block {block!r}")
    return paths


def apply_matmul_precision(
    model: nn.Module,
    scheme: MatmulPrecision,
    *,
    fastf32_options: dict | None = None,
    fused: tuple[FusedBlock, ...] = (),
    fused_options: dict | None = None,
    fold: bool | tuple[str, ...] = False,
    fp16x3_swiglu: bool = True,
    fp16x3_residual: bool = False,
) -> tuple[nn.Module, PrecisionReport]:
    """Return a frozen inference copy of ``model`` using ``scheme`` for its Linears.

    Parameters
    ----------
    model : torch.nn.Module
        FP32 model on one CUDA device. It is not modified.
    scheme : {"fp32", "bf16x6", "fp16x3"}
        Matmul precision. ``"fp32"`` returns a frozen copy unchanged.
    fastf32_options : dict or None, optional
        Keyword arguments for ``FastF32Linear.from_linear`` with ``"bf16x6"``.
        ``None`` uses the repo defaults for the device's architecture
        (:func:`fastf32_defaults`; FastF32's own where none are tuned);
        ``{}`` uses FastF32's own.
    fused : tuple of {"attention"}, optional
        Attention blocks to replace with optimized split execution first, on
        the device's registered backend. Works with any ``scheme``.
    fused_options : dict or None, optional
        Per-block keyword arguments, e.g. ``{"attention": {"save_qkv": False}}``.
    fold : bool or tuple of str, optional
        Apply exact inference folding (:mod:`nvalchemi_models.models.pet._folding`) to a
        ``PETModel`` before fusing and swapping. ``True`` applies every
        rewrite, and a tuple selects ``"edge_tokens"`` or ``"combination"``.
        Off by default.
    fp16x3_swiglu : bool, optional
        With ``"fp16x3"``, run each SwiGLU ``PETFeedForward`` as
        ``FP16x3GatedFeedForward`` (SwiGLU in the GEMM
        output operations of the device's backend). On by default; ignored elsewhere.
    fp16x3_residual : bool, optional
        With ``"fp16x3"``, add the residuals of Pre-LN transformer stacks whose
        feed-forward blocks are FP16x3 gated blocks in the output GEMMs.
        Off by default; ignored elsewhere.

    Returns
    -------
    model : torch.nn.Module
        Eval-mode copy with frozen parameters and replaced layers.
    report : PrecisionReport
        Swapped layer names and the reason each other Linear stayed FP32.

    Raises
    ------
    RuntimeError
        If the device cannot run ``scheme``, or no layer was eligible.
    """
    if getattr(model, "_inference_folding", None) is not None:
        raise ValueError("model is already folded; pass fold= with the canonical model instead")
    prepared = _frozen_copy(model)
    folded: tuple[str, ...] = ()
    if fold:
        from nvalchemi_models.models.pet._folding import FOLDING_REWRITES, fold_inference_weights_

        rewrites = FOLDING_REWRITES if fold is True else tuple(fold)
        fold_inference_weights_(prepared, rewrites)
        folded = rewrites
    fused_paths = tuple(_apply_fused(prepared, tuple(fused), fused_options or {}, scheme))
    if scheme == "fp32":
        return prepared, PrecisionReport(scheme, fused=fused_paths, folded=folded)
    device = next(prepared.parameters()).device
    if device.type != "cuda":
        raise RuntimeError(f"{scheme} needs a CUDA model, got {device}")
    if scheme == "bf16x6":
        reason = _bf16x6_unsupported_reason(device)
        if reason is not None:
            raise RuntimeError(reason)
        from nvalchemi_models._kernels.fastf32.linear import FastF32Linear

        options = fastf32_defaults(device) if fastf32_options is None else fastf32_options

        def convert(module: nn.Linear) -> nn.Module:
            return FastF32Linear.from_linear(module, **options)
    elif scheme == "fp16x3":
        from nvalchemi_models._kernels.fastf32.fp16x3 import FP16x3Linear, fp16x3_unsupported_reason

        reason = fp16x3_unsupported_reason(device)
        if reason is not None:
            raise RuntimeError(reason)
        convert = FP16x3Linear.from_linear
    else:
        raise ValueError(f"unknown matmul precision {scheme!r}")
    swiglu_paths: tuple[str, ...] = ()
    if scheme == "fp16x3" and fp16x3_swiglu:
        swiglu_paths = tuple(_apply_fp16x3_swiglu(prepared))

    swapped: list[str] = []
    skipped: dict[str, str] = {}
    # Collect first so replacements do not disturb the traversal.
    linears = [
        (name, module) for name, module in prepared.named_modules() if isinstance(module, nn.Linear)
    ]
    for name, module in linears:
        if any(name.startswith(p + ".") for p in swiglu_paths):
            continue  # packed by FP16x3GatedFeedForward
        inside = next((p for p in fused_paths if name.startswith(p + ".")), None)
        reason = f"inside fused block {inside}" if inside else _eligibility(module, scheme)
        if reason is not None:
            skipped[name] = reason
            continue
        parent_name, _, child = name.rpartition(".")
        parent = prepared.get_submodule(parent_name) if parent_name else prepared
        setattr(parent, child, convert(module))
        swapped.append(name)
    if not swapped:
        raise RuntimeError(f"{scheme}: no eligible Linear layers")
    residual_paths: tuple[str, ...] = ()
    if scheme == "fp16x3" and fp16x3_residual:
        residual_paths = tuple(_apply_fp16x3_residual(prepared))
    return prepared, PrecisionReport(
        scheme, tuple(swapped), skipped, fused_paths, folded, swiglu_paths, residual_paths
    )
