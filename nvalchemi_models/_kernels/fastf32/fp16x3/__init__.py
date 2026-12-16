# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP16x3 FP32-emulating GEMM and Linear on tensor cores.

Layout:

- ``packed_weights``: architecture-independent FP16 hi/lo planes and scales.
- ``../_backend_contract``: GEMM and gated output declarations.
- ``_backends``: registry and device dispatch using ``sm*/backend.py``.
- ``../linear/fp16x3``: frozen linear module and PyTorch custom ops.
- ``gated_feed_forward``: frozen gated feed-forward module and PyTorch custom ops.
- ``../common``: shared output operations, gate activations, and mma.sync kernels.
- ``../sm90``: Hopper WGMMA kernels and their gated output operations.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from nvalchemi_models._kernels.fastf32.fp16x3._backends import (
        fp16x3_unsupported_reason,
        gemm_fp16x3,
    )
    from nvalchemi_models._kernels.fastf32.fp16x3.packed_weights import pack_fp16x3_weights
    from nvalchemi_models._kernels.fastf32.linear.fp16x3 import FP16x3Linear

__all__ = ("FP16x3Linear", "fp16x3_unsupported_reason", "gemm_fp16x3", "pack_fp16x3_weights")

_EXPORT_MODULES = {
    "FP16x3Linear": "..linear.fp16x3",
    "fp16x3_unsupported_reason": "._backends",
    "gemm_fp16x3": "._backends",
    "pack_fp16x3_weights": ".packed_weights",
}


def __getattr__(name: str) -> Any:
    """Load FP16x3 exports after the architecture declarations are ready."""
    module = _EXPORT_MODULES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value
