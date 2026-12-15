# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep the earlier FP16x3 linear imports available."""

from nvalchemi_models._kernels.fastf32.linear.fp16x3 import (
    FP16x3Linear,
    fp16x3_unsupported_reason,
)

__all__ = ("FP16x3Linear", "fp16x3_unsupported_reason")
