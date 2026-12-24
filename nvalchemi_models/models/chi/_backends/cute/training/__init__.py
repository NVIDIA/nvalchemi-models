# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Training routes on the CuTe kernels: the fused twice-differentiable norms and the other optional training replacements."""

from nvalchemi_models.models.chi._kernels import (
    _training_operations,  # noqa: F401  (registers the training kernel specs)
)
