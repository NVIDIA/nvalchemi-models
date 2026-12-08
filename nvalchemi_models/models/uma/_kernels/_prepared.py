# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Private preparation bridge for UMA's custom frozen weight layouts.

The shared public linear factories do not accept canonical guard sources or
prepare Conv1's Gaussian packs. Reuse their complete preparation and guarding
implementations here; public operand and schedule APIs handle shared plans.
The raw launcher is used only inside UMA's guarded opaque post-reduce ops.
"""

# ruff: noqa: F401 - internal aliases deliberately remain outside the public API.

from nvalchemi_models._kernels.fastf32.linear._dispatch import (
    _run_prepared_direction as run_prepared_direction,
)
from nvalchemi_models._kernels.fastf32.linear.plan import (
    _CallCounters as CallCounters,
)
from nvalchemi_models._kernels.fastf32.linear.plan import (
    _custom_op_guard_state as custom_op_guard_state,
)
from nvalchemi_models._kernels.fastf32.linear.plan import (
    _expand_block_diagonal_matrices as expand_block_diagonal_matrices,
)
from nvalchemi_models._kernels.fastf32.linear.plan import (
    _finish_grouped_linear_preparation as finish_grouped_linear_preparation,
)
from nvalchemi_models._kernels.fastf32.linear.plan import (
    _prepare_weight_pack as prepare_weight_pack,
)
from nvalchemi_models._kernels.fastf32.linear.plan import (
    _PreparedWeightPack as PreparedWeightPack,
)
from nvalchemi_models._kernels.fastf32.linear.plan import (
    _TensorGuard as TensorGuard,
)
from nvalchemi_models._kernels.fastf32.linear.plan import (
    _validate_block_k as validate_block_k,
)

__all__ = ()
