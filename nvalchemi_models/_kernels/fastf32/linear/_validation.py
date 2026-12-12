# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compatibility aliases for the shared FastF32 validation API."""

from nvalchemi_models._kernels.fastf32.validation import (
    INT32_MAX as _INT32_MAX,
)
from nvalchemi_models._kernels.fastf32.validation import (
    TENSOR_ALIGNMENT as _TENSOR_ALIGNMENT,
)
from nvalchemi_models._kernels.fastf32.validation import (
    check_parameter_binding as _check_parameter_binding,
)
from nvalchemi_models._kernels.fastf32.validation import (
    is_compiler_visible_tracing as _is_compiler_visible_tracing,
)
from nvalchemi_models._kernels.fastf32.validation import (
    parameter_binding_metadata as _parameter_binding_metadata,
)
from nvalchemi_models._kernels.fastf32.validation import (
    validate_cuda_autocast_disabled as _validate_cuda_autocast_disabled,
)
from nvalchemi_models._kernels.fastf32.validation import (
    validate_flattened_address_range as _validate_flattened_address_range,
)
from nvalchemi_models._kernels.fastf32.validation import (
    validate_packed_group_range as _validate_packed_group_range,
)
from nvalchemi_models._kernels.fastf32.validation import (
    validate_tensor_alignment as _validate_tensor_alignment,
)

__all__ = (
    "_INT32_MAX",
    "_TENSOR_ALIGNMENT",
    "_check_parameter_binding",
    "_is_compiler_visible_tracing",
    "_parameter_binding_metadata",
    "_validate_cuda_autocast_disabled",
    "_validate_flattened_address_range",
    "_validate_packed_group_range",
    "_validate_tensor_alignment",
)
