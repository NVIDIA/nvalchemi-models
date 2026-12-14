# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reusable UMA operations, independent of the native model interface.

Exports are cached aliases to the existing implementations, including their
matched first adjoints. Importing this namespace or a geometry specification
does not load PyTorch, the native UMA model, or CuTe. Resolving an operation
loads its PyTorch host interface; device kernels load when the operation runs.

Preparation expects the existing frozen FP32 weight layouts. Architecture and
geometry support are unchanged: exporting an operation does not extend them.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from nvalchemi_models.models.uma._kernels.conv1 import (
        PreparedUMASConv1,
        UMASConv1RuntimeInfo,
        prepare_uma_conv1,
    )
    from nvalchemi_models.models.uma._kernels.dual_radial_w1 import (
        DualRadialW1RuntimeInfo,
        PreparedUMADualRadialW1,
        prepare_uma_dual_radial_w1,
    )
    from nvalchemi_models.models.uma._kernels.edge_degree import (
        edge_degree_segmented_backward_op,
        edge_degree_segmented_op,
    )
    from nvalchemi_models.models.uma._kernels.grouped_mole import (
        apply_uma_grouped_mole,
        build_route_row_schedule_device,
        prepare_uma_grouped_mole,
    )
    from nvalchemi_models.models.uma._kernels.post_reduce import (
        PreparedUMASPostReduceConv2,
        prepare_uma_post_reduce_conv2,
    )
    from nvalchemi_models.models.uma._kernels.radial_element_partials import PreparedElementPartials
    from nvalchemi_models.models.uma._kernels.radial_wigner import (
        PreparedRadialWigner,
        RadialWignerInput,
    )
    from nvalchemi_models.models.uma._kernels.spec import (
        UMA_M,
        UMA_S,
        UMASpec,
        get_uma_spec,
        resolve_uma_spec,
    )
    from nvalchemi_models.models.uma._kernels.wigner_conv1 import (
        uma_wigner_conv1,
        uma_wigner_conv1_backward_direct,
    )

__all__ = (
    "DualRadialW1RuntimeInfo",
    "PreparedElementPartials",
    "PreparedRadialWigner",
    "PreparedUMADualRadialW1",
    "PreparedUMASConv1",
    "PreparedUMASPostReduceConv2",
    "RadialWignerInput",
    "UMA_M",
    "UMA_S",
    "UMASConv1RuntimeInfo",
    "UMASpec",
    "apply_uma_grouped_mole",
    "build_route_row_schedule_device",
    "edge_degree_segmented_backward_op",
    "edge_degree_segmented_op",
    "get_uma_spec",
    "prepare_uma_conv1",
    "prepare_uma_dual_radial_w1",
    "prepare_uma_grouped_mole",
    "prepare_uma_post_reduce_conv2",
    "resolve_uma_spec",
    "uma_wigner_conv1",
    "uma_wigner_conv1_backward_direct",
)

_EXPORT_MODULES = {
    "DualRadialW1RuntimeInfo": "dual_radial_w1",
    "PreparedElementPartials": "radial_element_partials",
    "PreparedRadialWigner": "radial_wigner",
    "PreparedUMADualRadialW1": "dual_radial_w1",
    "PreparedUMASConv1": "conv1",
    "PreparedUMASPostReduceConv2": "post_reduce",
    "RadialWignerInput": "radial_wigner",
    "UMA_M": "spec",
    "UMA_S": "spec",
    "UMASConv1RuntimeInfo": "conv1",
    "UMASpec": "spec",
    "apply_uma_grouped_mole": "grouped_mole",
    "build_route_row_schedule_device": "grouped_mole",
    "edge_degree_segmented_backward_op": "edge_degree",
    "edge_degree_segmented_op": "edge_degree",
    "get_uma_spec": "spec",
    "prepare_uma_conv1": "conv1",
    "prepare_uma_dual_radial_w1": "dual_radial_w1",
    "prepare_uma_grouped_mole": "grouped_mole",
    "prepare_uma_post_reduce_conv2": "post_reduce",
    "resolve_uma_spec": "spec",
    "uma_wigner_conv1": "wigner_conv1",
    "uma_wigner_conv1_backward_direct": "wigner_conv1",
}


def __getattr__(name: str) -> Any:
    """Resolve one supported operation without wrapping its call path."""
    if name not in _EXPORT_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(f"nvalchemi_models.models.uma._kernels.{_EXPORT_MODULES[name]}")
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Include lazy exports in interactive discovery."""
    return sorted(set(globals()) | set(__all__))
