# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""cuEquivariance configuration used to construct native equivariant modules."""

from __future__ import annotations

import dataclasses

import cuequivariance as cue
import torch

__all__ = (
    "CueqConfig",
    "make_cueq_config",
)


@dataclasses.dataclass
class CueqConfig:
    """Runtime settings for constructing cuEquivariance modules.

    This dataclass collects every choice that affects how equivariant operations
    are built: the irreps memory layout, the compute dtypes, the per-operation
    kernel methods, and the tensor-product bucketing strategy used to stabilize
    kernel shapes under ``torch.compile``.

    Attributes
    ----------
    layout : str or cuequivariance layout
        Irreps memory layout. Set as the string ``"ir_mul"`` and resolved in
        :meth:`__post_init__` to the corresponding cuEquivariance layout object.
    layout_str : str
        String form of the layout, preserved after ``layout`` is resolved.
    group : type
        Equivariance group; :class:`cuequivariance.O3` by default.
    dtype : torch.dtype
        Parameter/output dtype of the modules.
    math_dtype : torch.dtype
        Accumulation dtype used inside kernels.
    spherical_harmonics_method, tensor_product_method,
    fully_connected_tensor_product_method, symmetric_contraction_method,
    linear_method : str
        Kernel implementation selectors for the respective operations.
    tensor_product_bucketing_enabled : bool
        Pad the tensor-product node (``num_atoms``) dimension to multiples of
        ``tensor_product_bucket_size`` so cuEquivariance does not recompile its
        kernels for every distinct ``num_atoms``.
    tensor_product_bucket_size : int
        Bucket granularity (must be ``>= 1``).
    tensor_product_always_pad : bool
        Always add at least one bucket of padding, guaranteeing a dynamic shape.

    Raises
    ------
    ValueError
        If ``tensor_product_bucket_size`` is less than 1.

    """

    layout: str = "ir_mul"
    layout_str: str = "ir_mul"
    group: type = cue.O3
    dtype: torch.dtype = torch.float32
    math_dtype: torch.dtype = torch.float32
    spherical_harmonics_method: str = "uniform_1d"
    tensor_product_method: str = "uniform_1d"
    tensor_product_bucketing_enabled: bool = True
    tensor_product_bucket_size: int = 64
    tensor_product_always_pad: bool = True
    fully_connected_tensor_product_method: str = "naive"
    symmetric_contraction_method: str = "uniform_1d"
    linear_method: str = "naive"

    def __post_init__(self) -> None:
        """Validate the bucket size and resolve ``layout`` to a cuEquivariance layout."""
        if self.tensor_product_bucket_size < 1:
            raise ValueError("tensor_product_bucket_size must be >= 1")
        self.layout_str = self.layout
        self.layout = getattr(cue, self.layout)


def make_cueq_config(
    dtype: torch.dtype, *, layout: str = "ir_mul", group: type = cue.O3
) -> CueqConfig:
    """Build the standard :class:`CueqConfig` used by nvalchemi_models models.

    Returns a config with the nvalchemi_models defaults (``ir_mul`` layout, ``float32`` math
    dtype, tensor-product bucketing enabled) and the parameter ``dtype`` applied
    to the modules.

    Parameters
    ----------
    dtype : torch.dtype
        Desired parameter/output dtype for the equivariant modules.
    layout : {"ir_mul", "mul_ir"}, default "ir_mul"
        Irrep component layout. ``"ir_mul"`` is the default; ``"mul_ir"``
        groups components by multiplicity.
    group : type, default cue.O3
        cuEquivariance symmetry group used to construct descriptors.

    Returns
    -------
    CueqConfig
        A fully initialized configuration.

    """
    return CueqConfig(
        layout=layout,
        layout_str=layout,
        group=group,
        dtype=dtype,
        math_dtype=torch.float32,
        spherical_harmonics_method="uniform_1d",
        tensor_product_method="uniform_1d",
        tensor_product_bucketing_enabled=True,
        tensor_product_bucket_size=64,
        tensor_product_always_pad=True,
        fully_connected_tensor_product_method="naive",
        symmetric_contraction_method="uniform_1d",
        linear_method="naive",
    )
