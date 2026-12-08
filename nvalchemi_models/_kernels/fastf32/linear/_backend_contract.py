# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model-neutral metadata for one complete architecture-native linear backend."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BackendSpec:
    """Grouped-GEMM module and runtime name for one CUDA architecture."""

    name: str
    capability: tuple[int, int]
    grouped_gemm_module: str
    grouped_gemm_runtime_name: str
    persistent_cta_caps: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        """Validate the deliberately small, model-neutral contract."""
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("backend name must be a non-empty string")
        if (
            not isinstance(self.capability, tuple)
            or len(self.capability) != 2
            or any(
                isinstance(value, bool) or not isinstance(value, int) or value < 0
                for value in self.capability
            )
        ):
            raise ValueError("capability must be a pair of non-negative integers")
        if not isinstance(self.grouped_gemm_module, str) or not self.grouped_gemm_module:
            raise ValueError("grouped_gemm_module must be a non-empty string")
        if (
            not isinstance(self.grouped_gemm_runtime_name, str)
            or not self.grouped_gemm_runtime_name
        ):
            raise ValueError("grouped_gemm_runtime_name must be a non-empty string")
        if (
            not isinstance(self.persistent_cta_caps, tuple)
            or not self.persistent_cta_caps
            or any(
                not isinstance(item, tuple)
                or len(item) != 2
                or any(isinstance(value, bool) or not isinstance(value, int) for value in item)
                or item[0] <= 0
                or item[1] <= 0
                for item in self.persistent_cta_caps
            )
        ):
            raise ValueError("persistent_cta_caps must contain positive (block_k, maximum) pairs")
        block_ks = tuple(block_k for block_k, _ in self.persistent_cta_caps)
        if len(set(block_ks)) != len(block_ks):
            raise ValueError("persistent_cta_caps must contain each block_k once")

    def maximum_persistent_cta_cap(self, block_k: int) -> int:
        """Return the architecture resource limit for one K tile size."""
        for candidate, maximum in self.persistent_cta_caps:
            if candidate == block_k:
                return maximum
        raise ValueError(f"backend {self.name!r} does not support block_k={block_k}")


__all__ = ["BackendSpec"]
