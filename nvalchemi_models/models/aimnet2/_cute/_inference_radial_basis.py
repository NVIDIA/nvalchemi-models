# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shifted Gaussian basis and radial derivative for the paired CuTe adjoints."""

from __future__ import annotations

import math

import cutlass
import cutlass.cute.math as cmath
from cutlass import cute


@cute.jit
def _basis_terms(distance, center, width, cutoff):
    """Return the cosine-enveloped basis value and its distance derivative."""
    zero = cutlass.Float32(0.0)
    value = zero
    first = zero
    if distance < cutoff:
        delta = distance - center
        gaussian = cmath.exp(-width * delta * delta)
        theta = cutlass.Float32(math.pi) * distance / cutoff
        cosine = cmath.cos(theta)
        sine = cmath.sin(theta)
        envelope = cutlass.Float32(0.5) * (cosine + cutlass.Float32(1.0))
        envelope_prime = -cutlass.Float32(0.5) * cutlass.Float32(math.pi) * sine / cutoff
        gaussian_prime_scale = -cutlass.Float32(2.0) * width * delta
        value = gaussian * envelope
        first = gaussian * (gaussian_prime_scale * envelope + envelope_prime)
    return value, first
