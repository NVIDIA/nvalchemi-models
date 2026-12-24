# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Per-arch launch switches of the fused RMSNorm kernels. Ampere (cc < 9) has no griddepcontrol (PDL) and no thread-block
# clusters / DSMEM; the Hopper / Blackwell traces are unchanged (both switches False there). A hardware constant, fixed at
# import (the registry loads the bundle on first use, on the device it runs on).
import cutlass.cute as cute
import torch

NO_PDL = NO_CLUSTER = bool(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 9)


def gdc_wait():
    if not NO_PDL:
        cute.arch.griddepcontrol_wait()


def gdc_launch_dependents():
    if not NO_PDL:
        cute.arch.griddepcontrol_launch_dependents()


# sm_80 has no vector float atomics (``red.global.add.v4.f32`` is sm_90+): there the same values are added by scalar float atomics (only the
# add order across threads differs; the gain gradient is an atomic accumulation on every arch). A trace-time constant like NO_PDL.
NO_VEC_ATOMIC = NO_PDL


def atomic_add_vec(ptr, rv, scope=None):
    """Add the fp32 register vector ``rv`` (a ``(n,)`` rmem tensor) to the ``n`` consecutive fp32 at ``ptr``: ONE vector atomic where the
    hardware has it, ``n`` scalar atomics on Ampere."""
    kw = {} if scope is None else {"scope": scope}
    if NO_VEC_ATOMIC:
        for j in range(cute.size(rv)):
            cute.arch.atomic_add(ptr + j, rv[j], **kw)
    else:
        cute.arch.atomic_add(ptr, rv.load(), **kw)


# sm_80: the L2 prefetch op is not supported there (the gain-gradient zero kernels, A100). A prefetch is a
# cache HINT with no semantic effect, so Ampere skips it. A trace-time constant like NO_PDL.
NO_L2_PREFETCH = NO_PDL


def prefetch_l2(ptr, **kw):
    if not NO_L2_PREFETCH:
        cute.arch.prefetch(ptr, **kw)
