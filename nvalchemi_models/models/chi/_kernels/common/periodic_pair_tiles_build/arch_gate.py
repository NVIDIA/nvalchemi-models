# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cutlass.cute as cute
import torch

NO_PDL = NO_CLUSTER = bool(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 9)


def gdc_wait():
    if not NO_PDL:
        cute.arch.griddepcontrol_wait()


def gdc_launch_dependents():
    if not NO_PDL:
        cute.arch.griddepcontrol_launch_dependents()


NO_VEC_ATOMIC = NO_PDL


def atomic_add_vec(ptr, rv, scope=None):
    """Add the fp32 register vector ``rv`` (a ``(n,)`` rmem tensor) to the ``n`` consecutive fp32 at ``ptr``: ONE vector atomic where the hardware has it, ``n`` scalar atomics on Ampere."""
    kw = {} if scope is None else {"scope": scope}
    if NO_VEC_ATOMIC:
        for j in range(cute.size(rv)):
            cute.arch.atomic_add(ptr + j, rv[j], **kw)
    else:
        cute.arch.atomic_add(ptr, rv.load(), **kw)


NO_L2_PREFETCH = NO_PDL


def prefetch_l2(ptr, **kw):
    if not NO_L2_PREFETCH:
        cute.arch.prefetch(ptr, **kw)
