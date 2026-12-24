# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Shared trace-time helpers of the hidden RMSNorm, CuTe DSL: the fp32 global views, the streaming store with its L2
# policy, and the warp butterfly sums that small_rows_backward.py traces into its kernels.
import cutlass.cute as cute
from cutlass import Float32, Int64, const_expr

_GMEM = cute.AddressSpace.gmem
_L2HINT = True  # L2 policies: row inputs (read once) evict-first, row outputs evict-last
_EVICT_FIRST = 0x12F0000000000000
_EVICT_LAST = 0x14F0000000000000
_STORE_CS = False  # row outputs stored with .cs (streaming: evict-first in L1 / L2)


def _gview(addr, elem_off, n, align):
    """(n,) fp32 global tensor at byte address addr + 4 * elem_off, with an asserted alignment."""
    p = cute.make_ptr(Float32, addr + elem_off * 4, _GMEM, assumed_align=align)
    return cute.make_tensor(p, cute.make_layout((n,)))


def _bfly(vals, width):
    o = width // 2
    while o >= 1:
        vals = [v + cute.arch.shuffle_sync_bfly(v, offset=o) for v in vals]
        o //= 2
    return vals


def _st(o, addr, elem_off, VEC):
    """Store the (VEC,) fp32 fragment o at byte address addr + 4 * elem_off (VEC * 4-byte aligned), streaming."""
    if const_expr(_L2HINT):
        atom = cute.make_copy_atom(cute.nvgpu.CopyR2GOp(), Float32, num_bits_per_copy=32 * VEC)
        cute.copy(atom, o, _gview(addr, elem_off, VEC, 4 * VEC), cache_policy=Int64(_EVICT_LAST))
        return
    if const_expr(_STORE_CS):
        cute.arch.store(
            cute.make_ptr(Float32, addr + elem_off * 4, _GMEM, assumed_align=4 * VEC),
            o.load(),
            cop="cs",
        )
    else:
        cute.autovec_copy(o, _gview(addr, elem_off, VEC, 4 * VEC))
