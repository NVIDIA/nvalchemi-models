# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host router of the fp32 hidden RMSNorm: entry 1 forward, entry 2 force-leg backward, entry 3 outer backward.

Each (D, entry, M) cell takes one backend (the table is in README.md). Destination passing: the caller allocates every
output, ``run`` writes the ones of ``entry``.
"""

import force_backward_rows
import forward_outer_ring
import forward_warp_row
import outer_split
import small_rows_backward
import torch

_MAX_ROWS = 65536
_MIN_D, _MAX_D = 128, 4096


def _check(name, t, shape):
    if t.dtype != torch.float32 or not t.is_contiguous():
        raise ValueError(
            f"rmsnorm_hidden_high_precision: {name} must be a contiguous float32 tensor"
        )
    if tuple(t.shape) != shape:
        raise ValueError(
            f"rmsnorm_hidden_high_precision: {name} must have shape {shape}, got {tuple(t.shape)}"
        )


def _check_inputs(x, g, e, dy, dyo, rstd_in, y, rstd, dx, dxo, dgo):
    if x.dim() != 2:
        raise ValueError("rmsnorm_hidden_high_precision: x must be a (M, D) tensor")
    M, D = int(x.shape[0]), int(x.shape[1])
    if D % 128 != 0 or not _MIN_D <= D <= _MAX_D:
        raise ValueError(
            f"rmsnorm_hidden_high_precision: D must be a multiple of 128 in [{_MIN_D}, {_MAX_D}], got {D}"
        )
    if M > _MAX_ROWS:
        raise ValueError(f"rmsnorm_hidden_high_precision: M must be at most {_MAX_ROWS}, got {M}")
    _check("x", x, (M, D))
    _check("g", g, (D,))
    if e == 1:
        _check("y", y, (M, D))
        _check("rstd", rstd, (M,))
    elif e == 2:
        _check("dy", dy, (M, D))
        _check("dx", dx, (M, D))
    else:
        _check("dyo", dyo, (M, D))
        _check("rstd_in", rstd_in, (M,))
        _check("dxo", dxo, (M, D))
        _check("dgo", dgo, (D,))


_SMALL_ROWS_MAX_M = (
    2048  # entry 3 up to this M: ONE launch (small_rows_backward: column CTAs on rstd_in)
)


def run(
    x,
    g,
    dy,
    dyo,
    ddx,
    ddg,
    rstd_in,
    gen_code,
    eps,
    entry,
    has_ddg,
    y,
    rstd,
    dx,
    dxo,
    dgo,
    d_dy,
    dx2,
    dg2,
):
    del gen_code
    e = int(entry)
    if e == 4:
        raise ValueError("entry 4 is not supported by this operation")
    if e not in (1, 2, 3):
        raise ValueError(f"entry {e} is not in the contract (1 fwd, 2 bwd_force, 3 bwd_outer)")
    _check_inputs(x, g, e, dy, dyo, rstd_in, y, rstd, dx, dxo, dgo)
    if x.shape[0] == 0:
        return
    epsf = float(eps)
    M, D = int(x.shape[0]), int(x.shape[1])
    dev = x.device

    if e == 3 and M <= 1536 and D not in (768, 2048):
        outer_split.launch_outer_split(x, g, dyo, rstd_in, dxo, dgo, epsf, True, True)
        return

    if e == 1 and ((D == 768 and 128 <= M < 24576) or (D == 2048 and M < 2048)):
        forward_warp_row.forward(x, g, epsf, y, rstd)
        return

    if e == 2 and small_rows_backward.supported(D, M, 2):
        small_rows_backward.launch_force(x, g, dy, rstd_in, dx, epsf, True, True)
        return

    if e == 3 and M <= _SMALL_ROWS_MAX_M and small_rows_backward.supported(D, M, 3):
        small_rows_backward.launch(x, g, dyo, rstd_in, dxo, dgo, epsf, True, True)
        return

    if e == 1:
        rpc = forward_outer_ring._small_rpc(
            D, M, forward_outer_ring.FMAX, 2 * forward_outer_ring._sm_count(dev)
        )
        forward_outer_ring._fwd_fn(D, None if rpc == forward_outer_ring._cfg(D)[1] else rpc)(
            x, g, y, rstd, M, epsf
        )
    elif e == 2:
        force_backward_rows.run(
            x,
            g,
            dy,
            dyo,
            ddx,
            ddg,
            rstd_in,
            None,
            epsf,
            2,
            has_ddg,
            y,
            rstd,
            dx,
            dxo,
            dgo,
            d_dy,
            dx2,
            dg2,
        )
    else:
        forward_outer_ring._gain_entry(dev, M, D, epsf, x, g, dyo, x, g, dxo, dxo, dgo)
