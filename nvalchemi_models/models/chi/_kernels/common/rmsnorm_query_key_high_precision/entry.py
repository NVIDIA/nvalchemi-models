# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Entry of the fp32 query / key RMSNorm (``rmsnorm_query_key_high_precision``): one backend per entry. The row kernels
(``row_kernels``) serve the forward (1) and the force-leg backward (2), the persistent gain-gradient kernel
(``gain_gradient_kernels``) the outer backward (3); the double backward is the op ``rmsnorm_double_backward_high_precision``."""

import gain_gradient_kernels as gain
import row_kernels as rows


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
    # One backend per entry: the row kernels (rows) for the forward / force-leg backward, the static + dynamic
    # persistent gain kernels (gain) for the outer backward's gain gradient.
    args = (x, g, dy, dyo, ddx, ddg)
    outs = (y, rstd, dx, dxo, dgo, d_dy, dx2, dg2)
    e = int(entry)
    if e == 4:
        raise ValueError(
            "entry 4 (the double backward) is the op rmsnorm_double_backward_high_precision"
        )
    if e not in (1, 2, 3):
        raise ValueError(f"entry {e} is not in the contract (1 fwd, 2 bwd_force, 3 bwd_outer)")
    impl = gain if e == 3 else rows
    impl.run(*args, rstd_in, gen_code, eps, e, has_ddg, *outs)
