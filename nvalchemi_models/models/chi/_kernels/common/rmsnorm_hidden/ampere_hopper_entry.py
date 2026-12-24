# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Entry of the bf16-backbone hidden RMSNorm (``rmsnorm_hidden``) on this architecture.

``run`` takes the op's 19-argument contract, ``run(x, g, dy, dyo, ddx, ddg, rstd_in, gen_code, eps, entry, has_ddg, y, rstd, dx, dxo,
dgo, d_dy, dx2, dg2)`` with ``x`` of shape ``(M, D)``, and serves entries 1-4 (forward, force-leg backward, outer backward, double
backward). The kernel file takes rank-3 ``(M, 1, D)`` views and no placeholder slots, so this module maps the contract onto it:
the placeholders of an entry's unused slots are dropped (zero-size tensors are passed instead) and the real tensors are viewed
``(M, 1, D)`` over the same storage. Other entries raise ``ValueError``."""

import rmsnorm_hidden_row_kernels as _kernels
import torch


def _problem_call(x, g, dy, ddx, ddg, rstd_in, eps, e, hd, y, rstd, dx, dxo, dgo, d_dy, dx2, dg2):
    """The contract's arguments -> the kernel's ``(M, 1, D)`` call with zero-size tensors for the entry's unused slots."""
    _, d = x.shape
    dev = x.device
    bf, f32 = torch.bfloat16, torch.float32

    def v(t):
        # (M, D) -> (M, 1, D), same storage; detached: the kernel exports tensors through dlpack, which refuses a tensor that
        # requires grad (autograd Function inputs keep the flag)
        return t.detach().unsqueeze(1)

    def e3(dt):
        return torch.empty((0, 1, d), dtype=dt, device=dev)

    e2 = torch.empty((0, 1), dtype=f32, device=dev)
    z = torch.empty((0,), dtype=f32, device=dev)
    args = dict(
        dy=e3(bf),
        ddx=e3(f32),
        rstd=e2,
        y=e3(bf),
        rstd_o=e2,
        dx=e3(f32),
        dxo=e3(f32),
        dgo=z,
        d_dy=e3(bf),
        dx2=e3(f32),
        dg2=z,
    )
    if e == 1:
        args.update(y=v(y), rstd_o=v(rstd))
    elif e == 2:
        args.update(dy=v(dy), rstd=v(rstd_in), dx=v(dx))
    elif e == 3:
        args.update(dy=v(dy), rstd=v(rstd_in), dxo=v(dxo), dgo=dgo.detach())
    else:
        args.update(
            dy=v(dy), ddx=v(ddx), rstd=v(rstd_in), d_dy=v(d_dy), dx2=v(dx2), dg2=dg2.detach()
        )
    _kernels.run(
        v(x),
        g.detach(),
        args["dy"],
        args["ddx"],
        ddg.detach(),
        args["rstd"],
        float(eps),
        e,
        hd,
        args["y"],
        args["rstd_o"],
        args["dx"],
        args["dxo"],
        args["dgo"],
        args["d_dy"],
        args["dx2"],
        args["dg2"],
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
    e = int(entry)
    if not 1 <= e <= 4:
        raise ValueError(
            f"rmsnorm_hidden serves entries 1-4 on this architecture, got entry {entry}"
        )
    return _problem_call(
        x, g, dy, ddx, ddg, rstd_in, eps, e, int(has_ddg), y, rstd, dx, dxo, dgo, d_dy, dx2, dg2
    )
