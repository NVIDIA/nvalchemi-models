# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Entry of the bf16-backbone query / key RMSNorm on Ampere (sm80).

``run`` keeps the 19-argument contract of the op (``run(x, g, dy, dyo, ddx, ddg, rstd_in, gen_code, eps, entry, has_ddg, y, rstd, dx, dxo, dgo,
d_dy, dx2, dg2)``, ``x`` of shape (M, H, DH) bf16 through strides) and maps it onto the kernel file's problem signature
(``run(x, g, dy, ddx, ddg, rstd, eps, entry, has_ddg, y, rstd_o, dx, dxo, dgo, d_dy, dx2, dg2)``): an entry's unused slots get zero-size
tensors, the contract's placeholders are dropped. Entries: 1 forward, 2 force-leg backward, 3 outer backward, 4 double backward."""

import rmsnorm_query_key_kernels as kernels
import torch


def _rows(dt, h, d, device):
    return torch.empty((0, h, d), dtype=dt, device=device)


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
        raise ValueError(f"rmsnorm_query_key: entry must be in [1, 4], got {entry}")
    _, h, d = x.shape
    dev = x.device
    bf, f32 = torch.bfloat16, torch.float32
    unused_rstd = torch.empty((0, h), dtype=f32, device=dev)
    unused_vec = torch.empty((0,), dtype=f32, device=dev)
    a = dict(
        dy=_rows(bf, h, d, dev),
        ddx=_rows(bf, h, d, dev),
        rstd=unused_rstd,
        y=_rows(bf, h, d, dev),
        rstd_o=unused_rstd,
        dx=_rows(f32, h, d, dev),
        dxo=_rows(f32, h, d, dev),
        dgo=unused_vec,
        d_dy=_rows(bf, h, d, dev),
        dx2=_rows(f32, h, d, dev),
        dg2=unused_vec,
    )
    if e == 1:
        a.update(y=y, rstd_o=rstd)
    elif e == 2:
        a.update(dy=dy, rstd=rstd_in, dx=dx)
    elif e == 3:
        a.update(dy=dy, rstd=rstd_in, dxo=dxo, dgo=dgo)
    else:
        a.update(dy=dy, ddx=ddx, rstd=rstd_in, d_dy=d_dy, dx2=dx2, dg2=dg2)
    # dlpack export refuses a tensor that requires grad (autograd Function inputs keep the flag)
    x, g, ddg = x.detach(), g.detach(), ddg.detach()
    a = {k: (t.detach() if t.requires_grad else t) for k, t in a.items()}
    kernels.run(
        x,
        g,
        a["dy"],
        a["ddx"],
        ddg,
        a["rstd"],
        float(eps),
        e,
        int(has_ddg),
        a["y"],
        a["rstd_o"],
        a["dx"],
        a["dxo"],
        a["dgo"],
        a["d_dy"],
        a["dx2"],
        a["dg2"],
    )
