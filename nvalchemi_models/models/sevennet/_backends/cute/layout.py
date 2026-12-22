# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Static per-layer layout for the CuTeDSL engine, derived from the bundle spec.

Node-feature buffers are flat fp32, "block-major": one contiguous block per irrep type,
block b is [N, d_b, K_b] (node-major, channel-contiguous), starting at N * cum_b.

Pruning: TP paths whose output irrep has no Lin2 weights (layer 3: 0o/1e/2o/3e) are
dropped, together with their radial-MLP columns. This is exact.

Radial-MLP columns are reordered so that each input-irrep group is contiguous:
col = group.col0 + path_index_in_group * mul + u.
"""

from dataclasses import dataclass, field

import torch


def ir_l(s):
    return int(s[:-1])


@dataclass
class Block:
    ir: str
    d: int
    K: int
    cum: int  # per-node float offset of the block = Σ previous d*K


@dataclass
class Path:
    l2: int
    l3: int
    out_block: int  # index into mid blocks
    out_off: int  # channel offset within the out block
    cg: list  # [(m1, m2, m3, c)]


@dataclass
class Group:
    in_block: int  # index into x1 blocks
    l1: int
    mul: int
    col0: int  # first radial column of this group
    paths: list = field(default_factory=list)

    @property
    def ncols(self):
        return self.mul * len(self.paths)


def make_blocks(K: dict):
    out, cum = [], 0
    for s, k in K.items():
        d = 2 * ir_l(s) + 1
        out.append(Block(s, d, k, cum))
        cum += d * k
    return out, cum


@dataclass
class LayerLayout:
    t: int
    x: list
    x_dim: int
    mid: list
    mid_dim: int
    y: list
    y_dim: int
    groups: list
    n_w: int
    w2_perm: torch.Tensor  # live radial columns in group order (indices into bundle w2)


def build_layouts(spec, tensors):
    layouts = []
    for t, L in enumerate(spec["layers"]):
        x, x_dim = make_blocks(L["x1"])
        live = [p for p in L["paths"] if p["out"] in L["y"]]
        mid_K = {}
        for s in L["mid"]:
            if s in L["y"]:
                mid_K[s] = L["mid"][s]
        mid, mid_dim = make_blocks(mid_K)
        y, y_dim = make_blocks(L["y"])
        mid_idx = {b.ir: i for i, b in enumerate(mid)}
        groups, perm, col = [], [], 0
        for bi, b in enumerate(x):
            ps = [p for p in live if p["in"] == b.ir]
            if not ps:
                continue
            g = Group(in_block=bi, l1=ir_l(b.ir), mul=b.K, col0=col)
            for p in ps:
                if p["in_off"] != 0 or p["mul"] != b.K:
                    raise ValueError("tensor-product paths must use whole input irrep blocks")
                C = tensors[f"cg_{p['l1']}_{p['l2']}_{p['l3']}"]
                nz = [
                    (m1, m2, m3, float(C[m1, m2, m3]))
                    for m1 in range(C.shape[0])
                    for m2 in range(C.shape[1])
                    for m3 in range(C.shape[2])
                    if abs(float(C[m1, m2, m3])) > 1e-12
                ]
                g.paths.append(
                    Path(
                        l2=p["l2"],
                        l3=p["l3"],
                        out_block=mid_idx[p["out"]],
                        out_off=p["out_off"],
                        cg=nz,
                    )
                )
                perm.extend(range(p["w_off"], p["w_off"] + p["mul"]))
            col += g.ncols
            groups.append(g)
        layouts.append(
            LayerLayout(
                t=t,
                x=x,
                x_dim=x_dim,
                mid=mid,
                mid_dim=mid_dim,
                y=y,
                y_dim=y_dim,
                groups=groups,
                n_w=col,
                w2_perm=torch.tensor(perm),
            )
        )
    return layouts
