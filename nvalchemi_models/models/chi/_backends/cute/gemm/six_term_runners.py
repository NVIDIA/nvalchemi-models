# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Runners of the fp32-class instances: embedding_readout_in / embedding_readout_out / embedding_node_linear (embedding readout) and the embedding_node_linear_backward rows pre-pass.

* :class:`SixTermCoreRunner`:
* :class:`SixTermPairRunner`: the model's pre-split pair kernel (``x6.linear``) + torch glue for E4.
* :class:`Fp32TorchRunner`: true-fp32 torch matmuls + torch glue (any device).

embedding_node_linear's P1 / P2 prologue runs as the runner's own split pre-pass (torch ops identical to the readout glue it replaced). Padding rows (``sid < 0`` / ``row_mask == 0``) are zeroed in every output, the contract of the
instance. Imports only torch.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from nvalchemi_models.models.chi._backends.cute.embedding import six_term_gemm as x6_gemm
from nvalchemi_models.models.chi._backends.cute.gemm import six_term as SIX_TERM
from nvalchemi_models.models.chi._backends.cute.gemm.runners import rows_pre
from nvalchemi_models.models.chi._backends.cute.gemm.spec import Act

__all__ = [
    "Fp32TorchRunner",
    "NoGemmError",
    "RowsOnlyRunner",
    "SixTermCoreRunner",
    "SixTermPairRunner",
    "atom_table",
]


def atom_table(w_atom: Tensor, g_atom: Tensor, eps: float) -> Tensor:
    """The prepared P1 table ``rms(w_atom[z]) g_atom`` (all rows, fp32): the same ``F.rms_norm`` as the readout's per-row norm."""
    return F.rms_norm(w_atom, (w_atom.shape[-1],), g_atom, eps)


def _pad_zero(side, *ts: Tensor) -> None:
    if "row_mask" in side:
        dead = side["row_mask"].reshape(-1) == 0
    elif "sid" in side:
        dead = side["sid"].reshape(-1) < 0
    else:
        return
    for t in ts:
        t.masked_fill_(dead.view(-1, 1), 0.0)


class _SixTermPre:
    """Split pre-pass of the x6 instances: embedding_node_linear (P1 gather | P2 norm) and embedding_node_linear_backward (the rows pre-pass)."""

    def pre(self, plan, a, pack, side, outs, pdl) -> None:
        spec = plan.spec
        if spec.name == "embedding_node_linear":
            d = spec.p("d")
            seg = spec.prologue[1]
            idx = a["z"].reshape(-1)
            an = torch.index_select(side["an_table"], 0, idx.long())
            disp = F.rms_norm(a["x_res"], (d,), side["g_b"], seg.eps)
            nd = outs["a_norm"]
            torch.cat([an, disp], dim=-1, out=nd)
            if "row_mask" in side:
                nd.mul_(side["row_mask"].reshape(-1, 1))
            else:
                _pad_zero(side, nd)
        else:  # embedding_node_linear_backward (the layer-0 input-norm backward): the rows pre-pass
            if plan.rows_runner is None:
                raise NotImplementedError(f"{spec.name}: no split pre-pass in the x6 rows")
            rows_pre(plan.rows_runner, spec, a, side, outs, pdl)


class NoGemmError(NotImplementedError):
    """A GEMM was asked of an instance that has none in the v3 model (``embedding_node_linear_backward``: layer 0's input-norm backward is a rows op)."""


class RowsOnlyRunner:
    """``embedding_node_linear_backward`` (``first_layer_input_norm_backward``, layer 0's input-norm backward ``dx0 = dx_res + rms_bwd(x0, g_in, dxn0)``) as the rows pre-pass ONLY.

    The v3 model has no matmul there: every release call site (single-GPU pipeline, graph-parallel step, chunked gradient) runs ``part="pre"``, which
    is ``plan.rows_runner`` (the native rows kernels where the arch has them). ``run`` (the GEMM half of the instance, ``part="all"``) raises
    :class:`NoGemmError` instead of falling back to a torch matmul. Planned as a native row, so the plan reads native and a ``require_native`` plan
    does not refuse it."""

    name = "rows-only"
    INHERENT = frozenset()

    def pre(self, plan, a, pack, side, outs, pdl) -> None:
        if plan.rows_runner is None:
            raise NoGemmError(f"{plan.spec.name}: no rows implementation planned")
        rows_pre(plan.rows_runner, plan.spec, a, side, outs, pdl)

    def run(self, plan, a, pack, side, outs, ws, pdl) -> None:
        raise NoGemmError(
            f"{plan.spec.name} has no GEMM in the Chi model: layer 0's input-norm backward is a rows op; run it with part='pre'"
        )


class SixTermCoreRunner(_SixTermPre):
    """The kernel's ``run_act`` behind embedding_readout_in / embedding_readout_out."""

    name = "kernel:embedding_gemm_six_term"
    INHERENT = frozenset({"E1", "E3", "E4"})
    OWN_PRE_FOR = frozenset({"embedding_node_linear"})

    def __init__(self) -> None:
        self.mod = SIX_TERM.load()

    def run(self, plan, a, pack, side, outs, ws, pdl) -> None:
        spec = plan.spec
        sid = side["sid"]
        if spec.name in ("embedding_readout_in", "embedding_readout_out"):
            x = a["feat"] if spec.name == "embedding_readout_in" else a["hsil"]
            x = x if x.is_contiguous() else x.contiguous()
            dst = outs["hsil" if spec.name == "embedding_readout_in" else "p2"]
            pre = (
                outs["h_pre" if spec.name == "embedding_readout_in" else "p2_pre"]
                if (("h_pre" if spec.name == "embedding_readout_in" else "p2_pre") in outs)
                else torch.empty_like(dst)
            )
            p = pack.w
            bias = side["bias"] if spec.name == "embedding_readout_in" else pre
            x6_gemm.run_act(
                x,
                p[0],
                p[1],
                p[2],
                bias,
                sid,
                dst,
                pre,
                with_bias=spec.name == "embedding_readout_in",
                save=True,
                pdl=pdl,
            )
        else:
            raise NotImplementedError(spec.name)


class Fp32TorchRunner(_SixTermPre):
    """embedding_readout_in / embedding_readout_out / embedding_node_linear as true-fp32 torch matmuls on the fp32 master (any device)."""

    name = "torch-fp32"
    INHERENT = frozenset()
    OWN_PRE_FOR = frozenset({"embedding_node_linear"})

    def _mm(self, x: Tensor, w: Tensor, bias, out: Tensor) -> None:
        if bias is None:
            torch.mm(x, w.t(), out=out)
        else:
            torch.addmm(bias, x, w.t(), out=out)

    def _linear(self, x, pack, bias, out) -> None:
        self._mm(x, pack.master, bias, out)

    def run(self, plan, a, pack, side, outs, ws, pdl) -> None:
        spec = plan.spec
        n = spec.name
        if n == "embedding_node_linear_backward":
            raise NotImplementedError(
                "embedding_node_linear_backward: only the rows pre-pass (part='pre') is wired; the GEMM runs on the reference row"
            )
        act = spec.hook(Act)
        if act is None:
            raise RuntimeError(f"{n}: the spec has no Act hook")
        src = {
            "embedding_readout_in": "feat",
            "embedding_readout_out": "hsil",
            "embedding_node_linear": "a_norm",
        }[n]
        dst = {
            "embedding_readout_in": "hsil",
            "embedding_readout_out": "p2",
            "embedding_node_linear": "node",
        }[n]
        pre_name = spec.p("pre_name")
        pre = outs[pre_name] if pre_name in outs else torch.empty_like(outs[dst])
        x = a[src]
        self._linear(x, pack, side["bias"] if n == "embedding_readout_in" else None, pre)
        torch.ops.aten.silu.out(pre, out=outs[dst])
        _pad_zero(side, pre, outs[dst])


class SixTermPairRunner(Fp32TorchRunner):
    """The model's pre-split pair kernel (``x6.linear``) behind embedding_readout_in / embedding_readout_out / embedding_node_linear; E4 as torch glue."""

    name = "six_term-pair"

    def _linear(self, x, pack, bias, out) -> None:
        SIX_TERM.linear(x, pack.master, bias, out)
