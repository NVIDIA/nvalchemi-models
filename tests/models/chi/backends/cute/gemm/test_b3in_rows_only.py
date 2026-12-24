# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``first_layer_input_norm_backward`` (layer 0's input-norm backward, ``gemm.instances.embedding_node_linear_backward``) plans the native ``rows-only`` row: the v3 model has no matmul there."""

from __future__ import annotations

import dataclasses

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from nvalchemi_models.models.chi._backends.cute import gemm as gc
from nvalchemi_models.models.chi._backends.cute.gemm import spec as I  # noqa: E741
from nvalchemi_models.models.chi._backends.cute.gemm.six_term_runners import NoGemmError
from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import (
    ARCH_SM80,
    ARCH_SM90,
    ARCH_SM100A,
    ARCH_SM103A,
)
from nvalchemi_models.models.chi._kernels._operations import cute_available

D, M, EPS = 128, 64, 1e-6
ARCHS = [ARCH_SM100A, ARCH_SM103A, ARCH_SM90, ARCH_SM80]


def _spec():
    return I.embedding_node_linear_backward(
        D, stats=False, branch=False, act_pre=False
    )  # the layer's first_layer_input_norm_backward (_backends/cute/layers/stage.py)


@pytest.mark.parametrize("arch", ARCHS)
@pytest.mark.parametrize("rows", [64, 4096, 131072])
def test_b3in_plans_the_native_rows_only_row_on_every_six_term_arch(arch, rows):
    pl = gc.plan(_spec(), rows, None, None, arch=arch, native=True, prologue="split")
    assert pl.name == "rows-only" and pl.native
    # a plan that must not use torch rows accepts it (the typed-refusal pass of the release)
    gc.plan(
        _spec(), rows, None, None, arch=arch, native=True, prologue="split", require_native=True
    )


def test_b3in_without_a_device_keeps_the_reference_rows():
    pl = gc.plan(_spec(), M, None, "cpu", arch=None, prologue="split")
    assert (
        pl.name == "torch-fp32" and not pl.native
    )  # no device: the torch rows, as before (a CPU reference plan)


def _tensors(device):
    g = torch.Generator(device=device).manual_seed(3)
    dn = torch.randn(M, D, device=device, generator=g)
    v = torch.randn(M, D, device=device, generator=g) * 2.0
    dxr = torch.randn(M, D, device=device, generator=g)
    gain = torch.rand(D, device=device, generator=g) + 0.5
    mask = (torch.arange(M, device=device) % 5 != 0).to(torch.int32)
    return dn, v, dxr, gain, mask


def _oracle(dn, v, dxr, gain, mask):
    x = v.detach().clone().requires_grad_(True)
    (y,) = (torch.nn.functional.rms_norm(x, (D,), gain, EPS),)
    (dx,) = torch.autograd.grad(y, x, dn)
    return torch.where((mask != 0).unsqueeze(-1), dx + dxr, torch.zeros_like(dx))


def test_rows_only_pre_matches_autograd_and_part_all_raises_typed():
    pl = gc.plan(_spec(), M, None, None, arch=ARCH_SM100A, native=True, prologue="split")
    assert pl.name == "rows-only"
    dn, v, dxr, gain, mask = _tensors("cpu")
    dx0 = torch.empty(M, D)
    # CPU: the planned rows runner is the CUDA rows kernel; drive the pre-pass with the torch rows (what a CPU plan holds)
    from nvalchemi_models.models.chi._backends.cute.gemm.torch_rows import TorchRowPhases

    pl = dataclasses.replace(pl, rows_runner=TorchRowPhases())
    gc.run(
        pl,
        {"dn": dn, "v": v, "dx_res": dxr},
        None,
        {"g_b": gain, "row_mask": mask},
        {"dt_out": dx0, "a_norm": dx0},
        None,
        pdl=False,
        part="pre",
    )
    ref = _oracle(dn, v, dxr, gain, mask)
    assert (dx0 - ref).abs().max() <= 1e-5 * ref.abs().max().clamp(min=1.0)
    with pytest.raises(NoGemmError, match="no GEMM in the Chi model"):
        gc.run(
            pl,
            {"dn": dn, "v": v, "dx_res": dxr},
            None,
            {"g_b": gain, "row_mask": mask},
            {"dt_out": dx0, "a_norm": dx0},
            None,
            pdl=False,
            part="all",
        )


# ---------------------------------------------------------------------------------------------- the executed proof (GPU)
_GPU = (
    torch.cuda.is_available()
    and torch.cuda.get_device_capability()[0] in (8, 9, 10)
    and cute_available()
)


class _Count(TorchDispatchMode):
    """Counts the aten matmul-class ops (a torch GEMM) that run while it is active."""

    MM = (
        "aten::mm",
        "aten::addmm",
        "aten::bmm",
        "aten::baddbmm",
        "aten::matmul",
        "aten::linear",
        "aten::_scaled_mm",
    )

    def __init__(self):
        super().__init__()
        self.mm = 0
        self.seen = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.seen += 1
        if str(func.overloadpacket) in self.MM:
            self.mm += 1
        return func(*args, **(kwargs or {}))


@pytest.mark.skipif(not _GPU, reason="needs a Blackwell / Hopper / Ampere GPU and the CuTe DSL")
@pytest.mark.parametrize("rows", [64, 2048])
def test_b3in_gradient_stage_runs_cute_rows_and_no_torch_gemm(rows):
    """The planned first_layer_input_norm_backward of a GRADIENT layer plan (``require_native``): ``rows-only`` + the native ``cute-rows`` kernel, run, vs autograd; no aten matmul."""
    from nvalchemi_models.models.chi._backends.cute.planning import ModelSpec, layer_bwd_plan
    from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import device_arch

    d = 768
    spec = ModelSpec(
        hidden=d,
        heads=8,
        head_dim=128,
        layers=2,
        mlp_dim=2048,
        cutoff_caps=(6.0, 12.0),
        group_heads=(4, 4),
    )
    for cls in ("default", "high_precision"):
        bwd = layer_bwd_plan(
            spec,
            cls,
            device_arch(),
            rows=rows,
            slots=96,
            save="recompute",
            workspace_budget_mb=4096,
            require_native=True,
        )
        gpb = bwd.runtime.plans["first_layer_input_norm_backward"]
        assert gpb.name == "rows-only" and gpb.native, gpb.notes
        assert (
            gpb.rows_impl is not None and gpb.rows_impl.name == "cute-rows" and gpb.rows_impl.native
        ), gpb.notes
        g = torch.Generator(device="cuda").manual_seed(5)
        dn = torch.randn(rows, d, device="cuda", generator=g)
        v = torch.randn(rows, d, device="cuda", generator=g) * 2.0
        dxr = torch.randn(rows, d, device="cuda", generator=g)
        gain = torch.rand(d, device="cuda", generator=g) + 0.5
        mask = (torch.arange(rows, device="cuda") % 7 != 0).to(torch.int32)
        dx0 = torch.empty(rows, d, device="cuda")
        side = {"g_b": gain, "row_mask": mask}

        def run():
            return gc.run(
                gpb,
                {"dn": dn, "v": v, "dx_res": dxr},
                None,
                side,
                {"dt_out": dx0, "a_norm": dx0},
                None,
                pdl=False,
                part="pre",
            )

        run()
        torch.cuda.synchronize()
        with _Count() as cnt:
            dx0.fill_(float("nan"))
            run()
            torch.cuda.synchronize()
        assert cnt.mm == 0, (
            f"{cls}: {cnt.mm} aten matmul-class ops ran in the first_layer_input_norm_backward stage"
        )
        x = v.clone().requires_grad_(True)
        (dxo,) = torch.autograd.grad(torch.nn.functional.rms_norm(x, (d,), gain, 1e-6), x, dn)
        ref = torch.where((mask != 0).unsqueeze(-1), dxo + dxr, torch.zeros_like(dxo))
        assert (dx0 - ref).abs().max() <= 5e-5 * ref.abs().max()
        with pytest.raises(NoGemmError):
            gc.run(
                gpb,
                {"dn": dn, "v": v, "dx_res": dxr},
                None,
                side,
                {"dt_out": dx0, "a_norm": dx0},
                None,
                pdl=False,
                part="all",
            )
