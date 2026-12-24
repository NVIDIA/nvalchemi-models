# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Chi's execution modes: a call is the canonical torch path; ``prepare_execution(model, mode="optimized")`` binds the CuTe route of
the device's native backend through one operation (``chi`` -> ``chi.cute``) and fails explicitly where there is none."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.execution import prepare_execution
from nvalchemi_models.models.chi._backends.cute import activation
from nvalchemi_models.models.chi._kernels._backend_contract import BackendSpec
from nvalchemi_models.models.chi.checkpoint import ChiServing
from nvalchemi_models.models.chi.model import ChiModel
from tests._support.families.chi import _config, _make_model
from tests.models.chi.model.inputs.test_native_model import _inputs

SM100 = BackendSpec(
    name="sm100", capabilities=((10, 0), (10, 3)), arch_dir="sm100"
)  # a stand-in spec: no backend module is needed


def test_canonical_call_runs_on_cpu():
    model = _make_model(torch.device("cpu"), validate_inputs=False)
    out = model(_inputs())
    assert out["energy"].dtype == torch.float64 and torch.isfinite(out["energy"]).all()
    assert torch.isfinite(out["forces"]).all()


def test_optimized_refuses_a_cpu_model():
    model = _make_model(torch.device("cpu"), validate_inputs=False)
    with pytest.raises(ValueError, match="CUDA"):
        prepare_execution(model, mode="optimized")


@pytest.mark.parametrize("high_precision", [True, False], ids=["high_precision", "default"])
def test_optimized_binds_the_cute_operation(monkeypatch, high_precision):
    """The owner on a resolved backend (CPU stand-in: the backend lookup is replaced, nothing is called): one ``chi`` path, the
    ``chi.cute`` candidate selected, the class's numerical policy, frozen parameters, the native spec."""
    monkeypatch.setattr(activation, "get_backend", lambda device: SM100)
    model = ChiModel(_config(), serving=ChiServing(high_precision=high_precision), device="cpu")
    execution = prepare_execution(model, mode="optimized")
    assert execution.report.state == "specialized"
    assert "chi.cute" in execution.report.selected_implementations
    report = execution._report  # the full private report: selections, policy, restrictions
    assert report.mode == "optimized"
    (selection,) = report.operations
    assert selection.path == "chi" and selection.selected == "chi.cute"
    assert [a.name for a in selection.alternatives] == ["chi.reference", "chi.cute"]
    assert report.numerical_policy == activation._NUMERICAL_POLICY[high_precision]
    assert "native backend sm100" in report.restrictions
    owner = execution._call_model
    assert isinstance(owner, activation.ChiOptimizedOwner) and owner.backend is SM100
    assert owner.spec == model.spec
    assert not any(p.requires_grad for p in owner.parameters())
    assert owner.model is not model  # the specialized snapshot, never the caller's model


def test_optimized_requires_highest_float32_matmul_precision(monkeypatch):
    """The precondition is the caller's (Chi sets no process-wide numerics): prepare refuses a TF32 float32 matmul precision, typed, and
    so does a call of a prepared execution whose caller turned it on afterwards (the precision getter is stubbed: what it reports is the
    caller's, set through whichever torch API)."""
    monkeypatch.setattr(activation, "get_backend", lambda device: SM100)
    model = ChiModel(_config(), device="cpu")
    monkeypatch.setattr(torch, "get_float32_matmul_precision", lambda: "high")
    with pytest.raises(RuntimeError, match="highest float32 matmul precision"):
        prepare_execution(model, mode="optimized")
    monkeypatch.setattr(torch, "get_float32_matmul_precision", lambda: "highest")
    execution = prepare_execution(model, mode="optimized")
    monkeypatch.setattr(torch, "get_float32_matmul_precision", lambda: "high")
    with pytest.raises(RuntimeError, match="highest float32 matmul precision"):
        execution._call_model._forward_cute(_inputs())


def test_the_potential_runs_with_the_release_inference_options():
    """The potential is built with the released checkpoints' inference options (the 1024-image capacity, so the v3 layer runs the fused list
    layer), not the defaults: a native record carries the construction only."""
    from nvalchemi_models.models.chi.model import INFERENCE_RUNTIME
    from tests.models.chi.model.api.test_shipped_runtime_options import _v3_config

    cfg = ChiModel(_v3_config(), device="cpu").potential.config
    assert cfg.uses_list_attention()
    assert cfg.lattice_max_neighbors == INFERENCE_RUNTIME.lattice_max_neighbors == 1024


def test_select_preset_is_part_of_the_construction():
    model = _make_model(torch.device("cpu"), validate_inputs=False)
    presets = list(model.config.presets or {})
    if not presets:
        pytest.skip("the tiny profile declares no presets")
    model.select_preset(presets[0])
    assert model.export_construction().serving.preset == presets[0]


def _cute_names(fn) -> list[str]:
    """The distinct CuTe DSL kernels (``kernel_cutlass_*``) the CUDA profiler sees while ``fn`` runs."""
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return sorted(
        {
            e.name
            for e in prof.events()
            if e.device_type == torch.autograd.DeviceType.CUDA
            and e.name.startswith("kernel_cutlass_")
        }
    )


_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def _release_model():
    """A random-weight gradient model at the shipped embedding dims and a release width (the release pipeline serves it)."""
    from nvalchemi_models.models.chi._settings import ChiSettings
    from tests.models.chi._systems import builder_args
    from tests.models.chi._v3_builders import SHIPPED_EMBED_DIMS, base_cfg, heads_spec, v3_cfg

    args = builder_args(
        n_atoms=72,
        mode="molecule",
        grad_force=True,
        hidden=768,
        intermediate=3072,
        layers=2,
        num_heads=8,
    )
    cfg = {
        **base_cfg(),
        **v3_cfg(args),
        **SHIPPED_EMBED_DIMS,
        "direct_forces": False,
        "heads": heads_spec(True),
    }
    torch.manual_seed(0)
    serving = ChiServing(high_precision=True)
    return ChiModel(ChiSettings(**cfg).construction, serving=serving, device="cuda").eval()


@_CUDA
def test_fresh_cuda_model_runs_no_cute_kernel_until_prepared():
    """A fresh model on CUDA: its call launches no CuTe kernel; the optimized execution of the same model does (the control)."""
    from nvalchemi_models.models.chi._kernels._registry import supports_capability

    if not supports_capability(torch.cuda.get_device_capability()):
        pytest.skip("no native Chi backend for this GPU")
    from tests.models.chi.backends.cute.runtime.test_release_two_models_gpu import _water_cluster

    model = _release_model()
    inputs = _water_cluster()
    model(inputs)  # warm
    assert _cute_names(lambda: model(inputs)) == []
    execution = prepare_execution(model, mode="optimized")
    execution(inputs)  # warm (plans, first-call work)
    assert _cute_names(lambda: execution(inputs)), "the optimized route launched no CuTe kernel"
    assert execution._call_model.serving.runtime is not None
    assert "_optimized" not in model.__dict__  # the caller's model never built a kernel runtime
