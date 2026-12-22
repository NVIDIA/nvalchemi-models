# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-safe lifecycle tests for the fused MACE FastF32 radial chain."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from types import MethodType, SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn
from torch.nn import functional as F

import nvalchemi_models.models.mace._backends.fastf32.radial.full_chain.adapter as adapter
from nvalchemi_models.models.mace._backends.fastf32.reciprocal_pairs.adapter import (
    _PairRowsFullyConnectedNet,
)
from nvalchemi_models.models.mace._kernels.sm90 import (
    full_radial_backward as _backward_cute,
)
from nvalchemi_models.models.mace._kernels.sm90 import (
    full_radial_forward as _forward_cute,
)
from nvalchemi_models.nn._o3.nonlinear import FullyConnectedNet


class _PreparedRadial(_PairRowsFullyConnectedNet):
    """Stand in for the already wrapped reciprocal radial MLP."""

    def __init__(self, hs: list[int], act: Any) -> None:
        FullyConnectedNet.__init__(self, hs, act)


class _Interaction(nn.Module):
    def __init__(self, input_width: int, output_width: int) -> None:
        super().__init__()
        self.conv_tp_weights = _PreparedRadial(
            [input_width, 64, 64, 64, output_width],
            F.silu,
        )
        object.__setattr__(self.conv_tp_weights, "_fastf32_direct_pair_features", True)
        self.conv_tp_weights.requires_grad_(False)
        self.conv_tp_weights.eval()


class _Model(nn.Module):
    def __init__(
        self,
        radial_widths: tuple[tuple[int, ...], ...] = (
            (10, 64, 64, 64, 512),
            (10, 64, 64, 64, 1280),
        ),
    ) -> None:
        super().__init__()
        self.interactions = nn.ModuleList(
            _Interaction(widths[0], widths[-1]) for widths in radial_widths
        )
        names = tuple(
            f"interactions.{index}.conv_tp_weights" for index in range(len(radial_widths))
        )
        object.__setattr__(
            self,
            "_fastf32_mace_spec",
            SimpleNamespace(
                num_interactions=len(radial_widths),
                radial_mlp_module_names=names,
                radial_mlp_widths=radial_widths,
            ),
        )


class _DescriptorModel(nn.Module):
    """Use noncanonical radial ownership to catch hard-coded MPA target paths."""

    def __init__(self, radial_widths: tuple[tuple[int, ...], ...]) -> None:
        super().__init__()
        keys = ("alpha", "omega")
        self.radial_branches = nn.ModuleDict(
            {
                key: _PreparedRadial(list(widths), F.silu)
                for key, widths in zip(keys, radial_widths, strict=True)
            }
        )
        for module in self.radial_branches.values():
            object.__setattr__(module, "_fastf32_direct_pair_features", True)
            module.requires_grad_(False)
            module.eval()
        names = tuple(f"radial_branches.{key}" for key in keys)
        object.__setattr__(
            self,
            "_fastf32_mace_spec",
            SimpleNamespace(
                num_interactions=len(radial_widths),
                radial_mlp_module_names=names,
                radial_mlp_widths=radial_widths,
            ),
        )


def _plan_for_identity_test(source: FullyConnectedNet, final_plan: object) -> adapter._Plan:
    plane = torch.empty(0)
    return adapter._Plan(
        input_width=source.hs[0],
        output_width=source.hs[-1],
        hidden_forward=(plane, plane, plane),
        hidden_dx=(plane, plane, plane),
        final_forward=(plane, plane, plane),
        final_dx=(plane, plane, plane),
        final_plan=final_plan,  # type: ignore[arg-type]
        bindings=(),  # type: ignore[arg-type]
        binding_metadata=(),
        binding_offsets=(),
        source_guards=(),
        derived_guards=(),
        hidden_semantics=tuple(
            (
                type(layer),
                layer.act,
                layer.h_in,
                layer.h_out,
                layer.var_in,
                layer.var_out,
            )
            for layer in (source.layer0, source.layer1, source.layer2)
        ),
    )


def _prepare_fake_plan(source: FullyConnectedNet, widths: tuple[int, ...]) -> adapter._Plan:
    """Build a CPU-only structural plan without pretending to run CuTe."""
    assert tuple(source.hs) == widths
    exact_plan = object()
    object.__setattr__(source.layer3, "_exact_k64_plan", exact_plan)
    object.__setattr__(
        source.layer3,
        "_validate_prepared_state",
        MethodType(lambda _self: None, source.layer3),
    )
    return _plan_for_identity_test(source, exact_plan)


def _allow_cpu_install(
    monkeypatch: pytest.MonkeyPatch,
    model: nn.Module,
) -> None:
    """Keep descriptor/install logic real while replacing CUDA-only preparation."""
    spec = model._fastf32_mace_spec

    def prerequisites(
        candidate: nn.Module,
        *,
        mace_spec: object | None = None,
    ) -> object:
        assert candidate is model
        if mace_spec is not None and mace_spec is not spec:
            raise RuntimeError("stale MACESpec")
        return spec

    monkeypatch.setattr(adapter, "_validate_prerequisites", prerequisites)
    monkeypatch.setattr(adapter, "_validate_source", lambda *_args: None)
    monkeypatch.setattr(adapter, "_prepare_plan", _prepare_fake_plan)


def test_validation_rejects_exact_plan_identity_replacement() -> None:
    source = _PreparedRadial([10, 64, 64, 64, 512], F.silu)
    source.requires_grad_(False)
    source.eval()
    exact_plan = object()
    object.__setattr__(source.layer3, "_exact_k64_plan", exact_plan)
    object.__setattr__(
        source.layer3,
        "_validate_prepared_state",
        MethodType(lambda _self: None, source.layer3),
    )
    wrapper = adapter._FullRadialMLP.from_source(
        source,
        _plan_for_identity_test(source, exact_plan),
    )

    assert isinstance(wrapper, _PairRowsFullyConnectedNet)
    wrapper._validate_prepared_state()
    object.__setattr__(wrapper.layer3, "_exact_k64_plan", object())

    with pytest.raises(RuntimeError, match="exact-K64 plan changed"):
        wrapper._validate_prepared_state()


@pytest.mark.parametrize(("input_width", "output_width"), ((8, 384), (10, 512)))
def test_native_preflight_and_composable_source_use_distinct_root_contracts(
    monkeypatch: pytest.MonkeyPatch,
    input_width: int,
    output_width: int,
) -> None:
    widths = (input_width, 64, 64, 64, output_width)
    native = FullyConnectedNet(list(widths), F.silu)
    native.requires_grad_(False)
    native.eval()
    prepared = _PreparedRadial(list(widths), F.silu)
    prepared.requires_grad_(False)
    prepared.eval()
    checked: list[nn.Module] = []
    monkeypatch.setattr(
        adapter,
        "_validate_hidden_layer_contract",
        lambda _name, source, _width: checked.append(source),
    )

    adapter._validate_native_hidden_mlp("radial", native, widths)
    adapter._validate_plain_hidden_mlp("radial", prepared, widths)

    assert checked == [native, prepared]
    with pytest.raises(
        adapter._UnsupportedFullRadialConfiguration,
        match="native FullyConnectedNet",
    ):
        adapter._validate_native_hidden_mlp("radial", prepared, widths)


@pytest.mark.parametrize("error_type", (RuntimeError, KeyboardInterrupt))
def test_installer_rolls_back_when_final_validation_raises(
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[BaseException],
) -> None:
    model = _Model()
    modules_before = dict(model.named_modules())
    state_before = dict(model.state_dict(keep_vars=True))
    roots_before = tuple(interaction.conv_tp_weights for interaction in model.interactions)
    monkeypatch.setattr(
        adapter,
        "_validate_prerequisites",
        lambda _model, **_kwargs: model._fastf32_mace_spec,
    )
    monkeypatch.setattr(adapter, "_validate_source", lambda *_args: None)
    monkeypatch.setattr(adapter, "_prepare_plan", lambda *_args: object())

    def reject_final_validation(_model: nn.Module) -> Any:
        raise error_type("synthetic final validation failure")

    monkeypatch.setattr(
        adapter,
        "validate_fastf32_full_radial_chain",
        reject_final_validation,
    )

    with pytest.raises(error_type, match="synthetic final validation failure"):
        adapter.install_fastf32_full_radial_chain(model)

    assert tuple(interaction.conv_tp_weights for interaction in model.interactions) == roots_before
    assert dict(model.named_modules()).keys() == modules_before.keys()
    assert all(dict(model.named_modules())[name] is value for name, value in modules_before.items())
    assert dict(model.state_dict(keep_vars=True)).keys() == state_before.keys()
    assert all(
        dict(model.state_dict(keep_vars=True))[name] is value
        for name, value in state_before.items()
    )
    assert not hasattr(model, adapter._INSTALL_ATTRIBUTE)


def test_hidden_child_training_is_rejected_before_device_validation() -> None:
    source = _PreparedRadial([10, 64, 64, 64, 512], F.silu)
    source.requires_grad_(False)
    source.eval()
    source.layer0.train()

    with pytest.raises(adapter._UnsupportedFullRadialConfiguration, match="hidden radial state"):
        adapter._validate_plain_hidden_mlp("radial", source, tuple(source.hs))


def test_non_normalized_silu_is_rejected_before_device_validation() -> None:
    source = _PreparedRadial([10, 64, 64, 64, 512], F.silu)
    source.requires_grad_(False)
    source.eval()
    source.layer0.act = F.silu

    with pytest.raises(
        adapter._UnsupportedFullRadialConfiguration,
        match="hidden radial semantics",
    ):
        adapter._validate_plain_hidden_mlp("radial", source, tuple(source.hs))


def test_plain_fully_connected_net_is_not_a_composable_source() -> None:
    source = FullyConnectedNet([10, 64, 64, 64, 512], F.silu)
    source.requires_grad_(False)
    source.eval()

    with pytest.raises(
        adapter._UnsupportedFullRadialConfiguration,
        match="reciprocal-pair radial MLP",
    ):
        adapter._validate_plain_hidden_mlp("radial", source, tuple(source.hs))


@pytest.mark.parametrize(
    "radial_widths",
    (
        ((8, 64, 64, 64, 384), (8, 64, 64, 64, 384)),
        ((8, 64, 64, 64, 512), (8, 64, 64, 64, 1280)),
        ((10, 64, 64, 64, 512), (10, 64, 64, 64, 1280)),
    ),
)
def test_descriptor_selected_k8_and_k10_targets_preserve_checkpoint_state(
    monkeypatch: pytest.MonkeyPatch,
    radial_widths: tuple[tuple[int, ...], ...],
) -> None:
    """Use one descriptor-driven installer for Small, Medium, and MPA shapes."""
    model = _DescriptorModel(radial_widths)
    _allow_cpu_install(monkeypatch, model)
    spec = model._fastf32_mace_spec
    modules_before = dict(model.named_modules())
    parameters_before = dict(model.named_parameters())
    state_before = dict(model.state_dict(keep_vars=True))
    sources = {name: model.get_submodule(name) for name in spec.radial_mlp_module_names}

    info = adapter.install_fastf32_full_radial_chain(model, mace_spec=spec)

    assert info.mace_spec is spec
    assert info.module_names == spec.radial_mlp_module_names
    assert info.input_widths == tuple(widths[0] for widths in radial_widths)
    assert info.output_widths == tuple(widths[-1] for widths in radial_widths)
    assert info.direct_pair_features is True
    modules_after = dict(model.named_modules())
    assert modules_after.keys() == modules_before.keys()
    for name, widths in zip(info.module_names, radial_widths, strict=True):
        replacement = model.get_submodule(name)
        assert isinstance(replacement, adapter._FullRadialMLP)
        assert tuple(replacement.hs) == widths
        assert replacement._full_radial_plan.input_width == widths[0]
        assert replacement._full_radial_plan.output_width == widths[-1]
        for index in range(4):
            assert getattr(replacement, f"layer{index}") is getattr(
                sources[name],
                f"layer{index}",
            )
    assert all(
        dict(model.named_parameters())[name] is value for name, value in parameters_before.items()
    )
    state_after = dict(model.state_dict(keep_vars=True))
    assert state_after.keys() == state_before.keys()
    assert all(state_after[name] is value for name, value in state_before.items())
    assert adapter.validate_fastf32_full_radial_chain(model, mace_spec=spec) is info


@pytest.mark.parametrize(
    ("input_width", "output_width"),
    ((8, 384), (8, 512), (8, 1280), (10, 512), (10, 1280)),
)
def test_prepared_wrapper_forwards_k8_and_k10_shape_to_custom_op(
    monkeypatch: pytest.MonkeyPatch,
    input_width: int,
    output_width: int,
) -> None:
    """The adapter ABI must not silently substitute K10 for an OFF K8 chain."""
    source = _PreparedRadial(
        [input_width, 64, 64, 64, output_width],
        F.silu,
    )
    source.requires_grad_(False)
    source.eval()
    object.__setattr__(source, "_fastf32_direct_pair_features", True)
    plan = _prepare_fake_plan(source, tuple(source.hs))
    wrapper = adapter._FullRadialMLP.from_source(source, plan)
    observed: dict[str, object] = {}

    def fake_full_radial(
        actual_source: torch.Tensor,
        *args: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert len(args) == 19
        input_width = args[12]
        output_width = args[13]
        bound_weights = args[14]
        weight_binding_metadata = args[15]
        weight_binding_offsets = args[16]
        guard_tensors = args[17]
        guard_sentinels = args[18]
        assert isinstance(input_width, int)
        assert isinstance(output_width, int)
        assert isinstance(bound_weights, list)
        assert isinstance(weight_binding_metadata, list)
        assert isinstance(weight_binding_offsets, list)
        assert isinstance(guard_tensors, list)
        assert isinstance(guard_sentinels, list)
        observed.update(
            input_width=input_width,
            output_width=output_width,
            bound_weights=bound_weights,
            binding_metadata=weight_binding_metadata,
            binding_offsets=weight_binding_offsets,
            guards=guard_tensors,
            sentinels=guard_sentinels,
        )
        return (
            actual_source.new_empty((actual_source.shape[0], output_width)),
            actual_source.new_empty((actual_source.shape[0], 3, 64)),
        )

    monkeypatch.setattr(adapter, "full_radial_chain", fake_full_radial)
    result = wrapper(torch.randn(7, input_width))

    assert result.shape == (7, output_width)
    assert observed["input_width"] == input_width
    assert observed["output_width"] == output_width
    actual_weights = observed["bound_weights"]
    assert isinstance(actual_weights, list)
    assert all(
        actual is getattr(wrapper, f"layer{index}").weight
        for index, actual in enumerate(actual_weights)
    )


@pytest.mark.parametrize(
    "widths",
    (
        (9, 64, 64, 64, 512),
        (8, 32, 64, 64, 512),
        (8, 64, 64, 64, 320),
    ),
)
def test_unsupported_descriptor_widths_reject_before_device_state(
    widths: tuple[int, ...],
) -> None:
    source = _PreparedRadial(list(widths), F.silu)
    source.requires_grad_(False)
    source.eval()

    with pytest.raises(
        adapter._UnsupportedFullRadialConfiguration,
        match="unsupported full radial widths",
    ):
        adapter._validate_plain_hidden_mlp("radial", source, widths)


def test_second_descriptor_plan_failure_leaves_all_sources_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All descriptor-selected plans must stage before model mutation starts."""
    widths = ((8, 64, 64, 64, 512), (8, 64, 64, 64, 1280))
    model = _DescriptorModel(widths)
    _allow_cpu_install(monkeypatch, model)
    names = model._fastf32_mace_spec.radial_mlp_module_names
    sources = {name: model.get_submodule(name) for name in names}
    calls = 0

    def fail_second(source: FullyConnectedNet, shape: tuple[int, ...]) -> adapter._Plan:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("synthetic second-plan failure")
        return _prepare_fake_plan(source, shape)

    monkeypatch.setattr(adapter, "_prepare_plan", fail_second)
    with pytest.raises(RuntimeError, match="synthetic second-plan failure"):
        adapter.install_fastf32_full_radial_chain(model)

    assert calls == 2
    assert all(model.get_submodule(name) is source for name, source in sources.items())
    assert not hasattr(model, adapter._INSTALL_ATTRIBUTE)


@pytest.mark.parametrize(
    ("kernel", "width_name", "width", "input_width", "operation_name"),
    (
        (
            _forward_cute,
            "output_width",
            384,
            8,
            "_Sm90FullRadialForwardBF16x6",
        ),
        (
            _backward_cute,
            "grad_width",
            384,
            8,
            "_Sm90FullRadialDxBF16x6",
        ),
        (
            _forward_cute,
            "output_width",
            1280,
            10,
            "_Sm90FullRadialForwardBF16x6",
        ),
        (
            _backward_cute,
            "grad_width",
            1280,
            10,
            "_Sm90FullRadialDxBF16x6",
        ),
    ),
)
@pytest.mark.parametrize("requested_predicated_rows", (False, True))
def test_companion_schedule_failure_is_atomic_and_retry_prewarms_both(
    monkeypatch: pytest.MonkeyPatch,
    kernel: Any,
    width_name: str,
    width: int,
    input_width: int,
    operation_name: str,
    requested_predicated_rows: bool,
) -> None:
    """Either first request atomically warms both schedules and retries cleanly."""
    compile_calls: list[bool] = []
    fail_companion_once = True

    def fake_compile(operation: Any, *_args: Any, **_kwargs: Any) -> object:
        nonlocal fail_companion_once
        predicated_rows = bool(operation.predicated_rows)
        compile_calls.append(predicated_rows)
        if predicated_rows and fail_companion_once:
            fail_companion_once = False
            raise KeyboardInterrupt
        return object()

    cache = kernel._CACHE
    kernel._get_compiled_pair.clear()
    _install_fake_radial_compiler(monkeypatch, kernel, operation_name, fake_compile)
    key = kernel._CompileKey(
        device_index=0,
        architecture=(9, 0),
        input_width=input_width,
        layouts=((1,),) * 9,
        **{width_name: width},
    )

    with pytest.raises(KeyboardInterrupt):
        kernel._get_compiled(key, predicated_rows=requested_predicated_rows)

    assert kernel._CACHE is cache
    assert cache == {}

    compiled = kernel._get_compiled(key, predicated_rows=requested_predicated_rows)
    pair = cache[key]
    assert compiled is pair[int(requested_predicated_rows)]
    assert (
        kernel._get_compiled(key, predicated_rows=not requested_predicated_rows)
        is pair[int(not requested_predicated_rows)]
    )
    assert len(cache) == 1
    assert kernel.compiled_artifact_count() == 2
    assert compile_calls == [False, True, False, True]
    kernel._get_compiled_pair.clear()


@pytest.mark.parametrize(
    ("kernel", "width_name", "width", "operation_name"),
    (
        (_forward_cute, "output_width", 512, "_Sm90FullRadialForwardBF16x6"),
        (_backward_cute, "grad_width", 512, "_Sm90FullRadialDxBF16x6"),
    ),
)
def test_same_key_concurrent_requests_compile_and_publish_one_pair(
    monkeypatch: pytest.MonkeyPatch,
    kernel: Any,
    width_name: str,
    width: int,
    operation_name: str,
) -> None:
    compile_calls: list[bool] = []
    compile_started = Event()
    release_compile = Event()

    def fake_compile(operation: Any, *_args: Any, **_kwargs: Any) -> object:
        predicated_rows = bool(operation.predicated_rows)
        compile_calls.append(predicated_rows)
        if len(compile_calls) == 1:
            compile_started.set()
            if not release_compile.wait(timeout=10.0):
                raise TimeoutError("bounded fake compile was not released")
        return object()

    _install_fake_radial_compiler(monkeypatch, kernel, operation_name, fake_compile)
    cache = kernel._CACHE
    kernel._get_compiled_pair.clear()
    key = kernel._CompileKey(
        device_index=0,
        architecture=(9, 0),
        input_width=8,
        layouts=((1,),) * 9,
        **{width_name: width},
    )
    requests_ready = Barrier(3)
    request_started = {False: Event(), True: Event()}

    def request(predicated_rows: bool) -> object:
        requests_ready.wait(timeout=5.0)
        request_started[predicated_rows].set()
        return kernel._get_compiled(key, predicated_rows=predicated_rows)

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            full_request = executor.submit(request, False)
            tail_request = executor.submit(request, True)
            requests_ready.wait(timeout=5.0)
            try:
                assert compile_started.wait(timeout=5.0)
                assert request_started[False].wait(timeout=5.0)
                assert request_started[True].wait(timeout=5.0)
                assert not full_request.done()
                assert not tail_request.done()
            finally:
                release_compile.set()
            full = full_request.result(timeout=2.0)
            tail = tail_request.result(timeout=2.0)

        assert cache[key] == (full, tail)
        assert len(cache) == 1
        assert compile_calls == [False, True]
        assert kernel.compiled_artifact_count() == 2
    finally:
        release_compile.set()
        kernel._get_compiled_pair.clear()


@pytest.mark.parametrize(
    ("kernel", "width_name", "width", "operation_name"),
    (
        (_forward_cute, "output_width", 512, "_Sm90FullRadialForwardBF16x6"),
        (_backward_cute, "grad_width", 512, "_Sm90FullRadialDxBF16x6"),
    ),
)
def test_unrelated_warm_pair_hit_does_not_wait_for_cold_compile(
    monkeypatch: pytest.MonkeyPatch,
    kernel: Any,
    width_name: str,
    width: int,
    operation_name: str,
) -> None:
    compile_calls: list[bool] = []
    compile_started = Event()
    release_compile = Event()

    def fake_compile(operation: Any, *_args: Any, **_kwargs: Any) -> object:
        predicated_rows = bool(operation.predicated_rows)
        compile_calls.append(predicated_rows)
        if len(compile_calls) == 1:
            compile_started.set()
            if not release_compile.wait(timeout=10.0):
                raise TimeoutError("bounded fake compile was not released")
        return object()

    _install_fake_radial_compiler(monkeypatch, kernel, operation_name, fake_compile)
    cache = kernel._CACHE
    kernel._get_compiled_pair.clear()
    cold_key = kernel._CompileKey(
        device_index=0,
        architecture=(9, 0),
        input_width=8,
        layouts=((1,),) * 9,
        **{width_name: width},
    )
    warm_key = kernel._CompileKey(
        device_index=0,
        architecture=(9, 0),
        input_width=10,
        layouts=((1,),) * 9,
        **{width_name: width},
    )
    warm_pair = (object(), object())
    cache[warm_key] = warm_pair

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            cold_request = executor.submit(
                kernel._get_compiled,
                cold_key,
                predicated_rows=False,
            )
            try:
                assert compile_started.wait(timeout=5.0)
                warm_request = executor.submit(
                    kernel._get_compiled,
                    warm_key,
                    predicated_rows=True,
                )
                assert warm_request.result(timeout=5.0) is warm_pair[1]
            finally:
                release_compile.set()
            assert cold_request.result(timeout=2.0) is cache[cold_key][0]

        assert compile_calls == [False, True]
        assert kernel.compiled_artifact_count() == 4
    finally:
        release_compile.set()
        kernel._get_compiled_pair.clear()


def _install_fake_radial_compiler(
    monkeypatch: pytest.MonkeyPatch,
    kernel: Any,
    operation_name: str,
    fake_compile: Any,
) -> None:
    monkeypatch.setattr(
        kernel,
        "cute",
        SimpleNamespace(sym_int32=lambda: 1, compile=fake_compile),
        raising=False,
    )
    monkeypatch.setattr(
        kernel,
        "cutlass",
        SimpleNamespace(Float32=object(), BFloat16=object()),
        raising=False,
    )
    monkeypatch.setattr(
        kernel,
        "make_fake_tensor",
        lambda *_args, **_kwargs: object(),
        raising=False,
    )
    monkeypatch.setattr(
        kernel,
        "make_fake_stream",
        lambda **_kwargs: object(),
        raising=False,
    )
    monkeypatch.setattr(
        kernel,
        operation_name,
        lambda **kwargs: SimpleNamespace(**kwargs),
        raising=False,
    )


@pytest.mark.parametrize(
    ("kernel", "width_name"),
    ((_forward_cute, "output_width"), (_backward_cute, "grad_width")),
)
def test_compile_key_separates_k8_and_k10_artifacts(
    kernel: Any,
    width_name: str,
) -> None:
    common = {
        "device_index": 0,
        "architecture": (9, 0),
        "layouts": ((1,),) * 9,
        width_name: 512,
    }

    k8 = kernel._CompileKey(input_width=8, **common)
    k10 = kernel._CompileKey(input_width=10, **common)

    assert k8 != k10
    assert len({k8, k10}) == 2
