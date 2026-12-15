# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU transaction contracts for the cached symmetric-contraction adapter."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import nvalchemi_models.models.mace._backends.fastf32.symmetric_contraction.adapter as adapter
from nvalchemi_models.models.mace.spec import MACEMessagePassingSpec, MACESpec

_NAMES = (
    "products.0.symmetric_contractions",
    "products.1.symmetric_contractions",
)


def _spec() -> MACESpec:
    return MACESpec(
        model_dtype="float32",
        cueq_layout="ir_mul",
        atomic_numbers=(1, 8),
        hidden_irreps="128x0e + 128x1o",
        num_interactions=2,
        correlation=3,
        num_radial_basis=8,
        radial_mlp_hidden_channels=(64, 64, 64),
        distance_transform="None",
        interaction_module_types=("test.Interaction", "test.Interaction"),
        product_module_types=("test.Product", "test.Product"),
        shared_linear_module_names=(),
        shared_linear_roles=(),
        indexed_skip_module_names=(),
        message_passing=MACEMessagePassingSpec(
            radial_mlp_module_names=("radial.0", "radial.1"),
            radial_projection_module_names=("radial.0.layer3", "radial.1.layer3"),
            tensor_product_module_names=("tensor_product.0", "tensor_product.1"),
            symmetric_contraction_module_names=_NAMES,
            radial_mlp_widths=((8, 64, 64, 64, 128), (8, 64, 64, 64, 128)),
        ),
    )


class _SharedRoot(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(2, 2), requires_grad=False)
        self.register_buffer("projection", torch.randn(2, 2))
        self.transpose = nn.Identity()

    @classmethod
    def alias(cls, source: _SharedRoot) -> _SharedRoot:
        result = cls.__new__(cls)
        nn.Module.__init__(result)
        result.register_parameter("weight", source.weight)
        result.register_buffer("projection", source.projection)
        result.add_module("transpose", source.transpose)
        result.train(source.training)
        return result


class _Product(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.symmetric_contractions = _SharedRoot()


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.products = nn.ModuleList((_Product(), _Product()))
        self.inference_mode = "fastf32"
        object.__setattr__(self, "_fastf32_mace_spec", _spec())
        self.eval()


def _targets(model: _Model) -> tuple[adapter._PreparedTarget, ...]:
    result: list[adapter._PreparedTarget] = []
    for layer, name in enumerate(model._fastf32_mace_spec.symmetric_contraction_module_names):
        source = model.get_submodule(name)
        parent_name, _, attribute = name.rpartition(".")
        plan = SimpleNamespace(
            key=f"host-adapter-transaction-{id(model)}-{layer}",
            signature=("host-adapter-transaction", id(model), layer),
            input_width=8 + layer,
            output_width=10 + layer,
        )
        result.append(
            adapter._PreparedTarget(
                name=name,
                layer=layer,
                parent=model.get_submodule(parent_name),
                attribute=attribute,
                source=source,
                replacement=_SharedRoot.alias(source),
                plan=plan,
            )
        )
    return tuple(result)


def _info(model: _Model) -> adapter.FastF32SymmetricContractionInstallInfo:
    return adapter.FastF32SymmetricContractionInstallInfo(
        backend="host_cached_uniform_1d",
        mace_spec=model._fastf32_mace_spec,
        module_names=model._fastf32_mace_spec.symmetric_contraction_module_names,
        forward_ops=(adapter._FORWARD_OP, adapter._FORWARD_OP),
        backward_ops=(adapter._BACKWARD_OP, adapter._BACKWARD_OP),
        input_widths=(8, 9),
        output_widths=(10, 11),
    )


def test_commit_preserves_checkpoint_tensors_and_module_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _Model()
    targets = _targets(model)
    info = _info(model)
    modules_before = dict(model.named_modules())
    parameters_before = dict(model.named_parameters())
    buffers_before = dict(model.named_buffers())
    state_before = dict(model.state_dict(keep_vars=True))

    def validate(candidate: _Model):
        assert getattr(candidate, adapter._INSTALL_INFO_ATTRIBUTE) is info
        assert info.mace_spec is candidate._fastf32_mace_spec
        assert all(candidate.get_submodule(target.name) is target.replacement for target in targets)
        return info

    monkeypatch.setattr(adapter, "validate_fastf32_symmetric_contractions", validate)
    adapter._commit(model, targets, info)  # type: ignore[arg-type]

    modules_after = dict(model.named_modules())
    assert modules_after.keys() == modules_before.keys()
    assert all(
        modules_after[name] is target.replacement
        for name, target in zip(
            model._fastf32_mace_spec.symmetric_contraction_module_names,
            targets,
            strict=True,
        )
    )
    assert all(
        dict(model.named_parameters())[name] is value for name, value in parameters_before.items()
    )
    assert all(dict(model.named_buffers())[name] is value for name, value in buffers_before.items())
    assert all(
        dict(model.state_dict(keep_vars=True))[name] is value
        for name, value in state_before.items()
    )


def test_commit_validation_failure_restores_both_native_roots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _Model()
    targets = _targets(model)
    sources = {target.name: target.source for target in targets}
    modules_before = dict(model.named_modules())
    state_before = dict(model.state_dict(keep_vars=True))

    def fail_validation(_candidate: _Model):
        raise RuntimeError("synthetic symmetric validation failure")

    monkeypatch.setattr(
        adapter,
        "validate_fastf32_symmetric_contractions",
        fail_validation,
    )
    with pytest.raises(RuntimeError, match="synthetic symmetric validation failure"):
        adapter._commit(model, targets, _info(model))  # type: ignore[arg-type]

    assert all(model.get_submodule(name) is source for name, source in sources.items())
    assert dict(model.named_modules()).keys() == modules_before.keys()
    assert all(dict(model.named_modules())[name] is value for name, value in modules_before.items())
    assert all(
        dict(model.state_dict(keep_vars=True))[name] is value
        for name, value in state_before.items()
    )
    assert not hasattr(model, adapter._INSTALL_INFO_ATTRIBUTE)


def test_resolve_mace_spec_uses_installed_identity() -> None:
    model = _Model()
    installed = model._fastf32_mace_spec

    assert adapter._resolve_mace_spec(model) is installed
    assert adapter._resolve_mace_spec(model, installed) is installed
    with pytest.raises(RuntimeError, match="stale MACESpec"):
        adapter._resolve_mace_spec(model, replace(installed))
