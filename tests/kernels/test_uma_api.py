# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public UMA operations remain reusable without the native model or GPU imports."""

from __future__ import annotations

import importlib
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest


def _isolated(source: str) -> None:
    result = subprocess.run(  # noqa: S603 -- current interpreter and test-owned source, no shell
        [sys.executable, "-c", textwrap.dedent(source)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_uma_namespace_and_geometry_do_not_load_model_torch_or_gpu_code() -> None:
    _isolated("""
        import sys
        # Interpreter startup hooks can load dependencies before the UMA import.
        baseline_modules = set(sys.modules)
        from nvalchemi_models.kernels import uma

        def assert_light():
            new_modules = sys.modules.keys() - baseline_modules
            for package in ('torch', 'cutlass', 'cuda', 'tvm_ffi', 'warp', 'cuequivariance'):
                assert not any(n == package or n.startswith(package + '.') for n in new_modules), package
            assert 'nvalchemi_models.models.uma.model' not in sys.modules
            assert 'nvalchemi_models.models.uma.config' not in sys.modules
            assert 'nvalchemi_models.runners' not in sys.modules

        assert_light()
        assert 'nvalchemi_models.models.uma' not in sys.modules
        assert set(uma.__all__) <= set(dir(uma))
        from nvalchemi_models.kernels.uma import get_uma_spec
        assert get_uma_spec('uma-s').conv1_input_widths == (768, 1024, 512)
        assert_light()
        for namespace in (uma, sys.modules['nvalchemi_models.models.uma']):
            try:
                namespace.not_a_public_operation
            except AttributeError:
                pass
            else:
                raise AssertionError('unknown attributes must raise AttributeError')
        assert_light()
    """)


def test_all_public_operations_resolve_without_loading_model_or_device_kernels() -> None:
    _isolated("""
        import sys
        import torch

        # Operation wrappers may use Torch, which can import CUDA bindings itself.
        baseline_modules = set(sys.modules)
        from nvalchemi_models.kernels import uma
        for name in uma.__all__:
            value = getattr(uma, name)
            assert value is vars(uma)[name]
            assert value is getattr(uma, name)

        assert 'nvalchemi_models.models.uma.model' not in sys.modules
        assert 'nvalchemi_models.models.uma.config' not in sys.modules
        assert 'nvalchemi_models.runners' not in sys.modules
        new_modules = sys.modules.keys() - baseline_modules
        for package in ('cutlass', 'cuda', 'tvm_ffi', 'warp', 'cuequivariance'):
            assert not any(n == package or n.startswith(package + '.') for n in new_modules), package
        for n in sys.modules:
            assert not n.startswith('nvalchemi_models.models.uma._kernels.sm80.'), n
            assert not n.startswith('nvalchemi_models.models.uma._kernels.sm90.'), n
            assert not n.startswith('nvalchemi_models.models.uma._backends.'), n
    """)


@pytest.mark.parametrize(
    "implementation, names",
    (
        ("spec", ("UMASpec", "UMA_S", "UMA_M", "get_uma_spec", "resolve_uma_spec")),
        ("conv1", ("PreparedUMASConv1", "UMASConv1RuntimeInfo", "prepare_uma_conv1")),
        (
            "grouped_mole",
            (
                "apply_uma_grouped_mole",
                "build_route_row_schedule_device",
                "prepare_uma_grouped_mole",
            ),
        ),
        ("post_reduce", ("PreparedUMASPostReduceConv2", "prepare_uma_post_reduce_conv2")),
        (
            "dual_radial_w1",
            ("PreparedUMADualRadialW1", "DualRadialW1RuntimeInfo", "prepare_uma_dual_radial_w1"),
        ),
        ("radial_wigner", ("PreparedRadialWigner", "RadialWignerInput")),
        ("radial_element_partials", ("PreparedElementPartials",)),
        ("edge_degree", ("edge_degree_segmented_op", "edge_degree_segmented_backward_op")),
        ("wigner_conv1", ("uma_wigner_conv1", "uma_wigner_conv1_backward_direct")),
    ),
)
def test_public_aliases_preserve_existing_callable_and_type_identity(
    implementation: str, names: tuple[str, ...]
) -> None:
    """Wrapping an operation would change its compiler/autograd identity."""
    from nvalchemi_models.kernels import uma

    original = importlib.import_module(f"nvalchemi_models.models.uma._kernels.{implementation}")
    for name in names:
        assert name in uma.__all__
        assert getattr(uma, name) is getattr(original, name)


def test_public_imports_supply_geometry_and_preparation_contracts() -> None:
    from nvalchemi_models.kernels.uma import (
        UMASpec,
        get_uma_spec,
        prepare_uma_conv1,
        prepare_uma_post_reduce_conv2,
        resolve_uma_spec,
    )

    for key, rows in (("uma-s", 9), ("uma-m", 25)):
        spec = get_uma_spec(key)
        assert isinstance(spec, UMASpec)
        assert spec.full_rows == rows
        assert (
            resolve_uma_spec(
                lmax=spec.lmax,
                mmax=spec.mmax,
                sphere_channels=spec.sphere_channels,
                hidden_channels=spec.hidden_channels,
                edge_channels=spec.edge_channels,
                num_distance_basis=spec.num_distance_basis,
                num_layers=spec.num_layers,
                edge_degree_rescale=spec.edge_degree_rescale,
            )
            is spec
        )
        with pytest.raises(ValueError, match="three weights"):
            prepare_uma_conv1((), None, spec=spec)
        with pytest.raises(ValueError, match="3 matrices"):
            prepare_uma_post_reduce_conv2((), None, spec=spec)


@pytest.mark.parametrize("conv1_tile_rows", (64, 128))
def test_public_plans_prepare_routed_uma_schedules(conv1_tile_rows: int) -> None:
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    from nvalchemi_models.kernels.uma import (
        PreparedUMASConv1,
        PreparedUMASPostReduceConv2,
    )

    # Set just the route metadata so the public methods can be tested on a
    # fake device without preparing CUDA weights or compiling kernels.
    conv1 = object.__new__(PreparedUMASConv1)
    object.__setattr__(conv1, "route_count", 2)
    object.__setattr__(conv1, "route_tile_rows", conv1_tile_rows)
    conv2 = object.__new__(PreparedUMASPostReduceConv2)
    object.__setattr__(conv2, "_node_plan", SimpleNamespace(route_count=2))

    with FakeTensorMode():
        edge_ptr = torch.empty(4, dtype=torch.int32, device="cuda")
        node_ptr = torch.empty_like(edge_ptr)
        route_ids = torch.empty(3, dtype=torch.int32, device="cuda")
        edge_schedule = conv1.prepare_route_schedule(edge_ptr, route_ids, rows=150)
        node_schedule = conv2.prepare_route_schedule(node_ptr, route_ids, rows=25, row_capacity=64)

    assert edge_schedule.rows == edge_schedule.row_capacity == 150
    assert edge_schedule.tile_rows == conv1_tile_rows
    assert node_schedule.rows == 25
    assert node_schedule.row_capacity == node_schedule.tile_rows == 64
    assert edge_schedule.route_count == node_schedule.route_count == 2
    edge_schedule.check()
    node_schedule.check()


@pytest.mark.parametrize("key", ("uma-s", "uma-m"))
def test_public_wigner_operation_retains_its_matched_adjoint(key: str) -> None:
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    from nvalchemi_models.kernels.uma import get_uma_spec, uma_wigner_conv1

    spec = get_uma_spec(key)
    with FakeTensorMode():
        nodes = torch.empty((2, spec.full_rows, spec.sphere_channels), requires_grad=True)
        wigner = torch.empty((3, spec.compact_wigner_width), requires_grad=True)
        radial = torch.empty((3, spec.conv1_radial_width), requires_grad=True)
        edges = torch.empty((2, 3), dtype=torch.int32)
        modes = uma_wigner_conv1(nodes, edges, wigner, radial, spec=spec)
        assert tuple(mode.shape for mode in modes) == tuple(
            (3, width) for width in spec.conv1_input_widths
        )
        gradients = torch.autograd.grad(sum(mode.sum() for mode in modes), (nodes, wigner, radial))
        assert tuple(gradient.shape for gradient in gradients) == (
            nodes.shape,
            wigner.shape,
            radial.shape,
        )


@pytest.mark.parametrize("key", ("uma-s", "uma-m"))
def test_public_edge_degree_operation_retains_fake_forward_and_adjoint(key: str) -> None:
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    from nvalchemi_models.kernels.uma import (
        edge_degree_segmented_backward_op,
        edge_degree_segmented_op,
        get_uma_spec,
    )

    spec = get_uma_spec(key)
    with FakeTensorMode():
        nodes = torch.empty((2, spec.full_rows, spec.sphere_channels), device="cuda")
        radial = torch.empty((3, spec.edge_degree_radial_width), device="cuda")
        wigner = torch.empty((3, spec.compact_wigner_width), device="cuda")
        row_ptr = torch.empty((3,), dtype=torch.int32, device="cuda")
        targets = torch.empty((3,), dtype=torch.int32, device="cuda")
        output = edge_degree_segmented_op(nodes, radial, wigner, row_ptr, targets, key)
        grad_radial, grad_wigner = edge_degree_segmented_backward_op(
            nodes, radial, wigner, targets, key
        )
        assert output.shape == nodes.shape
        assert grad_radial.shape == radial.shape
        assert grad_wigner.shape == wigner.shape


def test_native_uma_family_exports_remain_lazy_and_keep_their_identity() -> None:
    _isolated("""
        import importlib
        import sys
        import nvalchemi_models.models.uma as family
        assert 'torch' not in sys.modules
        assert 'nvalchemi_models.models.uma.model' not in sys.modules
        assert family.__all__ == ('UMAConfig', 'UMAMergeConditioning', 'UMAModel', 'make_spec')
        assert set(family.__all__) <= set(dir(family))
        for name in family.__all__:
            leaf = 'model' if name in ('UMAModel', 'make_spec') else 'config'
            value = getattr(family, name)
            if leaf == 'config':
                assert 'nvalchemi_models.models.uma.model' not in sys.modules
            original = importlib.import_module('nvalchemi_models.models.uma.' + leaf)
            assert value is getattr(original, name)
            assert vars(family)[name] is getattr(original, name)
    """)
