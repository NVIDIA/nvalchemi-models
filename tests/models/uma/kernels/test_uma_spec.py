# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only checks for shared UMA compile-time model geometry."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace

import pytest
import torch

from nvalchemi_models.models.uma._kernels._registry import require_backend_uma_spec
from nvalchemi_models.models.uma._kernels.common.conv1_gate_adjoint import run_conv1_gate_adjoint
from nvalchemi_models.models.uma._kernels.sm80.backend import BACKEND as SM80_BACKEND
from nvalchemi_models.models.uma._kernels.sm90.backend import BACKEND as SM90_BACKEND
from nvalchemi_models.models.uma._kernels.spec import (
    UMA_M,
    UMA_S,
    UMASpec,
    canonicalize_uma_spec,
    get_uma_spec,
    get_uma_specs_for_orders,
    resolve_compact_wigner_spec,
    resolve_edge_degree_uma_spec,
    resolve_uma_spec,
    resolve_wigner_conv1_uma_spec,
)


def test_uma_s_geometry_matches_the_retained_kernel_contract() -> None:
    assert UMA_S.degree_row_counts == (1, 3, 5)
    assert UMA_S.degree_row_offsets == (0, 1, 4)
    assert UMA_S.retained_degree_row_counts == (1, 3, 5)
    assert UMA_S.retained_degree_row_starts == (0, 0, 0)
    assert UMA_S.full_rows == UMA_S.reduced_rows == 9

    assert UMA_S.m_degree_counts == (3, 2, 1)
    assert UMA_S.m_row_counts == (3, 4, 2)
    assert UMA_S.m_row_offsets == (0, 3, 7)
    assert UMA_S.m_positive_full_indices == ((0, 2, 6), (3, 7), (8,))
    assert UMA_S.m_negative_full_indices == ((), (1, 5), (4,))
    assert UMA_S.full_l_to_m_indices == (0, 2, 6, 3, 7, 1, 5, 8, 4)
    assert UMA_S.m_to_l_indices == (0, 5, 1, 3, 8, 6, 2, 4, 7)
    assert UMA_S.l_to_m_indices == (0, 2, 6, 3, 7, 1, 5, 8, 4)

    assert UMA_S.compact_wigner_forward_shapes == ((1, 1), (3, 3), (5, 5))
    assert UMA_S.compact_wigner_inverse_shapes == ((1, 1), (3, 3), (5, 5))
    assert UMA_S.compact_wigner_offsets == (0, 1, 10)
    assert UMA_S.compact_wigner_width == 35

    assert UMA_S.edge_input_width == 288
    assert UMA_S.edge_degree_radial_width == 384
    assert UMA_S.edge_degree_linear_shapes == ((288, 128), (128, 128), (128, 384))
    assert UMA_S.conv1_input_widths == (768, 1024, 512)
    assert UMA_S.conv1_value_output_widths == (384, 512, 256)
    assert UMA_S.conv1_raw_output_widths == (640, 512, 256)
    assert UMA_S.conv1_gemm_shapes == ((768, 640), (1024, 512), (512, 256))
    assert UMA_S.conv1_activated_width == 1152
    assert UMA_S.conv1_auxiliary_width == 384
    assert UMA_S.conv1_gate_index == (0, 1, 0, 1, 0, 1, 1, 1)
    assert UMA_S.conv1_radial_split_widths == (768, 512, 256)
    assert UMA_S.conv1_radial_width == 1536
    assert UMA_S.radial_w1_shape == (512, 288)
    assert UMA_S.radial_fc2_shape == (4, 128, 128)
    assert UMA_S.radial_fc3_shape == (4, 1536, 128)
    assert UMA_S.conv1_weight_block_counts == (30, 24, 6)
    assert UMA_S.conv1_weight_block_ranges == ((0, 30), (30, 54), (54, 60))
    assert UMA_S.conv1_packed_weight_blocks == 60
    assert UMA_S.conv1_raw_block_offsets == (0, 5, 9)
    assert UMA_S.conv1_gate_bundles == ((0, 2, 3, 5), (1, 4, 6, 9))
    assert UMA_S.conv1_gate_bundle_path_counts == (30, 30)

    assert UMA_S.conv2_input_widths == (384, 512, 256)
    assert UMA_S.conv2_output_widths == (384, 512, 256)
    assert UMA_S.conv2_gemm_shapes == ((384, 384), (512, 512), (256, 256))
    assert UMA_S.conv2_gaussian_weight_blocks == 24
    assert UMA_S.post_reduce_signed_orders == ((0,), (-1, 0, 1), (-2, -1, 0, 1, 2))
    assert UMA_S.post_reduce_contribution_counts == (3, 11, 15)
    assert UMA_S.post_reduce_physical_paths == 29
    assert UMA_S.post_reduce_aggregate_offsets == (0, 3, 36)
    assert UMA_S.post_reduce_logical_paths == 111

    assert UMA_S.dual_radial_w1_input_width == 288
    assert UMA_S.dual_radial_w1_edge_width == 128
    assert UMA_S.dual_radial_w1_message_width == 512
    assert UMA_S.dual_radial_w1_output_width == 640
    assert UMA_S.dual_radial_w1_input_blocks == 3
    assert UMA_S.dual_radial_w1_output_blocks == 5
    assert UMA_S.dual_radial_w1_packed_weight_blocks == 15
    assert UMA_S.dual_radial_w1_input_tail == 32


def test_uma_m_geometry_matches_the_actual_1p1_checkpoint() -> None:
    assert UMA_M.degree_row_counts == (1, 3, 5, 7, 9)
    assert UMA_M.degree_row_offsets == (0, 1, 4, 9, 16)
    assert UMA_M.retained_degree_row_counts == (1, 3, 5, 5, 5)
    assert UMA_M.retained_degree_row_starts == (0, 0, 0, 1, 2)
    assert UMA_M.full_rows == 25
    assert UMA_M.reduced_rows == 19

    assert UMA_M.m_degree_counts == (5, 4, 3)
    assert UMA_M.m_row_counts == (5, 8, 6)
    assert UMA_M.m_row_offsets == (0, 5, 13)
    assert UMA_M.m_positive_full_indices == (
        (0, 2, 6, 12, 20),
        (3, 7, 13, 21),
        (8, 14, 22),
    )
    assert UMA_M.m_negative_full_indices == (
        (),
        (1, 5, 11, 19),
        (4, 10, 18),
    )
    assert UMA_M.full_l_to_m_indices == (
        0,
        2,
        6,
        12,
        20,
        3,
        7,
        13,
        21,
        1,
        5,
        11,
        19,
        8,
        14,
        22,
        4,
        10,
        18,
    )
    assert UMA_M.m_to_l_indices == (
        0,
        9,
        1,
        5,
        16,
        10,
        2,
        6,
        13,
        17,
        11,
        3,
        7,
        14,
        18,
        12,
        4,
        8,
        15,
    )
    assert tuple(UMA_M.m_to_l_indices[index] for index in UMA_M.l_to_m_indices) == tuple(
        range(UMA_M.reduced_rows)
    )

    assert UMA_M.compact_wigner_forward_shapes == (
        (1, 1),
        (3, 3),
        (5, 5),
        (5, 7),
        (5, 9),
    )
    assert UMA_M.compact_wigner_inverse_shapes == (
        (1, 1),
        (3, 3),
        (5, 5),
        (7, 5),
        (9, 5),
    )
    assert UMA_M.compact_wigner_offsets == (0, 1, 10, 35, 70)
    assert UMA_M.compact_wigner_width == 115

    assert UMA_M.edge_input_width == 384
    assert UMA_M.edge_degree_radial_width == 640
    assert UMA_M.edge_degree_linear_shapes == ((384, 128), (128, 128), (128, 640))
    assert UMA_M.conv1_input_widths == (1280, 2048, 1536)
    assert UMA_M.conv1_value_output_widths == (640, 1024, 768)
    assert UMA_M.conv1_raw_output_widths == (1152, 1024, 768)
    assert UMA_M.conv1_gemm_shapes == (
        (1280, 1152),
        (2048, 1024),
        (1536, 768),
    )
    assert UMA_M.conv1_activated_width == 2432
    assert UMA_M.conv1_auxiliary_width == 640
    assert UMA_M.conv1_gate_index == (
        0,
        1,
        2,
        3,
        0,
        1,
        2,
        3,
        0,
        1,
        2,
        3,
        1,
        2,
        3,
        1,
        2,
        3,
    )
    assert UMA_M.conv1_radial_split_widths == (1280, 1024, 768)
    assert UMA_M.conv1_radial_width == 3072
    assert UMA_M.radial_w1_shape == (1280, 384)
    assert UMA_M.radial_fc2_shape == (10, 128, 128)
    assert UMA_M.radial_fc3_shape == (10, 3072, 128)
    assert UMA_M.conv1_weight_block_counts == (90, 96, 54)
    assert UMA_M.conv1_weight_block_ranges == ((0, 90), (90, 186), (186, 240))
    assert UMA_M.conv1_packed_weight_blocks == 240
    assert UMA_M.conv1_raw_block_offsets == (0, 9, 17)
    assert UMA_M.conv1_gate_bundles == (
        (0, 4, 5, 9),
        (1, 6, 10, 17),
        (2, 7, 11, 18),
        (3, 8, 12, 19),
    )
    assert UMA_M.conv1_gate_bundle_path_counts == (54, 62, 62, 62)

    assert UMA_M.conv2_input_widths == (640, 1024, 768)
    assert UMA_M.conv2_output_widths == (640, 1024, 768)
    assert UMA_M.conv2_gemm_shapes == ((640, 640), (1024, 1024), (768, 768))
    assert UMA_M.conv2_gaussian_weight_blocks == 100
    assert UMA_M.post_reduce_contribution_counts == (5, 21, 33, 33, 33)
    assert UMA_M.post_reduce_physical_paths == 125
    assert UMA_M.post_reduce_aggregate_offsets == (0, 5, 68, 233, 464)
    assert UMA_M.post_reduce_logical_paths == 761

    assert UMA_M.dual_radial_w1_input_width == 384
    assert UMA_M.dual_radial_w1_edge_width == 128
    assert UMA_M.dual_radial_w1_message_width == 1280
    assert UMA_M.dual_radial_w1_output_width == 1408
    assert UMA_M.dual_radial_w1_input_blocks == 3
    assert UMA_M.dual_radial_w1_output_blocks == 11
    assert UMA_M.dual_radial_w1_packed_weight_blocks == 33
    assert UMA_M.dual_radial_w1_input_tail == 0


def test_specs_are_frozen_hashable_and_cache_by_complete_geometry() -> None:
    assert hash(UMA_S) != hash(UMA_M)
    assert UMA_S.cache_key != UMA_M.cache_key
    assert replace(UMA_S, key="same-geometry").cache_key == UMA_S.cache_key
    with pytest.raises(FrozenInstanceError):
        UMA_S.lmax = 4  # type: ignore[misc]


def test_registered_specs_resolve_by_key_and_exact_geometry() -> None:
    assert get_uma_spec("uma-s") is UMA_S
    assert get_uma_spec("uma-m") is UMA_M
    assert (
        resolve_uma_spec(
            lmax=4,
            mmax=2,
            sphere_channels=128,
            hidden_channels=128,
            edge_channels=128,
            num_distance_basis=128,
            num_layers=10,
        )
        is UMA_M
    )

    with pytest.raises(ValueError, match="unsupported UMA spec"):
        get_uma_spec("uma-l")
    with pytest.raises(ValueError, match="unsupported UMA kernel geometry"):
        resolve_uma_spec(
            lmax=4,
            mmax=2,
            sphere_channels=128,
            hidden_channels=128,
            edge_channels=128,
            num_distance_basis=64,
            num_layers=10,
        )


def test_equivalent_registered_specs_canonicalize_before_identity_checks() -> None:
    equivalent = replace(UMA_M)
    assert equivalent is not UMA_M
    assert canonicalize_uma_spec(equivalent) is UMA_M
    assert require_backend_uma_spec(SM80_BACKEND, equivalent) is UMA_M

    with pytest.raises(ValueError, match="does not match its registered"):
        canonicalize_uma_spec(replace(UMA_M, num_layers=9))


def test_gate_adjoint_rejects_noncanonical_registered_spec() -> None:
    mismatched = replace(UMA_M, num_layers=UMA_M.num_layers - 1)
    grad_output = torch.empty((2, UMA_M.conv1_activated_width))
    output = torch.empty_like(grad_output)
    auxiliary = torch.empty((2, UMA_M.conv1_auxiliary_width))

    with pytest.raises(ValueError, match="does not match its registered UMA geometry"):
        run_conv1_gate_adjoint(
            grad_output,
            output,
            auxiliary,
            spec=mismatched,
        )


def test_architecture_support_policy_is_declared_by_each_backend() -> None:
    assert SM80_BACKEND.supported_uma_spec_keys == ("uma-s", "uma-m")
    assert SM90_BACKEND.supported_uma_spec_keys == ("uma-s",)
    assert require_backend_uma_spec(SM90_BACKEND, replace(UMA_S)) is UMA_S
    with pytest.raises(ValueError, match="sm90 does not support UMA spec 'uma-m'"):
        require_backend_uma_spec(SM90_BACKEND, UMA_M)


@pytest.mark.parametrize("spec", [UMA_S, UMA_M], ids=lambda spec: spec.key)
def test_runtime_geometry_resolvers_return_registry_owned_specs(spec: UMASpec) -> None:
    assert spec in get_uma_specs_for_orders(spec.lmax, spec.mmax)
    assert resolve_compact_wigner_spec(spec.compact_wigner_width) is spec
    assert (
        resolve_edge_degree_uma_spec(
            full_rows=spec.full_rows,
            sphere_channels=spec.sphere_channels,
            m0_num_coefficients=spec.m_degree_counts[0],
            radial_width=spec.edge_degree_radial_width,
            compact_wigner_width=spec.compact_wigner_width,
            rescale_factor=spec.edge_degree_rescale,
        )
        is spec
    )
    assert (
        resolve_wigner_conv1_uma_spec(
            full_rows=spec.full_rows,
            sphere_channels=spec.sphere_channels,
            compact_wigner_width=spec.compact_wigner_width,
            radial_width=spec.conv1_radial_width,
        )
        is spec
    )


def test_runtime_geometry_resolvers_reject_unregistered_shapes() -> None:
    assert get_uma_specs_for_orders(3, 2) == ()
    with pytest.raises(ValueError, match="unsupported UMA compact Wigner width"):
        resolve_compact_wigner_spec(999)
    with pytest.raises(ValueError, match="unsupported UMA edge-degree geometry"):
        resolve_edge_degree_uma_spec(
            full_rows=UMA_M.full_rows,
            sphere_channels=UMA_M.sphere_channels,
            m0_num_coefficients=UMA_M.m_degree_counts[0],
            radial_width=UMA_M.edge_degree_radial_width + 128,
            compact_wigner_width=UMA_M.compact_wigner_width,
            rescale_factor=UMA_M.edge_degree_rescale,
        )


@pytest.mark.parametrize(
    ("updates", "error_type", "message"),
    [
        ({"key": ""}, ValueError, "kebab-case"),
        ({"key": "UMA-M"}, ValueError, "kebab-case"),
        ({"lmax": True}, TypeError, "lmax must be an int"),
        ({"lmax": 0}, ValueError, "lmax must be >= 1"),
        ({"mmax": 3}, ValueError, "mmax must be <= lmax"),
        ({"sphere_channels": 256}, ValueError, "sphere_channels must equal"),
        ({"hidden_channels": 256}, ValueError, "hidden_channels must equal"),
        ({"edge_channels": 0}, ValueError, "edge_channels must be >= 1"),
        ({"num_distance_basis": 0}, ValueError, "num_distance_basis must be >= 1"),
        ({"num_layers": 0}, ValueError, "num_layers must be >= 1"),
        ({"edge_degree_rescale": True}, TypeError, "must be a real number"),
        ({"edge_degree_rescale": float("nan")}, ValueError, "must be finite"),
        ({"edge_degree_rescale": 0.0}, ValueError, "must be positive"),
    ],
)
def test_spec_rejects_invalid_or_unaligned_geometry(
    updates: dict[str, object],
    error_type: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error_type, match=message):
        replace(UMA_S, **updates)


def test_lookup_rejects_non_string_keys() -> None:
    with pytest.raises(TypeError, match="key must be a str"):
        get_uma_spec(1)  # type: ignore[arg-type]


def test_generic_spec_derives_truncated_degree_tables() -> None:
    spec = UMASpec(
        key="test-l3-m1",
        lmax=3,
        mmax=1,
        sphere_channels=128,
        hidden_channels=128,
        edge_channels=96,
        num_distance_basis=48,
        num_layers=2,
    )
    assert spec.degree_row_counts == (1, 3, 5, 7)
    assert spec.retained_degree_row_counts == (1, 3, 3, 3)
    assert spec.retained_degree_row_starts == (0, 0, 1, 2)
    assert spec.m_degree_counts == (4, 3)
    assert spec.m_row_counts == (4, 6)
    assert spec.full_rows == 16
    assert spec.reduced_rows == 10
    assert spec.compact_wigner_width == 46
