# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the release registry table: rows, arch availability, internal <-> bundle maps, on-disk bundle dirs."""

from __future__ import annotations

import pytest

from nvalchemi_models.models.chi._backends.cute.planning import (
    ARCH_SM80,
    ARCH_SM90,
    ARCH_SM100A,
    ARCH_SM103A,
    Bundle,
    Internal,
    bundles_of,
    internal_spec,
    kernel_usable,
)
from nvalchemi_models.models.chi._backends.cute.planning import kernel_table as R


def test_every_internal_has_a_row_per_listed_arch():
    for internal in Internal:
        for arch in (ARCH_SM103A, ARCH_SM100A, ARCH_SM90, ARCH_SM80):
            spec = internal_spec(internal, arch)
            assert spec is not None and spec.internal is internal and spec.arch == arch


def test_core_is_nine_and_optional_the_rest():
    assert len(R.CORE_INTERNALS) == 9
    optional = set(Internal) - set(R.CORE_INTERNALS)
    assert optional == {
        Internal.FUSED_EMBEDDING_EMBED_FWD,
        Internal.FUSED_EMBEDDING_EMBED_BWD,
        Internal.POSTLAYER_MID,
        Internal.ROWS,
    }


@pytest.mark.parametrize("internal", list(Internal))
def test_blackwell_native_hopper_ampere_reference(internal):
    assert kernel_usable(internal, ARCH_SM103A) and kernel_usable(internal, ARCH_SM100A)
    if (
        internal in R._PORTED_PHASE0
    ):  # port phase 0: the frozen class-a geometry internals are native on Hopper / Ampere
        assert kernel_usable(internal, ARCH_SM90) and kernel_usable(internal, ARCH_SM80)
        assert internal_spec(internal, ARCH_SM90).bundle_dirs
        assert (
            internal_spec(internal, ARCH_SM90).validated
            and internal_spec(internal, ARCH_SM80).validated
        )
        return
    if (
        internal is Internal.FUSED_EMBEDDING_EMBED_BWD
    ):  # the FUSED_EMBEDDING backward port: native on Hopper and Ampere (mid systems)
        for arch in (ARCH_SM90, ARCH_SM80):
            assert kernel_usable(internal, arch)
            assert (
                internal_spec(internal, arch).bundle_dirs
                and internal_spec(internal, arch).validated
            )
            assert (
                internal_spec(internal, arch).max_rows,
                internal_spec(internal, arch).max_pack_rows,
            ) == (
                internal_spec(internal, ARCH_SM103A).max_rows,
                internal_spec(internal, ARCH_SM103A).max_pack_rows,
            )  # the Blackwell rows: no H / A-specific cap
        return
    for ported in (
        Internal.FUSED_EMBEDDING_EMBED_FWD,
        Internal.POSTLAYER_MID,
    ):  # the FUSED_EMBEDDING forward and head ports: native on Hopper and Ampere (mid systems)
        if internal is ported:
            for arch in (ARCH_SM90, ARCH_SM80):
                assert kernel_usable(internal, arch) and internal_spec(internal, arch).bundle_dirs
                assert internal_spec(internal, arch).validated
                assert (
                    internal_spec(internal, arch).max_rows,
                    internal_spec(internal, arch).max_pack_rows,
                ) == (
                    internal_spec(internal, ARCH_SM103A).max_rows,
                    internal_spec(internal, ARCH_SM103A).max_pack_rows,
                )  # the Blackwell rows: no H / A-specific cap
            return
    for arch in (ARCH_SM90, ARCH_SM80):
        if (
            internal,
            arch,
        ) in R._PORTED_ROWS:  # port phase 2:
            assert kernel_usable(internal, arch) and internal_spec(internal, arch).validated
    for arch in (ARCH_SM90, ARCH_SM80):
        if (internal, arch) not in R._PORTED_ROWS:
            assert not kernel_usable(internal, arch)
            assert internal_spec(internal, arch).status == "none"
    assert (
        internal_spec(internal, ARCH_SM103A).validated
        and internal_spec(internal, ARCH_SM100A).validated
    )


def test_ported_attention_serves_the_training_capacity():
    """sm_90 / sm_80 default attention rows cover C <= 1024; wider lists run the reference."""
    for internal in (Internal.ATTN_FWD, Internal.ATTN_BWD):
        for arch in (ARCH_SM90, ARCH_SM80):
            assert internal_spec(internal, arch).max_slots == 1024


def test_unknown_arch_and_no_device_are_unusable():
    assert not kernel_usable(Internal.GEMM_CORE, (7, 5))
    assert internal_spec(Internal.GEMM_CORE, None) is None
    # no CUDA in the CPU CI: the default arch is None -> unusable
    import torch

    if not torch.cuda.is_available():
        assert not kernel_usable(Internal.GEMM_CORE)


def test_accepts_string_names():
    assert kernel_usable("gemm_core", ARCH_SM103A)
    assert (
        internal_spec("attn_fwd_high_precision", ARCH_SM103A).internal
        is Internal.ATTN_FWD_HIGH_PRECISION
    )
    with pytest.raises(ValueError):
        kernel_usable("nope", ARCH_SM103A)


def test_bundle_to_internal_tables_are_consistent():
    assert set(R.BUNDLE_INTERNALS) == set(Bundle)
    for bundle, members in R.BUNDLE_INTERNALS.items():
        assert members and len(set(members)) == len(members)
        for m in members:
            assert bundle in bundles_of(m)
    assert set().union(*R.BUNDLE_INTERNALS.values()) == set(Internal)
    assert set(bundles_of(Internal.GEMM_CORE)) == {
        Bundle.EMBEDDING_FWD,
        Bundle.EMBEDDING_BWD,
        Bundle.LAYER_FWD,
        Bundle.LAYER_BWD,
        Bundle.HEAD_FWD,
    }
    assert bundles_of(Internal.COL_SEGSUM) == (Bundle.EMBEDDING_BWD,)
    assert bundles_of(Internal.ATTN_BWD) == (Bundle.LAYER_BWD,)


def test_per_bundle_core_composition_matches_the_design():
    chain = lambda b: {i for i in R.BUNDLE_INTERNALS[b] if i in R.CORE_INTERNALS}  # noqa: E731
    assert chain(Bundle.EMBEDDING_FWD) == {
        Internal.GEOM_PREP,
        Internal.MOMENTS_FWD,
        Internal.GEMM_CORE,
    }
    assert chain(Bundle.EMBEDDING_BWD) == {
        Internal.MOMENTS_BWD,
        Internal.COL_SEGSUM,
        Internal.GEMM_CORE,
    }
    assert chain(Bundle.LAYER_FWD) == {
        Internal.GEMM_CORE,
        Internal.ATTN_FWD,
        Internal.ATTN_FWD_HIGH_PRECISION,
    }
    assert chain(Bundle.LAYER_BWD) == {
        Internal.GEMM_CORE,
        Internal.ATTN_BWD,
        Internal.ATTN_BWD_HIGH_PRECISION,
    }
    assert chain(Bundle.HEAD_FWD) == {Internal.GEMM_CORE}


def test_every_native_row_maps_to_existing_bundle_dirs():
    for (internal, arch), spec in R.SPECS.items():
        if spec.available:
            assert spec.bundle_dirs, internal
            assert spec.native_dirs_exist, (
                internal,
                [d for d in spec.bundle_dirs if not (R._BUNDLE_ROOT / d).is_dir()],
            )


def test_wrapper_and_reference_modules_exist_in_the_kernel_package():
    for spec in R.SPECS.values():
        for mod in (spec.module, spec.reference_module):
            if mod:
                assert (R._BUNDLE_ROOT.parent / f"{mod}.py").is_file(), mod


def test_limits_encode_the_documented_contracts():
    assert internal_spec(Internal.ATTN_FWD, ARCH_SM103A).max_slots == 8192
    assert (
        internal_spec(Internal.ATTN_BWD, ARCH_SM103A).max_slots == 8192
    )  # G1 closed (reach backward installed)
    assert internal_spec(Internal.ATTN_BWD_HIGH_PRECISION, ARCH_SM103A).max_slots == 8192
    assert internal_spec(Internal.MOMENTS_FWD, ARCH_SM103A).max_rows == 699050


def test_native_internals_and_arch_names():
    assert set(R.native_internals(ARCH_SM103A)) == set(Internal)
    # Hopper / Ampere: the ported internals only: the registry row decides
    assert (
        set(R.native_internals(ARCH_SM80))
        == {
            Internal.GEOM_PREP,
            Internal.MOMENTS_FWD,
            Internal.MOMENTS_BWD,
            Internal.COL_SEGSUM,
            Internal.FUSED_EMBEDDING_EMBED_FWD,
            Internal.FUSED_EMBEDDING_EMBED_BWD,
            Internal.POSTLAYER_MID,
            Internal.GEMM_CORE,
            Internal.ATTN_FWD_HIGH_PRECISION,
            Internal.ATTN_BWD,
            Internal.ATTN_FWD,
            Internal.ATTN_BWD_HIGH_PRECISION,  # the sm_80 high_precision reach bwd half, release-only
            Internal.ROWS,  # per-OP native rows (SharedRows: today only the layer-0 input-norm backward run_p3_in; the rest take the torch twin)
        }
    )
    assert R.arch_name(ARCH_SM103A) == "sm_103a" and R.arch_name((12, 0)) == "sm_120"


def test_global_registry_is_untouched():
    from nvalchemi_models.models.chi._kernels import _operations as G

    assert (
        G._ACCEPTED_CAPABILITIES == ((10, 3), (10, 0)) and "list_attention_forward" in G.CUTE_SPECS
    )


def test_ported_gemm_core_row_serves_every_bundle():
    """The Hopper / Ampere gemm_core row serves the layer phases (small-M families) and the head / embedding GEMM chains (the x6 family,
    ``gemm_core_head_embed_x6``: kernel/sm90 + kernel/sm80)."""
    from nvalchemi_models.models.chi._backends.cute.planning import contracts

    for arch in (ARCH_SM90, ARCH_SM80):
        assert internal_spec(Internal.GEMM_CORE, arch).bundles == (
            R.Bundle.LAYER_FWD,
            R.Bundle.LAYER_BWD,
            R.Bundle.EMBEDDING_FWD,
            R.Bundle.EMBEDDING_BWD,
            R.Bundle.HEAD_FWD,
        )
        for b, want in (
            (R.Bundle.LAYER_FWD, "native"),
            (R.Bundle.HEAD_FWD, "native"),
            (R.Bundle.EMBEDDING_FWD, "native"),
        ):
            assert contracts._stage(Internal.GEMM_CORE, arch, {}, b).impl == want, (arch, b)


def test_high_precision_attention_pair_is_served_on_sm90_and_sm80_up_to_1024_slots():
    """The high_precision reach attention is a PAIR on sm_90 and on sm_80: both rows native, same slot limit."""
    for internal in (Internal.ATTN_FWD_HIGH_PRECISION, Internal.ATTN_BWD_HIGH_PRECISION):
        assert kernel_usable(internal, ARCH_SM90) and internal_spec(internal, ARCH_SM90).validated
        assert internal_spec(internal, ARCH_SM90).max_slots == 1024
        assert internal_spec(internal, ARCH_SM103A).max_slots == 8192
    for internal in (Internal.ATTN_FWD_HIGH_PRECISION, Internal.ATTN_BWD_HIGH_PRECISION):
        assert (
            kernel_usable(internal, ARCH_SM80)
            and internal_spec(internal, ARCH_SM80).max_slots == 1024
        )
