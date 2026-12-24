# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The run-time options a ChiModel computes with equal the released checkpoints' own, for every option that changes what the torch model
computes or accepts. A native record carries the construction only; a ChiModel builds its potential with ``model.INFERENCE_RUNTIME`` (the
options uniform across the releases), and per-model options come from the checkpoint's record.

``SHIPPED`` is the released checkpoints' ``config.json`` values of the classified options (small / mid / large / teacher). ``CLASS``:
options ``load_release`` re-points from the precision class (never from the record). Per-model options (``linear_gemm_impl``) come from the
checkpoint's serving record (``ChiServing``, written only when not the default). ``ROUTE_ONLY``: options that change neither the
function nor the accepted inputs (training-only or a scheduling route), which keep the package default."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from nvalchemi_models.models.chi.model import INFERENCE_RUNTIME, ChiModel
from tests._support.families.chi import _config

# released config.json values (the four shipped checkpoints; their ``head_gemm_impl`` "six_term" is the native model's one head GEMM,
# not a construction field at that value)
SHIPPED = {
    "small": {"lattice_max_neighbors": 1024, "linear_gemm_impl": "torch"},
    "mid": {"lattice_max_neighbors": 1024, "linear_gemm_impl": "torch"},
    "large": {"lattice_max_neighbors": 1024, "linear_gemm_impl": "torch"},
    "teacher": {"lattice_max_neighbors": 1024, "linear_gemm_impl": "bf16w"},
}  # fmt: skip
# the releases' kernel routing options are not options of the native model: they are not part of the construction, and the fused list layer follows from the construction (``ChiSettings.uses_list_attention``)
CLASS = ("kernel_precision",)  # load_release: KERNEL_PRECISION[high_precision]
ROUTE_ONLY = (
    "lattice_overflow_check",  # sync / deferred check of the same capacity (the optimized execution checks every result)
    # the list width a call is built at / the list kernels' slot capacity: every live image within the capacity is kept either way
    # (not the function). The teacher ships 768 / 768; it is not carried: the package's auto width is the more permissive one
    "list_slots",
    "list_attn_capacity",
)
UNIFORM = sorted(k for k in SHIPPED["small"] if len({repr(SHIPPED[m][k]) for m in SHIPPED}) == 1)
PER_MODEL = sorted(set(SHIPPED["small"]) - set(UNIFORM))


def _value(cfg, key):
    v = getattr(cfg, key)
    return tuple(v) if isinstance(v, (list, tuple)) else v


def test_uniform_options_are_the_inference_profile():
    """Every option uniform across the releases is in INFERENCE_RUNTIME with that value, and a ChiModel computes with it."""
    assert UNIFORM == ["lattice_max_neighbors"]
    cfg = ChiModel(_v3_config(), device="cpu").potential.config
    for key in UNIFORM:
        assert _value(INFERENCE_RUNTIME, key) == SHIPPED["small"][key], key
        assert _value(cfg, key) == SHIPPED["small"][key], key


def _v3_config():
    """A small construction of the v3 list layer (the shipped models' layout: the fused list layer's contract)."""
    from nvalchemi_models.models.chi._settings import ChiSettings
    from tests.models.chi._systems import builder_args
    from tests.models.chi._v3_builders import SHIPPED_EMBED_DIMS, base_cfg, heads_spec, v3_cfg

    args = builder_args(hidden=256, intermediate=512, layers=1, num_heads=8)
    cfg = {**base_cfg(), **v3_cfg(args), **SHIPPED_EMBED_DIMS, "heads": heads_spec(False)}
    return ChiSettings(**cfg).construction


def test_a_layer_outside_the_fused_list_contract_takes_the_dense_attention():
    """A construction outside the fused list layer's contract (the contract-test layer) builds and computes with the dense attention; the
    other profile options still apply. The v3 list layer runs the fused list layer."""
    cfg = ChiModel(_config(), device="cpu").potential.config
    assert not cfg.uses_list_attention() and cfg.lattice_max_neighbors == 1024
    assert cfg.list_attn_contract_violation() is not None  # the reason is visible
    v3 = ChiModel(_v3_config(), device="cpu").potential.config
    assert v3.list_attn_contract_violation() is None and v3.uses_list_attention()


def test_a_per_model_option_comes_from_the_serving_record():
    """``ChiServing.linear_gemm_impl`` sets the potential's decoder-linear GEMM; unset, the package default; written only when set."""
    from nvalchemi_models.models.chi.checkpoint import ChiServing

    assert ChiModel(_config(), device="cpu").potential.config.linear_gemm_impl == "torch"
    srv = ChiServing(linear_gemm_impl="bf16w")
    assert (
        ChiModel(_config(), serving=srv, device="cpu").potential.config.linear_gemm_impl == "bf16w"
    )
    assert "linear_gemm_impl" not in ChiServing().model_dump(mode="json")
    assert ChiServing.model_validate(srv.model_dump(mode="json")) == srv


def test_every_option_is_classified():
    """No run-time option is left unclassified (a new one must be put in SHIPPED, CLASS or ROUTE_ONLY)."""
    from nvalchemi_models.models.chi._settings import ChiRuntimeOptions

    derived = {
        "regress_forces",
        "regress_stress",
        "direct_forces",
    }  # derived from the heads at the model build
    # host / training / data-pipeline settings that never reach an inference call
    host = {"use_compile", "max_atoms_per_pack", "fixed_num_packs", "max_num_samples_per_batch", "fmax_filter", "spin_override"}  # fmt: skip
    known = set(SHIPPED["small"]) | set(CLASS) | set(ROUTE_ONLY) | derived | host
    assert set(ChiRuntimeOptions.model_fields) <= known, sorted(
        set(ChiRuntimeOptions.model_fields) - known
    )


_NATIVE = os.environ.get(
    "CHI_TEST_NATIVE_DIR"
)  # a directory of converted checkpoints: <model>/model.safetensors


@pytest.mark.skipif(
    not _NATIVE, reason="CHI_TEST_NATIVE_DIR (the converted release checkpoints) not set"
)
@pytest.mark.parametrize("model", sorted(SHIPPED))
def test_converted_checkpoint_computes_with_its_release_options(model):
    path = Path(_NATIVE) / model / "model.safetensors"
    if not path.is_file():
        pytest.skip(f"no converted {model} checkpoint under CHI_TEST_NATIVE_DIR")
    cfg = ChiModel.from_checkpoint(str(path), device="cpu").potential.config
    bad = {k: (_value(cfg, k), v) for k, v in SHIPPED[model].items() if _value(cfg, k) != v}
    assert not bad, f"{model}: (effective, released) differ: {bad}"
