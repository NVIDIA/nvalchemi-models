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

"""Release optimized execution never falls back SILENTLY: one negative test per removed fallback, each asserting the typed error (type + code) instead of a path-1 / torch-twin serve."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute import spec as spec_mod
from nvalchemi_models.models.chi._backends.cute.spec import kernel_package
from tests.models.chi._release_fakes import _FakePipeline, _model, _packed, _runtime

R, _WHY = kernel_package()
pytestmark = pytest.mark.skipif(R is None, reason=f"kernel package absent: {_WHY}")


def _rrm():
    return __import__(f"{R.__name__}.route_report", fromlist=["route_report"])


def _strict_or_no_fallback(monkeypatch, strict: bool) -> dict:
    if strict:
        monkeypatch.setattr(
            "nvalchemi_models.models.chi._backends.cute.planning.route_report.FORCE_STRICT", True
        )
        return {}
    return {}


#  allow_reference_stages defaults to False
@pytest.mark.parametrize("strict", [True, False])
def test_partly_native_plan_is_a_typed_refusal_by_default(monkeypatch, strict):
    """A plan with one native stage and one on the torch reference is refused: ``RuntimeRefused`` code ``native`` naming the skip
    reasons, the pipeline never runs."""
    model = _model()
    fake = _FakePipeline(k=1, native=False, partial=True)
    rt = _runtime(model, fake, cuda_graph=False, **_strict_or_no_fallback(monkeypatch, strict))
    with pytest.raises(_rrm().RuntimeRefused) as ei:
        rt.predict(_packed(model))
    exc = ei.value
    assert (
        exc.code == "native" and "layer_fwd" in str(exc) and "reference stages refused" in str(exc)
    )
    assert fake.runs == 0 and not rt.partial_reasons


# ------------------------------------------------------------------- _plan_refusal: no ImportError / NotImplementedError catch
@pytest.mark.parametrize("err", [ImportError, ModuleNotFoundError, NotImplementedError])
def test_call_time_import_or_not_implemented_error_propagates_instead_of_path_1(monkeypatch, err):
    """A call-time ImportError / NotImplementedError is not served by canonical execution: it propagates as the real error."""
    model = _model()
    rt = _runtime(model, _FakePipeline(k=1), cuda_graph=False)
    boom = err("a bundle sibling did not import at call time")

    def refuse(*a, **k):
        raise boom

    monkeypatch.setattr(rt, "predict_release", refuse)
    with pytest.raises(err) as ei:
        rt.predict(_packed(model))
    assert ei.value is boom


def test_bundle_unsupported_stays_the_only_plan_refusal():
    from nvalchemi_models.models.chi._backends.cute.runtime import _plan_refusal

    assert "memory_budget" in _plan_refusal(
        R.contracts.MemoryBudgetExceeded("save=full over budget")
    )
    assert "arena_capacity" in _plan_refusal(R.contracts.ArenaCapacityError("arena"))
    for exc in (
        ImportError("x"),
        ModuleNotFoundError("x"),
        NotImplementedError("x"),
        AttributeError("x"),
        RuntimeError("x"),
    ):
        assert _plan_refusal(exc) is None, type(exc).__name__


#  owned lists never build in torch behind a native request
def _owned_inputs(n=8):
    from nvalchemi_models.models.chi._backends.cute.embedding.torch_stages import (
        cell_geometry_reference,
    )

    g = torch.Generator().manual_seed(0)
    pos = torch.rand(n, 3, generator=g) * 6.0
    cell, pbc = torch.eye(3) * 6.0, torch.ones(3, dtype=torch.bool)
    sid = torch.zeros(n, dtype=torch.int32)
    _, _, cell_pa, inv_pa, pbc_pa = cell_geometry_reference(cell[None], pbc[None], sid[None])
    am = torch.ones(n, dtype=torch.int32)
    return pos, cell_pa[0].contiguous(), inv_pa[0].contiguous(), pbc_pa[0].contiguous(), am, sid


@pytest.mark.parametrize(
    "why",
    [
        "slots=4096 exceeds the sm_90 limit 2048 of the ported list_images routes",
        "no native list_images for this device (arch / DSL)",
    ],
)
def test_image_lists_native_request_past_the_arch_cap_is_a_typed_refusal(monkeypatch, why):
    """``image_lists(native=True)`` where ``list_call_rows`` refuses (slots above the H/A ``geom_prep`` cap 2048, no native list_images)
    raises ``BundleUnsupported`` code ``owned_lists_not_native`` with the reason. The torch
    builder stays reachable only by asking for it (``native=False``: reference pipelines, tests)."""
    from nvalchemi_models.models.chi._backends.cute.periodic_dense import step as PDS

    monkeypatch.setattr(PDS, "list_call_rows", lambda device, slots: (None, why))
    pos, cell_pa, inv_pa, pbc_pa, am, sid = _owned_inputs()
    with pytest.raises(R.contracts.BundleUnsupported) as ei:
        PDS.image_lists(pos, cell_pa, inv_pa, pbc_pa, am, sid, 3.0, 4096, 0, pos.shape[0], True)
    assert ei.value.code == PDS.OWNED_LISTS_NOT_NATIVE == "owned_lists_not_native" and why in str(
        ei.value
    )
    nd, ndist, ncol, cnt = PDS.image_lists(
        pos, cell_pa, inv_pa, pbc_pa, am, sid, 3.0, 64, 0, pos.shape[0], False
    )
    assert nd.shape == (pos.shape[0], 64, 3) and cnt.shape == (
        pos.shape[0],
    )  # the asked reference still builds


#  kernel_package "absent" means the package itself
def _fake_import(monkeypatch, exc):
    def imp(name):
        raise exc

    monkeypatch.setattr(spec_mod, "importlib", SimpleNamespace(import_module=imp))


# the seam, the implementation and their root package, from the release spec itself (rename-proof for a re-rooted package)
_ABSENT_NAMES = (*spec_mod._KERNEL_PACKAGES, spec_mod._KERNEL_PACKAGES[0].rsplit(".", 1)[0])


@pytest.mark.parametrize("name", _ABSENT_NAMES, ids=["seam", "impl", "root"])
def test_kernel_package_absent_only_for_the_package_itself(monkeypatch, name):
    _fake_import(monkeypatch, ModuleNotFoundError(f"No module named {name!r}", name=name))
    mod, why = kernel_package()
    assert mod is None and "unavailable" in why and "ModuleNotFoundError" in why


@pytest.mark.parametrize(
    "exc",
    [
        ModuleNotFoundError(
            "No module named 'cutlass'", name="cutlass"
        ),  # a DSL dependency missing: a broken install
        ModuleNotFoundError(
            "No module named 'nvalchemi_models.models.chi._backends.cute.planning.foo'",
            name="nvalchemi_models.models.chi._backends.cute.planning.foo",
        ),  # a submodule
        ModuleNotFoundError("no name"),  # name None
        ImportError("cannot import name 'UNIFORM_SAMPLE_FLAG'"),
        AttributeError("module 'nvalchemi_models.models.chi._kernels' has no attribute 'release'"),
        RuntimeError("cutlass DSL: unsupported version"),
    ],
)
def test_kernel_package_broken_import_propagates_not_absent(monkeypatch, exc):
    """Any other import failure is not read as "package absent": it propagates with its traceback."""
    _fake_import(monkeypatch, exc)
    with pytest.raises(type(exc)) as ei:
        kernel_package()
    assert ei.value is exc


# ------------------------------------------------------------------- raw OOMs -> the typed memory refusal
def test_stage_oom_refusal_is_device_out_of_memory():
    from nvalchemi_models.models.chi._backends.cute.runtime import stage_oom_refusal

    oom = torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 62.00 MiB.")
    out = stage_oom_refusal(oom, "dispersion_addback", 1000, "1000 atoms in 1 system(s)")
    assert isinstance(out, R.contracts.DeviceOutOfMemory) and isinstance(
        out, R.contracts.BundleUnsupported
    )
    assert (
        out.code == "stage_oom"
        and out.stage == "dispersion_addback"
        and out.rows == 1000
        and out.__cause__ is oom
    )
    assert "Tried to allocate 62.00 MiB" in str(out) and "1000 atoms" in str(out)


# ------------------------------------------------------------------- the periodic dense refusal keeps its code and cause
@pytest.mark.parametrize("strict", [True, False])
def test_periodic_dense_memory_refusal_keeps_its_code_and_cause_through_predict(
    monkeypatch, strict
):
    """``predict``: the periodic dense route's ``MemoryBudgetExceeded`` (kernel side ``_oom_refusal``) is
    raised as the typed ``PeriodicDenseRouteRefused`` with code ``memory_budget`` and that exception as ``__cause__``, never flattened to a bare
    RuntimeError without a code (an 80 GB card at 16k atoms of the teacher high-precision water box)."""
    from nvalchemi_models.models.chi._backends.cute import runtime as rtm

    model = _model()
    rt = _runtime(
        model, _FakePipeline(k=1), cuda_graph=False, **_strict_or_no_fallback(monkeypatch, strict)
    )
    mbe = R.contracts.MemoryBudgetExceeded(
        "periodic dense: 16000 atoms: DEVICE OUT OF MEMORY on the tiles route"
    )

    def refuse(batch, **kw):  # predict hands the route md_io / structure_key / stress_3x3
        raise rtm._Refused(str(mbe), mbe.code) from mbe

    monkeypatch.setattr(rt, "_periodic_dense_ok", lambda batch: True)
    monkeypatch.setattr(rt, "predict_periodic_dense", refuse)
    with pytest.raises(_rrm().PeriodicDenseRouteRefused) as ei:
        rt.predict(_packed(model))
    exc = ei.value
    assert isinstance(exc, RuntimeError) and exc.code == "memory_budget" and exc.__cause__ is mbe
    assert "DEVICE OUT OF MEMORY on the tiles route" in str(exc)


# ------------------------------------------------------------------- batch 2: no fallback option; canonical execution only when selected
def test_default_is_a_typed_refusal_naming_the_reference_remedy(monkeypatch):
    """A plan refusal raised to the user is the typed ``RuntimeRefused`` (code, cause) whose message names the remedy
    ``release_bundles='reference'``; nothing is served by canonical execution (``OptimizedOptions`` has no ``fallback`` field)."""
    from nvalchemi_models.models.chi._backends.cute import OptimizedOptions
    from nvalchemi_models.models.chi._backends.cute.runtime import REFERENCE_REMEDY

    assert not hasattr(OptimizedOptions(high_precision=True), "fallback")
    model = _model()
    fake = _FakePipeline(k=1, native=False)
    rt = _runtime(model, fake, cuda_graph=False)
    with pytest.raises(_rrm().RuntimeRefused) as ei:
        rt.predict(_packed(model))
    exc = ei.value
    assert (
        exc.code == "native"
        and REFERENCE_REMEDY in str(exc)
        and "canonical execution runs the torch reference" in str(exc)
    )
    assert str(exc).count(REFERENCE_REMEDY) == 1 and fake.runs == 0


def test_pipeline_not_built_at_predict_is_typed_with_the_remedy(monkeypatch):
    """A runtime without a pipeline that is NOT the explicit reference run (a runtime built by hand; the loader raises every build failure)
    refuses typed (code ``pipeline_not_built``) instead of serving canonical execution."""
    model = _model()
    rt = _runtime(model, None, cuda_graph=False)
    rt.options.release_bundles = "auto"  # not the explicit reference run
    rt.unavailable_reason = "release pipeline not built (KeyError: 'x')"
    with pytest.raises(_rrm().RuntimeRefused) as ei:
        rt.predict(_packed(model))
    assert (
        ei.value.code == "pipeline_not_built"
        and "canonical execution runs the torch reference" in str(ei.value)
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the loader builds the pipeline on a CUDA device only"
)
def test_load_release_of_a_model_outside_the_contract_raises_typed_at_load(monkeypatch):
    """``build_model_spec`` / ``build_pipeline`` refusing the model (``ModelOutsideContract`` / ``BundleUnsupported``) is a typed refusal AT
    LOAD: code ``model_outside_contract`` (or the refusal's own), the build error the cause, the remedy in the message (canonical execution runs such a model
    only as the explicit ``release_bundles='reference'``). Any OTHER build error propagates as itself."""
    from nvalchemi_models.models.chi._backends.cute import load_release
    from nvalchemi_models.models.chi._backends.cute import loader as loader_mod
    from nvalchemi_models.models.chi._serving.spec import (
        MODEL_OUTSIDE_CONTRACT,
        ModelOutsideContract,
    )

    monkeypatch.setattr(
        loader_mod, "arch_unsupported_reason", lambda *a: None
    )  # any GPU of the box (an L4 has no registry row)
    boom = ModelOutsideContract(
        "the release pipeline handles ONE stacked head group, the model has ['a', 'b']"
    )

    def refuse(model):
        raise boom

    monkeypatch.setattr(loader_mod, "build_model_spec", refuse)
    model = _model().to("cuda")
    with pytest.raises(_rrm().RuntimeRefused) as ei:
        load_release(model=model, high_precision=True, device="cuda")
    assert (
        ei.value.code == MODEL_OUTSIDE_CONTRACT == "model_outside_contract"
        and ei.value.__cause__ is boom
    )
    assert "ONE stacked head group" in str(
        ei.value
    ) and "canonical execution runs the torch reference" in str(ei.value)
    assert (
        load_release(
            model=model,
            high_precision=True,
            device="cuda",
            release_bundles="reference",
        ).pipeline
        is None
    )  # the explicit reference run
    bug = RuntimeError("a DSL error while building the packs")

    def broken(model):
        raise bug

    monkeypatch.setattr(loader_mod, "build_model_spec", broken)
    with pytest.raises(RuntimeError) as ei:
        load_release(model=model, high_precision=True, device="cuda")
    assert ei.value is bug  # propagates as itself, never a path-1 runtime


@pytest.mark.parametrize("case", ["cpu", "package_absent"])
def test_cpu_and_absent_kernel_package_raise_typed_at_load_and_only_reference_serves_path_1(
    monkeypatch, case
):
    """A non-CUDA device or an absent kernel package is the typed ``RuntimeRefused`` at load (codes
    ``no_cuda_device`` / ``kernel_package_absent``) naming ``release_bundles='reference'``, the explicit reference run, which serves canonical execution."""
    from nvalchemi_models.models.chi._backends.cute import load_release
    from nvalchemi_models.models.chi._backends.cute import loader as loader_mod

    if case == "package_absent":
        why = "release kernel package unavailable (ModuleNotFoundError: No module named 'nvalchemi_models.models.chi._kernels')"
        monkeypatch.setattr(loader_mod, "kernel_package", lambda: (None, why))
    model = _model()
    with pytest.raises(_rrm().RuntimeRefused) as ei:
        load_release(model=model, high_precision=True, device="cpu")
    code = {"cpu": "no_cuda_device", "package_absent": "kernel_package_absent"}[case]
    assert ei.value.code == code and "canonical execution runs the torch reference" in str(ei.value)
    rt = load_release(model=model, high_precision=True, device="cpu", release_bundles="reference")
    assert rt.pipeline is None
    assert rt.predict(_packed(model)).path == "torch"


# ------------------------------------------------------------------- fallback removal, batch 2: every remaining row typed
# One negative test per release fallback that was removed: the typed error (type + code + remedy) instead of a served call. Related
# cases live in test_capture_failure_strict.py, backends/cute/planning/test_embedding.py, test_periodic_dense_release.py,
# test_rows_shared_perop.py and test_periodic_tables_arch.py.


def _pd_batch(p=1, s=1):
    return SimpleNamespace(
        pbc=torch.ones(s, 3, dtype=torch.bool), dataset_id=torch.zeros(1, s, dtype=torch.long),
        sample_mask=torch.ones(1, s, dtype=torch.bool), pos=torch.zeros(p, 8, 3), cell=torch.zeros(s, 3, 3), meta=None,
    )  # fmt: skip


def _pd_runtime(monkeypatch, arch=(10, 3), **opts):
    model = _model()
    fake = _FakePipeline(k=1)
    fake.arch = arch
    rt = _runtime(model, fake, cuda_graph=False, dense_periodic="image_sum", **opts)
    rt.facts = dataclasses.replace(rt.facts, dense_dead=(False,))  # dataset 0: the dense group live
    return rt


@pytest.mark.parametrize(
    "case,code",
    [
        ("arch", "periodic_dense_arch"),
        ("heads", "periodic_dense_heads"),
        ("systems", "periodic_dense_one_system"),
    ],
)
def test_periodic_dense_route_edges_carry_stable_codes(monkeypatch, case, code):
    """Each refusal of the periodic dense route (an ungated arch, too many dense heads, several systems per call) carries its stable code."""
    from nvalchemi_models.models.chi._backends.cute import runtime as rtm

    rt = _pd_runtime(monkeypatch, arch=(12, 0) if case == "arch" else (10, 3))
    heads_why = "periodic dense release route: 6 dense heads" if case == "heads" else None
    monkeypatch.setattr(rtm, "dense_heads_error", lambda cfg: heads_why)
    batch = _pd_batch(p=2 if case == "systems" else 1)
    with pytest.raises(rtm._Refused) as ei:
        rt._periodic_dense_ok(batch)
    assert ei.value.code == code


@pytest.mark.parametrize("code", ["periodic_dense_arch", "memory_budget", "periodic_slots"])
def test_periodic_dense_refusal_is_typed_and_never_served_by_path_1(monkeypatch, code):
    """The periodic dense refusal raises ``PeriodicDenseRouteRefused`` with the route's code and the remedy; canonical execution never
    serves it."""
    from nvalchemi_models.models.chi._backends.cute import runtime as rtm
    from nvalchemi_models.models.chi._backends.cute.runtime import REFERENCE_REMEDY

    rt = _pd_runtime(monkeypatch)

    def refuse(batch):
        raise rtm._Refused(f"the route refused ({code})", code)

    monkeypatch.setattr(rt, "_periodic_dense_ok", refuse)
    served = []
    monkeypatch.setattr(rt, "predict_torch", lambda batch: served.append(1))
    with pytest.raises(_rrm().PeriodicDenseRouteRefused) as ei:
        rt.predict(_packed(rt.model))
    assert ei.value.code == code and REFERENCE_REMEDY in str(ei.value) and not served


@pytest.mark.parametrize(
    "exc_factory,code,typ",
    [
        (lambda: R.contracts.ArenaCapacityError("arena 9 GiB > 4 GiB free"), "arena_capacity", "RuntimeRefused"),
        (lambda: R.BundleUnsupported("rows=200000 above the max", "rows_above_max"), "rows_above_max", "ReleaseEnvelopeRefused"),
        (lambda: R.BundleUnsupported("attention terms", "attention_terms"), "attention_terms", "RuntimeRefused"),
    ],
)  # fmt: skip
def test_plan_refusals_are_typed_with_their_code_and_never_cached_as_a_route(
    monkeypatch, exc_factory, code, typ
):
    """A plan refusal raises its typed error (the envelope codes as ``ReleaseEnvelopeRefused``) with the code and the remedy,
    every call (no refused-bucket cache: the second call plans again and refuses again)."""
    model = _model()
    rt = _runtime(model, _FakePipeline(k=1), cuda_graph=False)
    calls = []

    def refuse(*a, **k):
        calls.append(1)
        raise exc_factory()

    monkeypatch.setattr(rt, "predict_release", refuse)
    for n in (1, 2):
        with pytest.raises(_rrm().RuntimeRefused) as ei:
            rt.predict(_packed(model))
        assert (
            type(ei.value).__name__ == typ
            and ei.value.code == code
            and "canonical execution runs the torch reference" in str(ei.value)
        )
        assert len(calls) == n
    assert not hasattr(rt, "_refused")


def test_capacity_retries_exhausted_carries_a_code(monkeypatch):
    """The last bare refusal of ``predict_release`` (the image list never settled in 8 re-plans) has the code ``capacity_retries_exhausted``."""
    from nvalchemi_models.models.chi._backends.cute import runtime as rtm

    model = _model()
    rt = _runtime(model, _FakePipeline(k=1), cuda_graph=False)

    def overflow_forever(out, b, batch, key3):
        raise R.CapacityOverflow(1, 1)

    monkeypatch.setattr(rt, "_overflow_gate", overflow_forever)
    monkeypatch.setattr(rt, "_grow_slots", lambda *a, **k: None)
    with pytest.raises(rtm._Refused) as ei:
        rt.predict_release(_packed(model))
    assert ei.value.code == "capacity_retries_exhausted"
    with pytest.raises(_rrm().RuntimeRefused) as ei:
        rt.predict(_packed(model))
    assert (
        ei.value.code == "capacity_retries_exhausted"
        and "canonical execution runs the torch reference" in str(ei.value)
    )


def test_arch_unsupported_reason_names_the_gpu_and_its_compute_capability(monkeypatch):
    """A GPU without a release registry row (sm_86, sm_89 L4 / L40, sm_120...) is named with its compute capability; the four release
    archs (and CPU) are not refused."""
    from nvalchemi_models.models.chi._backends.cute.runtime import arch_unsupported_reason

    reg = __import__(
        "nvalchemi_models.models.chi._backends.cute.planning.kernel_table", fromlist=["registry"]
    )
    assert (
        reg.arch_listed((10, 3))
        and reg.arch_listed((10, 0))
        and reg.arch_listed((9, 0))
        and reg.arch_listed((8, 0))
    )
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "NVIDIA L4")
    for arch in ((8, 9), (8, 6), (12, 0)):
        assert not reg.arch_listed(arch)
        why = arch_unsupported_reason(R, arch, "cuda:0")
        assert (
            f"compute capability {arch[0]}.{arch[1]}" in why
            and f"sm_{arch[0]}{arch[1]}" in why
            and "NVIDIA L4" in why
        )
    assert arch_unsupported_reason(R, (9, 0), "cuda:0") is None
    assert arch_unsupported_reason(R, (8, 9), "cpu") is None


def test_a_plan_with_no_native_stage_on_an_unlisted_gpu_is_arch_unsupported(monkeypatch):
    """The no-native-route refusal on an unlisted arch is code ``arch_unsupported``
    naming the GPU, not the generic ``native``."""
    from nvalchemi_models.models.chi._backends.cute import runtime as rtm

    model = _model()
    fake = _FakePipeline(k=1, native=False)
    rt = _runtime(model, fake, cuda_graph=False)
    monkeypatch.setattr(
        rtm,
        "arch_unsupported_reason",
        lambda R_, arch, dev: "no release kernels for NVIDIA L4 (compute capability 8.9, sm_89)",
    )
    with pytest.raises(_rrm().RuntimeRefused) as ei:
        rt.predict(_packed(model))
    assert (
        ei.value.code == "arch_unsupported"
        and "sm_89" in str(ei.value)
        and "canonical execution runs the torch reference" in str(ei.value)
    )
    assert fake.runs == 0


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the loader checks the arch of a CUDA device"
)
def test_load_release_on_an_unlisted_gpu_is_arch_unsupported_at_load(monkeypatch):
    """``load_release`` on a GPU without a release registry row raises ``RuntimeRefused`` code ``arch_unsupported`` naming the
    compute capability and the remedy; ``release_bundles='reference'`` is the explicit canonical execution (it runs on any CUDA GPU)."""
    from nvalchemi_models.models.chi._backends.cute import load_release
    from nvalchemi_models.models.chi._backends.cute import loader as loader_mod

    why = "no release kernels for NVIDIA L4 (compute capability 8.9, sm_89): the release registry lists sm_103a, sm_100a, sm_90a, sm_80"
    monkeypatch.setattr(loader_mod, "arch_unsupported_reason", lambda R_, arch, dev: why)
    model = _model().to("cuda")
    with pytest.raises(_rrm().RuntimeRefused) as ei:
        load_release(model=model, high_precision=True, device="cuda")
    assert ei.value.code == "arch_unsupported" and "compute capability 8.9" in str(ei.value)
    assert "canonical execution runs the torch reference" in str(ei.value)
    assert (
        load_release(
            model=model,
            high_precision=True,
            device="cuda",
            release_bundles="reference",
        ).pipeline
        is None
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the loader checks the arch of a CUDA device"
)
def test_load_release_on_this_gpu_follows_its_registry_row():
    """A GPU the release registry does not list (sm_120, sm_89...) refuses at load, code
    ``arch_unsupported`` naming its compute capability and the reference remedy; a listed GPU is never refused for its arch. The test that
    must run on every CUDA GPU (the arch guard keeps it on an unlisted one)."""
    from nvalchemi_models.models.chi._backends.cute import load_release

    reg = __import__(
        "nvalchemi_models.models.chi._backends.cute.planning.kernel_table", fromlist=["registry"]
    )
    major, minor = torch.cuda.get_device_capability()
    model = _model().to("cuda")
    code, msg, err = None, "", None
    try:
        load_release(model=model, high_precision=True, device="cuda")
    except Exception as e:  # noqa: BLE001  any refusal on a listed GPU (the tiny model's own envelope) is fine; only its arch is checked
        code, msg, err = getattr(e, "code", None), str(e), e
    if reg.arch_listed((major, minor)):
        assert code != "arch_unsupported", msg
    else:
        assert isinstance(err, _rrm().RuntimeRefused) and code == "arch_unsupported", repr(err)
        assert (
            f"compute capability {major}.{minor}" in msg
            and "canonical execution runs the torch reference" in msg
        )


#  the graph-parallel geometry twins
@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the refusal is of a kernel-mode CUDA call"
)
def test_rect_tile_csr_without_the_kernel_is_refused_on_cuda(monkeypatch):
    """A kernel-mode CUDA ``local_rect_tile_csr`` the installed builder does not take (no kernel for the arch, a misaligned row_start) is
    ``BundleUnsupported`` code ``rect_tile_csr_not_native``; the torch builder
    stays the reference (``kernel_impl: reference`` -> tile_csr mode ``torch``) and the CPU route."""
    from nvalchemi_models.models.chi._backends.cute.geometry import tile_csr
    from nvalchemi_models.models.chi._backends.cute.periodic_dense import step as PDS

    monkeypatch.setattr(tile_csr, "rect_tile_csr_native_blocked", lambda *a, **k: None)
    g = torch.Generator().manual_seed(0)
    nc = 256
    pos = (torch.rand(nc, 3, generator=g) * 20.0).cuda()
    am = torch.ones(nc, dtype=torch.bool, device="cuda")
    sid = torch.zeros(nc, dtype=torch.int32, device="cuda")
    dl = torch.ones(nc, dtype=torch.int32, device="cuda")
    with pytest.raises(R.BundleUnsupported) as ei:
        PDS.local_rect_tile_csr(pos, am, sid, dl, 6.0, 128)
    assert ei.value.code == PDS.RECT_TILE_CSR_NOT_NATIVE == "rect_tile_csr_not_native"
    tile_csr._force_mode("torch")
    try:
        rp, cols = PDS.local_rect_tile_csr(
            pos, am, sid, dl, 6.0, 128
        )  # the reference mode: the torch builder
    finally:
        tile_csr._force_mode(None)
    ref = PDS.local_rect_tile_csr(
        pos.cpu(), am.cpu(), sid.cpu(), dl.cpu(), 6.0, 128
    )  # the CPU route
    assert torch.equal(rp.cpu(), ref[0]) and torch.equal(cols.cpu(), ref[1])


#  the CapturedTableStep refusal is not "served eagerly"
def test_a_missing_periodic_kernel_at_capture_propagates_instead_of_an_eager_serve(monkeypatch):
    """``PeriodicDenseSession._capture`` turns a capture-size refusal (a tile list overflow at capture) into an eager serve; a MISSING kernel
    (``periodic_dense_kernel_unavailable``, the CapturedTableStep's native body cannot run) is not a size refusal and propagates typed."""
    from nvalchemi_models.models.chi._backends.cute.periodic_dense import route as PD

    def missing(*a, **k):
        raise R.BundleUnsupported("glue bundle did not load", PD.PERIODIC_DENSE_KERNEL_UNAVAILABLE)

    def band(*a, **k):
        raise R.BundleUnsupported(
            "CapturedTableStep: a kept tile list overflows at capture",
            "periodic_tiles_list_overflow",
        )

    sess = object.__new__(PD.PeriodicDenseSession)
    sess.stats, sess._seen, sess.asked = {"capture_refusals": 0}, {}, "auto"
    st = SimpleNamespace(_pin_rec=None)
    monkeypatch.setattr(PD, "CapturedTableStep", missing)
    with pytest.raises(R.BundleUnsupported) as ei:
        sess._capture("k", st, *(None,) * 9)
    assert (
        ei.value.code == "periodic_dense_kernel_unavailable" and sess.stats["capture_refusals"] == 0
    )
    monkeypatch.setattr(PD, "CapturedTableStep", band)
    assert (
        sess._capture("k", st, *(None,) * 9) is None and sess.stats["capture_refusals"] == 1
    )  # the size refusal: served eagerly


#  refusal by default, no env needed
def test_an_unaccepted_dsl_version_is_named_by_the_registry(monkeypatch):
    """``registry.dsl_unaccepted_reason``: a DSL release other than ``CUTE_DSL_REQUIRED`` is named (version + the gated release); the gated
    release is ``None``."""
    import sys

    from nvalchemi_models.models.chi._kernels import _operations as registry

    monkeypatch.setitem(sys.modules, "cutlass", SimpleNamespace(__version__="4.99.0"))
    why = registry.dsl_unaccepted_reason()
    assert why is not None and "4.99.0" in why and registry.CUTE_DSL_REQUIRED + ".x" in why
    monkeypatch.setitem(
        sys.modules, "cutlass", SimpleNamespace(__version__=registry.CUTE_DSL_REQUIRED + ".1")
    )
    assert registry.dsl_unaccepted_reason() is None


def test_an_unaccepted_dsl_version_is_always_a_typed_refusal_of_the_optimized_execution(
    monkeypatch,
):
    """``registry.cute_usable`` on an importable nvidia-cutlass-dsl other than ``CUTE_DSL_REQUIRED`` raises ``CuteDslVersionUnsupported``
    (no switch: never a silent fallback to the torch reference), on every call; an explicit reference run (``kernel_impl='reference'``,
    a ``route_report.reference_allowed`` context) sees False instead. CPU only: the installed version is patched."""
    import sys

    from nvalchemi_models.models.chi._kernels import _operations as registry

    route_report = _rrm()
    monkeypatch.setitem(sys.modules, "cutlass", SimpleNamespace(__version__="4.8.1"))
    monkeypatch.setattr(registry, "cute_available", lambda: True)
    monkeypatch.setattr(registry, "_CUTE_USABLE", None)
    monkeypatch.setattr(registry, "_CUTE_UNACCEPTED", None)
    monkeypatch.setattr(registry, "_KERNEL_IMPL", "auto")
    monkeypatch.setattr(registry, "_AUTO_REFERENCE", False)
    for _ in range(2):  # the cached verdict refuses again
        with pytest.raises(registry.CuteDslVersionUnsupported, match=r"4\.8\.1.*4\.9\.x"):
            registry.cute_usable()
    with route_report.reference_allowed("explicit reference run (test)"):
        assert registry.cute_usable() is False
    monkeypatch.setattr(registry, "_KERNEL_IMPL", "reference")
    assert registry.cute_usable() is False
    # the gated release is usable, no refusal
    monkeypatch.setitem(sys.modules, "cutlass", SimpleNamespace(__version__="4.9.0"))
    monkeypatch.setattr(registry, "_KERNEL_IMPL", "auto")
    monkeypatch.setattr(registry, "_CUTE_USABLE", None)
    monkeypatch.setattr(registry, "_CUTE_UNACCEPTED", None)
    assert registry.cute_usable() is True


def test_load_release_on_an_unaccepted_dsl_refuses_at_load_without_the_env(monkeypatch):
    """An installed DSL other than the gated release is a typed refusal at LOAD (code ``dsl_version_unsupported``, naming the remedy),
    with nothing forced strict: no runtime and so never a mixed pipeline (part compiled, part torch). The explicit reference still
    loads (canonical execution when asked)."""
    from nvalchemi_models.models.chi._backends.cute import load_release
    from nvalchemi_models.models.chi._backends.cute import loader as loader_mod

    R, why = kernel_package()
    assert R is not None, (
        why
    )  # the kernel package ships with the tree: this refusal is the DSL's, not the package's
    monkeypatch.setattr(
        loader_mod,
        "dsl_unaccepted_reason",
        lambda: "nvidia-cutlass-dsl 4.99.0 is not a release the kernels were gated on",
    )
    model = _model()
    with pytest.raises(_rrm().RuntimeRefused) as ei:
        load_release(model=model, high_precision=True, device="cpu")
    assert ei.value.code == "dsl_version_unsupported" and "4.99.0" in str(ei.value)
    assert "canonical execution runs the torch reference" in str(ei.value)
    assert (
        load_release(
            model=model, high_precision=True, device="cpu", release_bundles="reference"
        ).pipeline
        is None
    )


def _stand_in_dsl(monkeypatch, dsl_cuda_major, torch_cuda):
    """A gated-release ``cutlass`` reporting ``CUDA_VERSION.major == dsl_cuda_major`` (``None``: the attribute is absent) next to a torch whose
    ``version.cuda`` is ``torch_cuda``."""
    import sys

    attrs = {"__version__": "4.9.0"}
    if dsl_cuda_major is not None:
        attrs["CUDA_VERSION"] = SimpleNamespace(major=dsl_cuda_major, minor=4)
    monkeypatch.setitem(sys.modules, "cutlass", SimpleNamespace(**attrs))
    monkeypatch.setattr(torch.version, "cuda", torch_cuda)


@pytest.mark.parametrize(
    ("dsl_major", "torch_cuda", "refused"),
    [
        (12, "13.2", True),  # the CUDA 12 DSL build under a CUDA 13 torch: the refusal
        (13, "13.2", False),  # both CUDA 13 (the DSL's 13.4 build under torch 13.2): served
        (12, "12.9", False),  # a CUDA 12 install end to end
        (13, "12.9", False),  # a newer DSL build than torch
        (12, None, False),  # a CPU torch build: no CUDA to compare
        (None, "13.2", False),  # a DSL that reports no CUDA version: not this check's refusal
    ],
)
def test_a_dsl_cuda_build_older_than_the_torch_cuda_is_named_by_the_registry(
    monkeypatch, dsl_major, torch_cuda, refused
):
    """``registry.dsl_unaccepted_reason`` names a CuTe DSL whose CUDA build (``cutlass.CUDA_VERSION.major``) is older than the torch's CUDA major
    (an install without ``nvidia-cutlass-dsl-libs-cu13`` next to a CUDA 13 torch compiles with the CUDA 12 build, whose periodic dense
    default-class forces are wrong), and the remedy; the other pairings are not refused."""
    from nvalchemi_models.models.chi._kernels import _operations as registry

    _stand_in_dsl(monkeypatch, dsl_major, torch_cuda)
    why = registry.dsl_unaccepted_reason()
    if refused:
        assert why is not None and "CUDA 12" in why and "CUDA 13" in why
        assert "nvalchemi-models[cu13]" in why and "nvidia-cutlass-dsl-libs-cu13" in why
    else:
        assert why is None


def test_a_dsl_cuda_build_older_than_the_torch_cuda_is_a_typed_refusal_of_the_optimized_execution(
    monkeypatch,
):
    """``registry.cute_usable`` raises ``CuteDslVersionUnsupported`` for it (never a silent fallback), on every call; an explicit reference run
    sees False; the matching pairing is usable. CPU only: both versions are patched."""
    from nvalchemi_models.models.chi._kernels import _operations as registry

    route_report = _rrm()
    monkeypatch.setattr(registry, "cute_available", lambda: True)
    monkeypatch.setattr(registry, "_KERNEL_IMPL", "auto")
    monkeypatch.setattr(registry, "_AUTO_REFERENCE", False)
    _stand_in_dsl(monkeypatch, 12, "13.2")
    monkeypatch.setattr(registry, "_CUTE_USABLE", None)
    monkeypatch.setattr(registry, "_CUTE_UNACCEPTED", None)
    for _ in range(2):
        with pytest.raises(
            registry.CuteDslVersionUnsupported, match=r"CUDA 12 build.*CUDA 13 torch"
        ):
            registry.cute_usable()
    with route_report.reference_allowed("explicit reference run (test)"):
        assert registry.cute_usable() is False
    _stand_in_dsl(monkeypatch, 13, "13.2")
    monkeypatch.setattr(registry, "_CUTE_USABLE", None)
    monkeypatch.setattr(registry, "_CUTE_UNACCEPTED", None)
    assert registry.cute_usable() is True


def test_load_release_on_a_dsl_cuda_build_older_than_the_torch_cuda_refuses_at_load(monkeypatch):
    """The refusal is the load's too (code ``dsl_version_unsupported``, naming the remedy); the explicit reference still loads."""
    from nvalchemi_models.models.chi._backends.cute import load_release

    R, why = kernel_package()
    assert R is not None, why
    _stand_in_dsl(monkeypatch, 12, "13.2")
    model = _model()
    with pytest.raises(_rrm().RuntimeRefused) as ei:
        load_release(model=model, high_precision=False, device="cpu")
    assert ei.value.code == "dsl_version_unsupported" and "nvidia-cutlass-dsl-libs-cu13" in str(
        ei.value
    )
    assert (
        load_release(
            model=model, high_precision=False, device="cpu", release_bundles="reference"
        ).pipeline
        is None
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the default-strict rule is the CUDA kernel call's"
)
def test_a_stand_in_fallback_on_cuda_raises_by_default_and_the_reference_still_runs_when_asked(
    monkeypatch,
):
    """Gaps (b) / (c): a torch route behind a CUDA kernel call (the list_col_gather pair, the step's builders: ``note_fallback``) raises
    ``KernelFallback`` with ``FORCE_STRICT`` off; inside an explicit reference run it is served (canonical execution when asked)."""
    rrm = _rrm()
    with pytest.raises(rrm.KernelFallback):
        rrm.note_fallback(
            "list_col_gather.col_scatter_add", "no kernel backend (test)", device="cuda"
        )
    with rrm.reference_allowed("test: the explicit reference run"):
        rrm.note_fallback(
            "list_col_gather.col_scatter_add", "no kernel backend (test)", device="cuda"
        )
