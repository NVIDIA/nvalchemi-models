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

"""The fused FUSED_EMBEDDING embedding rows (``_backends/cute/embedding/fused.py``; bundles ``embedding_forward`` / ``embedding_backward``) on a CPU."""

from __future__ import annotations

import ast
import inspect
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import nvalchemi_models.models.chi._backends.cute.planning as R
from nvalchemi_models.models.chi._backends.cute.embedding import fused as FUSED_EMBEDDING
from nvalchemi_models.models.chi._backends.cute.embedding import stage as E
from nvalchemi_models.models.chi._backends.cute.embedding.weights import (
    embedding_weights_from_state_dict,
)
from nvalchemi_models.models.chi._backends.cute.planning import kernel_state as bundle_state
from nvalchemi_models.models.chi._kernels import _layout as bundle_layout
from nvalchemi_models.models.chi._kernels._operations import BUNDLES
from tests.models.chi import _fake_kernels as fake
from tests.models.chi._arch import skip_unless_arch_folders
from tests.models.chi._optimized import class_id
from tests.models.chi._src_text import contains
from tests.models.chi.conftest import (
    make_synthetic_atomicdata,
    make_tiny_atomistics,
    make_tiny_stacked_heads,
    pack_synthetic_samples,
    set_seed,
)

HIGH_PRECISION, DEFAULT = R.PrecisionClass.HIGH_PRECISION, R.PrecisionClass.DEFAULT
CAPS = (4.0, 6.0)
D = 256
SPEC = R.ModelSpec(
    hidden=D, heads=8, head_dim=32, layers=2, mlp_dim=512, cutoff_caps=(6.0,), num_elements=128
)
KW = {"readout_hidden": 512, "rbf_count": 128}


# ------------------------------------------------------------------------------------------------ vendored bundles
def _run_signature(path: Path, name: str) -> tuple[str, ...]:
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return tuple(a.arg for a in node.args.args)
    raise AssertionError(f"{path}: no def {name}")


def test_fwd_bundle_signature_is_the_problem_contract():
    skip_unless_arch_folders("sm90", "sm80")
    kernel = BUNDLES / "sm100" / FUSED_EMBEDDING.FWD_BUNDLE  # the Blackwell sources
    assert (
        bundle_layout.ENTRIES[("common", FUSED_EMBEDDING.FWD_BUNDLE)] == "entry.py::run"
    )  # the per-arch entry: sm90 / sm80 ports, else kernel.py
    # the contract: 40 inputs + 7 outputs, destination passing; ``run(*args)`` forwards to ``_run_eager``
    sig = _run_signature(kernel / "kernel.py", "_run_eager")
    assert sig == FUSED_EMBEDDING.FUSED_EMBEDDING_FWD_ARGS and len(sig) == 47 and sig[40:] == (
        "x0", "xn0_default", "xn0_hp", "occ", "h_pre", "p2_pre", "node_pre",
    )  # fmt: skip
    src = (kernel / "kernel.py").read_text()
    assert re.search(
        r"^def run\(\*args, long_range_from_list=False\):", src, re.MULTILINE
    )  # + the keyword of the wide-group-over-the-list mode
    assert "_run_eager(*args, long_range_from_list=long_range_from_list)" in src
    for arch in ("sm90", "sm80"):  # the Hopper / Ampere ports take the same 47-argument call
        assert bundle_layout.ENTRIES[(arch, FUSED_EMBEDDING.FWD_BUNDLE)] == "kernel.py::run"
        assert (
            _run_signature(BUNDLES / arch / FUSED_EMBEDDING.FWD_BUNDLE / "kernel.py", "run")
            == FUSED_EMBEDDING.FUSED_EMBEDDING_FWD_ARGS
        ), arch


def test_bwd_bundle_signature_is_the_problem_contract():
    skip_unless_arch_folders("sm90", "sm80")
    kernel = (
        BUNDLES / "sm100" / FUSED_EMBEDDING.BWD_BUNDLE
    )  # arch layout: the Blackwell kernel chain (the sm80 port is a single kernel.py)
    assert (
        bundle_layout.ENTRIES[("sm100", FUSED_EMBEDDING.BWD_BUNDLE)] == "kernel.py"
    )  # ``run(*a, long_range_from_list=, dpos_col=)`` forwards to direct
    # direct.run: 34 inputs + 4 outputs (dpos, virial and the folded finish) + the keyword-only wide / owned-row modes
    sig = _run_signature(kernel / "direct.py", "run")
    assert (
        sig == FUSED_EMBEDDING.FUSED_EMBEDDING_BWD_ARGS
        and len(sig) == 38
        and sig[-4:] == ("dpos", "virial", "forces", "stress")
    )
    own = _run_signature(
        kernel / "direct.py", "run_owned"
    )  # the owned-row mode: the same call + the column output
    assert own == (*FUSED_EMBEDDING.FUSED_EMBEDDING_BWD_ARGS, "dpos_col")
    src = (kernel / "kernel.py").read_text()
    assert re.search(
        r"^def run\(\*a, long_range_from_list=False, dpos_col=None\):", src, re.MULTILINE
    )
    # the Hopper port is a multi-file kernel whose entry takes the same 38-argument call
    sm90 = BUNDLES / "sm90" / FUSED_EMBEDDING.BWD_BUNDLE
    assert bundle_layout.ENTRIES[("sm90", FUSED_EMBEDDING.BWD_BUNDLE)] == "kernel.py::run"
    assert _run_signature(sm90 / "kernel.py", "run") == FUSED_EMBEDDING.FUSED_EMBEDDING_BWD_ARGS


@pytest.mark.parametrize("bundle", [FUSED_EMBEDDING.FWD_BUNDLE, FUSED_EMBEDDING.BWD_BUNDLE])
def test_rule_19_no_inline_ptx_no_mlir_no_torch_math_in_the_bundles(bundle):
    # CuTe API only: no inline PTX, no raw MLIR, no cuBLAS / torch GEMM calls from the kernels' host code
    banned = re.compile(
        r"inline_asm|_mlir|llvm\.|nvvm\.|asm volatile|\btorch\.(mm|matmul|bmm|addmm)\b|F\.linear|cublas",
        re.IGNORECASE,
    )
    for f in (
        f for a in ("sm100", "sm90", "sm80", "common") for f in (BUNDLES / a / bundle).rglob("*.py")
    ):
        for i, line in enumerate(f.read_text().splitlines(), 1):
            if line.lstrip().startswith("#"):
                continue
            assert not banned.search(line), (f.name, i, line.strip())


def test_first_launch_of_each_entry_is_not_pdl():
    """The first kernel launch of ``run`` carries no ``use_pdl`` (it has no predecessor to overlap); every later one does."""
    for mod in ("kernel.py",):
        src = (BUNDLES / "sm100" / FUSED_EMBEDDING.FWD_BUNDLE / mod).read_text()
        i = src.index("def _make_prep_host")
        prep = src[
            i : src.index("\ndef ", i + 1)
        ]  # the whole function (its length depends on the layout)
        assert (
            ".launch(" in prep and "use_pdl" not in prep.split(".launch(", 1)[1].split("def ", 1)[0]
        ), mod
        # with the weight-only prep / fold cached, the moments launch is the first one: its FIRST variant is non-PDL
        i = src.index("def _make_mom_host")
        mom = src[i : src.index("\ndef ", i + 1)]
        assert (
            contains(mom, "use_pdl=not FIRST") and "mom_first" in src and "_make_mom_host(" in src
        ), mod
    # the backward chains: the chain-first ``_k_rows1*`` launch of every backend that has one carries no ``use_pdl``; some later launch passes USE_PDL
    kdir = BUNDLES / "sm100" / FUSED_EMBEDDING.BWD_BUNDLE
    seen = 0
    for f in sorted(kdir.glob("*.py")):
        s = f.read_text()
        firsts = [m.start() for m in re.finditer(r"_k_rows1\w*\(", s)]
        if not firsts:
            continue
        seen += 1
        launches = re.findall(r"\.launch\((.*?)\)\n", s, re.DOTALL)
        for start in firsts:
            seg = s[start:]
            call = re.search(r"\.launch\((.*?)\)\n", seg, re.DOTALL)
            if call and "def " not in seg[: call.start()].split("\n\n")[0]:
                assert "use_pdl" not in call.group(1), (
                    f.name,
                    "chain-first rows1 launch carries use_pdl",
                )
        assert any("use_pdl" in x for x in launches), f.name
    #  fd_direct, cmpc, wave_direct); 3 after the category-1 prune; 1 after the
    # spec-cost prune (the persistent variants and their satellites deleted: direct is the only backend with a chain-first rows1 launch)
    assert seen >= 1, seen


def test_the_forward_bundle_has_no_cross_cta_wait():
    """No spin / flag wait across CTAs in the shipped forward: any ``atomic_add`` with acquire semantics, a ``FLG_SPIN`` bound or a ``const_expr(RED)`` block is a regression."""
    for f in (BUNDLES / "sm100" / FUSED_EMBEDDING.FWD_BUNDLE).glob("*.py"):
        src = f.read_text()
        assert (
            'sem="acquire"' not in src and "FLG_SPIN" not in src and "const_expr(RED)" not in src
        ), f.name


def test_the_forward_entry_returns_the_plan():
    src = (BUNDLES / "sm100" / FUSED_EMBEDDING.FWD_BUNDLE / "kernel.py").read_text()
    body = src[src.index("def _run_eager") : src.index("\ndef run(*args")]
    assert body.rstrip().endswith(
        "return pl"
    )  # ``_backends/cute/embedding/fused.py`` pins the shape-class plan


# ------------------------------------------------------------------------------------------------ selection
def _facts(**over):
    base = {
        "fused_embedding": True, "device": "cuda", "embed_groups": 2, "rbf_count": 128, "readout_hidden": 512, "d": 2048, "rows": 4096,
        "n": 2048, "packs": 2, "slots": 256, "samples": 8, "dense_cutoff": 30.0,
        "spec": R.ModelSpec(hidden=2048, heads=24, head_dim=128, layers=4, mlp_dim=8192, cutoff_caps=(6.0, 30.0),
                            group_heads=(12, 12), num_elements=128),
    }  # fmt: skip
    base.update(over)
    return base


def _admit(monkeypatch, arch=R.ARCH_SM103A, native=True):
    """A CPU run of the selection: ``native_ok`` stands for a CUDA device with the DSL, ``device_arch`` for the device's capability; the registry
    rows of ``Internal.FUSED_EMBEDDING_EMBED_FWD`` / ``FUSED_EMBEDDING_EMBED_BWD`` then decide (availability, rows, rows per pack)."""
    monkeypatch.setattr(
        FUSED_EMBEDDING,
        "native_ok",
        lambda internal, device: native and R.kernel_usable(internal, arch),
    )
    monkeypatch.setattr(FUSED_EMBEDDING, "device_arch", lambda device=None: arch)


def test_the_rows_are_registered_first_and_admit_the_release_scope(monkeypatch):
    assert (
        E.FWD_IMPLS["fused_embedding"][0].name
        == E.BWD_IMPLS["fused_embedding_bwd"][0].name
        == "fused_embedding_fused"
    )
    _admit(monkeypatch)
    for fn in (FUSED_EMBEDDING.fwd_available, FUSED_EMBEDDING.bwd_available):
        assert fn(_facts()) is None
        assert (
            fn(_facts(d=256, rows=16, n=16, packs=1, slots=32, samples=1)) is None
        )  # the smallest bucket
        assert (
            fn(_facts(d=4096, rows=131072, n=131072, packs=1, slots=1024, samples=1 << 24)) is None
        )  # the largest


@pytest.mark.parametrize(
    ("over", "needle"),
    [
        ({"fused_embedding": False}, "fused_embedding=False"),
        ({"device": None}, "no device"),
        ({"d": 192}, "D=192"),
        ({"d": 128}, "D=128"),
        ({"d": 4224}, "D=4224"),
        ({"rows": 4104}, "rows=4104"),
        ({"rows": 131088, "n": 131088, "packs": 1}, "rows=131088"),
        ({"n": 2040}, "N=2040"),
        ({"slots": 48}, "slots=48"),
        ({"slots": 2048}, "slots=2048"),
        ({"slots": 16}, "slots=16"),
        ({"samples": (1 << 24) + 1}, "samples="),
        ({"embed_groups": 3}, "compiled for G=2"),
        ({"rbf_count": 8}, "NB=128"),
        ({"readout_hidden": 64}, "HD=512"),
        ({"dense_cutoff": 31.0}, "> 30"),
        ({"spec": R.ModelSpec(hidden=2048, heads=24, head_dim=128, layers=4, mlp_dim=8192, num_elements=100)}, "num_elements"),
    ],
)  # fmt: skip
def test_refusals_name_their_reason_and_fall_back(monkeypatch, over, needle):
    _admit(monkeypatch)
    for fn in (FUSED_EMBEDDING.fwd_available, FUSED_EMBEDDING.bwd_available):
        why = fn(_facts(**over))
        assert why is not None and needle in why, (over, why)


def test_hopper_serves_the_mid_forward_and_backward(monkeypatch):
    """sm_90: the ported FUSED_EMBEDDING FORWARD and BACKWARD (registry rows ``FUSED_EMBEDDING_EMBED_FWD`` / ``FUSED_EMBEDDING_EMBED_BWD``, Blackwell's rows: no row / pack cap)."""
    _admit(monkeypatch, arch=R.ARCH_SM90)
    small = {"rows": 1024, "n": 512, "packs": 2}
    assert FUSED_EMBEDDING.fwd_available(_facts(**small)) is None
    assert FUSED_EMBEDDING.bwd_available(_facts(**small)) is None
    for fn in (FUSED_EMBEDDING.fwd_available, FUSED_EMBEDDING.bwd_available):
        assert fn(_facts(rows=16384, n=8192, packs=2)) is None
        assert (
            fn(_facts(rows=131072, n=65536, packs=2)) is None
        )  # the Blackwell scale (no H / A cap)
        assert fn(_facts(rows=131072, n=131072, packs=1)) is None


@pytest.mark.parametrize("arch", [R.ARCH_SM90, R.ARCH_SM80])
def test_long_range_from_list_is_served_on_the_ported_archs_within_the_bwd_scope(monkeypatch, arch):
    """The wide group over the list (sm90 / sm80 ports): admitted on both rows; the backward keeps the P = 1, M > 16 scope."""
    _admit(monkeypatch, arch=arch)
    ok = {"rows": 512, "n": 512, "packs": 1, "fused_embedding_long_range_from_list": True}
    assert (
        FUSED_EMBEDDING.fwd_available(_facts(**ok)) is None
        and FUSED_EMBEDDING.bwd_available(_facts(**ok)) is None
    )
    assert FUSED_EMBEDDING.bwd_available(_facts(**{**ok, "rows": 2048, "n": 2048})) is None
    assert FUSED_EMBEDDING.bwd_available(_facts(**{**ok, "rows": 16384, "n": 16384})) is None
    assert "wide-from-list backward" in FUSED_EMBEDDING.bwd_available(
        _facts(**{**ok, "rows": 16, "n": 16})
    )
    assert "wide-from-list backward" in FUSED_EMBEDDING.bwd_available(
        _facts(**{**ok, "rows": 512, "n": 256, "packs": 2})
    )
    _admit(monkeypatch, arch=(12, 0))
    assert "no native kernels" in FUSED_EMBEDDING.fwd_available(_facts(**ok))


@pytest.mark.parametrize("arch", [R.ARCH_SM100A, R.ARCH_SM103A, R.ARCH_SM90, R.ARCH_SM80])
def test_owned_row_backward_is_served_on_every_arch_within_its_scope(monkeypatch, arch):
    """Graph parallelism's owned-row backward: the Blackwell FUSED_EMBEDDING backward with ``long_range_via_list`` (both groups over
    the image list, the caller's shortcut admission); P = 1, rows <= n_cols, 3 n_cols < 2**31. The forward keeps its own scope."""
    _admit(monkeypatch, arch=arch)
    own = {"rows": 4096, "n": 4096, "packs": 1, "n_cols": 6000, "long_range_via_list": True}
    assert FUSED_EMBEDDING.bwd_available(_facts(**own)) is None
    assert (
        FUSED_EMBEDDING.bwd_available(_facts(**{**own, "rows": 65536, "n": 65536, "n_cols": 65536}))
        is None
    )
    assert "long_range_via_list" in FUSED_EMBEDDING.bwd_available(
        _facts(**{**own, "long_range_via_list": False})
    )
    assert "owned-row backward needs" in FUSED_EMBEDDING.bwd_available(
        _facts(**{**own, "n_cols": 4000})
    )
    assert "owned-row backward needs" in FUSED_EMBEDDING.bwd_available(
        _facts(**{**own, "n_cols": 2**30})
    )
    assert "owned-row backward needs" in FUSED_EMBEDDING.bwd_available(
        _facts(**{**own, "fused_embedding_long_range_from_list": True})
    )
    assert "owned-row backward needs" in FUSED_EMBEDDING.bwd_available(
        _facts(**{**own, "rows": 8192, "n": 4096, "packs": 2, "n_cols": 9000})
    )
    # an M-row call with the shortcut's flag stays on the unfused route (the M-row kernels' wide group is square)
    assert "long_range_via_list" in FUSED_EMBEDDING.bwd_available(
        _facts(rows=512, n=512, packs=1, long_range_via_list=True)
    )


def test_owned_row_backward_is_not_installed_on_other_archs(monkeypatch):
    _admit(monkeypatch, arch=(12, 0))
    why = FUSED_EMBEDDING.bwd_available(
        _facts(rows=4096, n=4096, packs=1, n_cols=6000, long_range_via_list=True)
    )
    assert why is not None


def test_other_archs_and_no_native_kernels_fall_back(monkeypatch):
    _admit(monkeypatch, arch=(12, 0))  # no ported kernels on this arch
    assert "no native kernels" in FUSED_EMBEDDING.fwd_available(
        _facts()
    ) and "no native kernels" in FUSED_EMBEDDING.bwd_available(_facts())
    _admit(monkeypatch, native=False)
    assert "no native kernels" in FUSED_EMBEDDING.bwd_available(_facts())


def test_ampere_serves_the_mid_forward_and_backward(monkeypatch):
    """sm_80: the ported FUSED_EMBEDDING FORWARD and BACKWARD (``FUSED_EMBEDDING_EMBED_BWD``), Blackwell's rows: no row / pack cap."""
    _admit(monkeypatch, arch=R.ARCH_SM80)
    small = {"rows": 1024, "n": 512, "packs": 2}
    for fn in (FUSED_EMBEDDING.fwd_available, FUSED_EMBEDDING.bwd_available):
        assert fn(_facts(**small)) is None
        assert fn(_facts(rows=16384, n=8192, packs=2)) is None
        assert (
            fn(_facts(rows=131072, n=65536, packs=2)) is None
        )  # the Blackwell scale (no H / A cap)
        assert fn(_facts(rows=131072, n=131072, packs=1)) is None


def test_plan_records_the_unfused_route_and_the_reason_without_a_device():
    p = E.embedding_fwd_plan(
        SPEC, HIGH_PRECISION, None, rows=32, packs=2, samples=3, slots=64, **KW
    )
    assert "fused_embedding" not in p.options["impl"] and {"moments", "readout"} <= set(
        p.options["impl"]
    )
    assert any(n.startswith("fused_embedding: fused_embedding_fused: no device") for n in p.notes)
    b = E.embedding_bwd_plan(
        SPEC, HIGH_PRECISION, None, rows=32, packs=2, samples=3, slots=64, **KW
    )
    assert "fused_embedding_bwd" not in b.options["impl"] and any(
        n.startswith("fused_embedding_bwd: fused_embedding_fused: no device") for n in b.notes
    )


def test_a_native_single_gpu_backward_off_the_fused_embedding_row_is_a_typed_refusal():
    """The unfused backward chain is torch glue, so a NATIVE single-GPU plan that misses the fused FUSED_EMBEDDING backward refuses
    (``BundleUnsupported`` code ``fused_embedding_bwd_torch_glue``); the reference plan, CPU facts, ``fused_embedding=False`` and owned rows keep their route."""
    from nvalchemi_models.models.chi._backends.cute.planning.contracts import BundleUnsupported

    why, arch, cuda = (
        E.FusedEmbeddingMiss("fused_embedding_fused: rows=8 outside", "out_of_gated_range"),
        (10, 0),
        {"device": "cuda"},
    )
    with pytest.raises(BundleUnsupported) as ei:
        E._refuse_unfused_bwd(None, why, cuda, arch)
    assert ei.value.code == E.FUSED_EMBEDDING_BWD_TORCH_GLUE and "rows=8 outside" in str(ei.value)
    for args in ((object(), None, cuda, arch), (None, why, cuda, None), (None, why, {"device": "cpu"}, arch),
                 (None, why, {"device": None}, arch), (None, why, {**cuda, "fused_embedding": False}, arch),
                 (None, why, {**cuda, "n_cols": 4096}, arch)):  # fmt: skip
        E._refuse_unfused_bwd(*args)  # no refusal


def test_fused_embedding_false_is_the_unfused_arm_and_other_plans_are_unchanged(monkeypatch):
    fake.install_fused_embedding(monkeypatch)
    kw = {"rows": 32, "packs": 2, "samples": 3, "slots": 64, "device": "cpu", **KW}
    on = E.embedding_fwd_plan(SPEC, HIGH_PRECISION, None, **kw)
    off = E.embedding_fwd_plan(SPEC, HIGH_PRECISION, None, fused_embedding=False, **kw)
    assert (
        on.options["impl"].get("fused_embedding") == "fused_embedding_fused"
        and "moments" not in on.options["impl"]
    )
    assert "fused_embedding" not in off.options["impl"] and off.options["fused_embedding"] is False
    assert any("replaces moments + readout" in n for n in on.notes) and any(
        "fused_embedding: fused_embedding_fused: disabled" in n for n in off.notes
    )
    assert (
        set(on.workspace) >= {"fused_embedding_am32", "fused_embedding_z"}
        and "mo_moment" not in on.workspace
    )
    # the saved state is scratch only without ``want_saved``; default keeps the fp32 xn0 scratch, high_precision the bf16 one
    assert (
        "fused_embedding_occ" in on.workspace
        and "fused_embedding_xn" in on.workspace
        and "fused_embedding_xn_high_precision" not in on.workspace
    )
    default = E.embedding_fwd_plan(SPEC, DEFAULT, None, want_saved=True, **kw)
    assert (
        "fused_embedding_occ" not in default.workspace
        and "fused_embedding_xn_high_precision" in default.workspace
    )
    b_on = E.embedding_bwd_plan(SPEC, HIGH_PRECISION, None, **kw)
    b_off = E.embedding_bwd_plan(SPEC, HIGH_PRECISION, None, fused_embedding=False, **kw)
    assert b_on.options["impl"] == {"fused_embedding_bwd": "fused_embedding_fused"} and set(
        b_on.workspace
    ) == {
        "e2b_am32",
        "e2b_forces",
        "e2b_stress",
    }  # + the scratch of the folded finish
    assert set(b_off.options["impl"]) == {"readout_bwd", "moments_bwd", "col_segsum"}


# ------------------------------------------------------------------------------------------------ glue vs the unfused route
def _model():
    return make_tiny_atomistics(
        make_tiny_stacked_heads(), hidden_size=D, intermediate_size=512, num_attention_heads=8, head_dim=32,
        embed_cutoff_caps=list(CAPS), embed_group_rbf_radius_scale=0.8, disp_rbf_count=128, lattice_max_neighbors=128,
        pairwise_disp_hidden_size=512, max_num_elements=128,
    ).eval()  # fmt: skip


def _setup(*, permute=False, datasets=False, natoms=(5, 6, 4)):
    set_seed(0)
    model = _model()
    samples = [
        make_synthetic_atomicdata(n, seed=i, pbc=True, cell_size=3.5) for i, n in enumerate(natoms)
    ]
    b = pack_synthetic_samples(samples)
    sd = dict(model.state_dict())
    spec = SPEC
    kw = {"dataset_embed_group_mask": model.model.embed_tokens.dataset_embed_group_mask}
    if datasets:  # a per-dataset embedding table with grouped rows: dataset id -> row 2, 0, 1
        sd["model.embed_tokens.dataset_embedding.weight"] = torch.randn(3, D)
        spec = R.ModelSpec(**{**SPEC.__dict__, "num_datasets": 3})
        kw = {"dataset_to_group": torch.tensor([2, 0, 1])}
        b.dataset_id = torch.tensor([1, 2, 0])[: b.cell.shape[0]].to(b.dataset_id.dtype)
    if permute:  # raw, non-monotone sample ids; every per-sample table follows
        perm = torch.tensor([2, 0, 1])
        inv = torch.argsort(perm)
        b.sample_id = torch.where(b.sample_id >= 0, perm[b.sample_id.clamp(min=0)], b.sample_id)
        for k in ("cell", "pbc", "charge", "spin", "dataset_id"):
            setattr(b, k, getattr(b, k)[inv])
    b.charge = b.charge + torch.tensor([0.0, 1.0, -1.0])[: b.charge.shape[0]].view_as(
        b.charge
    )  # nonzero charge / spin
    b.spin = b.spin + torch.tensor([0.0, 2.0, 1.0])[: b.spin.shape[0]].view_as(b.spin)
    w = embedding_weights_from_state_dict(sd, spec, embed_caps=CAPS, **kw)
    inp = R.EmbeddingFwdInputs(
        pos=b.pos.detach(), cell=b.cell.detach(), pbc=b.pbc, atomic_numbers=b.atomic_numbers, sample_id=b.sample_id,
        dataset_id=b.dataset_id, charge=b.charge, spin=b.spin,
    )  # fmt: skip
    return spec, b, w, inp


def _fwd(spec, b, w, inp, precision, *, fused_embedding, want_saved):
    p, n = b.pos.shape[:2]
    plan = E.embedding_fwd_plan(
        spec, precision, R.ARCH_SM103A, rows=p * n, packs=p, samples=int(b.cell.shape[0]), slots=64,
        want_saved=want_saved, device="cpu", fused_embedding=fused_embedding, **KW,
    )  # fmt: skip
    assert ("fused_embedding" in plan.options["impl"]) is fused_embedding
    arena, outs = E.embedding_arena(plan, "cpu"), E.embedding_fwd_outputs(plan, "cpu")
    E.embedding_fwd_run(plan, inp, outs, w, arena)
    return plan, outs


@pytest.mark.parametrize("precision", [HIGH_PRECISION, DEFAULT], ids=class_id)
@pytest.mark.parametrize(("permute", "datasets"), [(False, False), (True, False), (True, True)])
def test_forward_glue_matches_the_unfused_route(monkeypatch, precision, permute, datasets):
    fake.install_fused_embedding(monkeypatch)
    spec, b, w, inp = _setup(permute=permute, datasets=datasets)
    saved = precision is HIGH_PRECISION
    _, got = _fwd(spec, b, w, inp, precision, fused_embedding=True, want_saved=saved)
    _, want = _fwd(spec, b, w, inp, precision, fused_embedding=False, want_saved=saved)
    am = b.atom_mask.bool().reshape(-1)
    assert got.xn0.dtype == want.xn0.dtype == (torch.float32 if saved else torch.bfloat16)
    torch.testing.assert_close(got.x0, want.x0, rtol=2e-5, atol=2e-6)
    assert not got.x0[~am].any() and not got.xn0[~am].any()  # padding rows exactly 0
    torch.testing.assert_close(
        got.xn0.float(),
        want.xn0.float(),
        rtol=1e-2 if not saved else 2e-5,
        atol=1e-2 if not saved else 2e-6,
    )
    assert (got.saved is not None) is saved
    if saved:
        for k in ("occ", "h_pre", "p2_pre", "node_pre"):
            torch.testing.assert_close(
                getattr(got.saved, k), getattr(want.saved, k), rtol=2e-5, atol=2e-6
            )
    assert torch.equal(
        got.geom["nbr_col"], want.geom["nbr_col"]
    )  # geom_prep is the same stage in both arms


def test_dataset_table_is_gathered_by_the_group_map(monkeypatch):
    """w_ds = dataset_embedding.weight[dataset_to_group]: with a per-dataset table the x0 of the FUSED_EMBEDDING route differs from a
    zero table, and equals the unfused route's (which gathers per atom)."""
    fake.install_fused_embedding(monkeypatch)
    spec, b, w, inp = _setup(datasets=True)
    _, with_t = _fwd(spec, b, w, inp, HIGH_PRECISION, fused_embedding=True, want_saved=True)
    w0 = {k: v for k, v in w.items() if k not in ("dataset_embedding.weight", "dataset_to_group")}
    _, without = _fwd(spec, b, w0, inp, HIGH_PRECISION, fused_embedding=True, want_saved=True)
    assert float((with_t.x0 - without.x0).abs().max()) > 1e-3
    _, ref_route = _fwd(spec, b, w, inp, HIGH_PRECISION, fused_embedding=False, want_saved=True)
    torch.testing.assert_close(with_t.x0, ref_route.x0, rtol=2e-5, atol=2e-6)


def test_dataset_map_shorter_than_num_datasets_and_longer_refused(monkeypatch):
    fake.install_fused_embedding(monkeypatch)
    spec, b, w, inp = _setup(datasets=True)
    ids = torch.tensor([0, 1, 0])[: inp.dataset_id.shape[0]].to(inp.dataset_id.dtype)
    inp2 = R.EmbeddingFwdInputs(**{**inp.__dict__, "dataset_id": ids})
    shorter = dict(w)
    shorter["dataset_to_group"] = w["dataset_to_group"][:2].clone()
    _, got = _fwd(spec, b, shorter, inp2, HIGH_PRECISION, fused_embedding=True, want_saved=True)
    _, want = _fwd(spec, b, shorter, inp2, HIGH_PRECISION, fused_embedding=False, want_saved=True)
    torch.testing.assert_close(got.x0, want.x0, rtol=2e-5, atol=2e-6)
    longer = dict(w)
    longer["dataset_to_group"] = torch.arange(4)
    with pytest.raises(ValueError, match="dataset_to_group has 4"):
        _fwd(spec, b, longer, inp, HIGH_PRECISION, fused_embedding=True, want_saved=True)


def test_forward_converts_non_contract_dtypes_and_masks_padding_z(monkeypatch):
    """int64 dataset ids, a non-contiguous charge, bool amask (geometry dict) and junk atomic numbers on padding rows."""
    fake.install_fused_embedding(monkeypatch)
    spec, b, w, inp = _setup(permute=True)
    pad = ~b.atom_mask.bool()
    z = b.atomic_numbers.clone()
    z[pad] = 77  # junk on padding: the kernel reads w_atom[Z], so the wrapper must force 0 there
    ch = torch.zeros(2 * b.charge.shape[0])
    ch[::2] = b.charge.reshape(-1)
    inp2 = R.EmbeddingFwdInputs(
        pos=inp.pos, cell=inp.cell, pbc=inp.pbc, atomic_numbers=z, sample_id=inp.sample_id,
        dataset_id=inp.dataset_id.to(torch.int64), charge=ch[::2], spin=inp.spin.to(torch.float64).to(torch.float32),
    )  # fmt: skip
    assert not inp2.charge.is_contiguous()
    _, got = _fwd(spec, b, w, inp2, HIGH_PRECISION, fused_embedding=True, want_saved=True)
    _, want = _fwd(spec, b, w, inp, HIGH_PRECISION, fused_embedding=False, want_saved=True)
    torch.testing.assert_close(got.x0, want.x0, rtol=2e-5, atol=2e-6)


def _bwd(spec, b, w, inp, outs, *, fused_embedding, seed=1):
    p, n = b.pos.shape[:2]
    s, m = int(b.cell.shape[0]), p * n
    plan = E.embedding_bwd_plan(
        spec, HIGH_PRECISION, R.ARCH_SM103A, rows=m, packs=p, samples=s, slots=64, device="cpu", fused_embedding=fused_embedding, **KW
    )  # fmt: skip
    assert ("fused_embedding_bwd" in plan.options["impl"]) is fused_embedding
    g = torch.Generator().manual_seed(seed)
    am = b.atom_mask.reshape(m, 1)
    dx0 = torch.randn(m, D, generator=g) * am
    dxn0 = torch.randn(m, D, generator=g) * am
    acc = torch.randn(p, n, 64, 3, generator=g) * (outs.geom["nbr_dist"] < 12.0).unsqueeze(-1)
    pacc = torch.randn(p, n, 3, generator=g) * b.atom_mask.unsqueeze(-1)
    if fused_embedding:
        kw = {"dx0": dx0, "dxn0": dxn0}
    else:  # the unfused pipeline applies layer 0's norm backward first (``norm0_bwd``): dx0 is the TOTAL there
        from nvalchemi_models.models.chi._backends.cute.embedding import torch_stages as ref

        total = (dx0 + ref._rms_norm_backward(dxn0, outs.x0, w["input_norm.weight"], 1e-6)) * am
        kw = {"dx0": total.contiguous()}
    bin_ = R.EmbeddingBwdInputs(
        d_nbr_disp_acc=acc.clone(), saved=outs.saved, geom=outs.geom, dpos_acc=pacc, x0=outs.x0, cell=inp.cell, **kw
    )  # fmt: skip
    bouts = E.embedding_bwd_outputs(plan, "cpu")
    E.embedding_bwd_run(plan, bin_, bouts, w, E.embedding_arena(plan, "cpu"))
    return bouts


@pytest.mark.parametrize(("permute", "datasets"), [(False, False), (True, False), (True, True)])
def test_backward_glue_matches_the_unfused_route(monkeypatch, permute, datasets):
    fake.install_fused_embedding(monkeypatch)
    spec, b, w, inp = _setup(permute=permute, datasets=datasets)
    _, outs = _fwd(spec, b, w, inp, HIGH_PRECISION, fused_embedding=False, want_saved=True)
    got = _bwd(spec, b, w, inp, outs, fused_embedding=True)
    want = _bwd(spec, b, w, inp, outs, fused_embedding=False)
    scale = max(float(want.dpos.abs().max()), 1.0)
    assert float((got.dpos - want.dpos).abs().max()) < 5e-5 * scale
    vs = max(float(want.virial.abs().max()), 1.0)
    assert float((got.virial - want.virial).abs().max()) < 5e-5 * vs
    assert not got.dpos[~b.atom_mask.bool()].any()  # padding rows exactly 0
    assert float(got.dpos.abs().max()) > 0 and float(got.virial.abs().max()) > 0


def test_backward_requires_dxn0_x0_and_cell_with_clear_errors(monkeypatch):
    fake.install_fused_embedding(monkeypatch)
    spec, b, w, inp = _setup()
    _, outs = _fwd(spec, b, w, inp, HIGH_PRECISION, fused_embedding=False, want_saved=True)
    p, n = b.pos.shape[:2]
    m = p * n
    plan = E.embedding_bwd_plan(
        spec, HIGH_PRECISION, R.ARCH_SM103A, rows=m, packs=p, samples=3, slots=64, device="cpu", **KW
    )  # fmt: skip
    dx0 = torch.zeros(m, D)
    acc = torch.zeros(p, n, 64, 3)
    pacc = torch.zeros(p, n, 3)
    base = {
        "dx0": dx0,
        "d_nbr_disp_acc": acc,
        "saved": outs.saved,
        "geom": outs.geom,
        "dpos_acc": pacc,
    }
    run = lambda **kw: E.embedding_bwd_run(  # noqa: E731
        plan, R.EmbeddingBwdInputs(**{**base, **kw}), E.embedding_bwd_outputs(plan, "cpu"), w, E.embedding_arena(plan, "cpu")
    )  # fmt: skip
    with pytest.raises(ValueError, match="x0 and .cell"):
        run(dxn0=dx0)
    with pytest.raises(ValueError, match="dxn0 is required"):
        run(x0=outs.x0, cell=inp.cell)
    # a caller whose dx0 is already the total plans the zero reservation and passes no dxn0: the result is the unfused one
    plan = E.embedding_bwd_plan(
        spec, HIGH_PRECISION, R.ARCH_SM103A, rows=m, packs=p, samples=3, slots=64, device="cpu",
        fused_embedding_zero_dxn0=True, fused_embedding_zero_dpos_acc=True, **KW,
    )  # fmt: skip
    assert {"e2b_dn0", "e2b_pacc"} <= set(plan.workspace)
    dx = torch.randn(m, D) * b.atom_mask.reshape(m, 1)
    e2o = E.embedding_bwd_outputs(plan, "cpu")
    E.embedding_bwd_run(
        plan,
        R.EmbeddingBwdInputs(dx0=dx, d_nbr_disp_acc=acc, saved=outs.saved, geom=outs.geom, x0=outs.x0, cell=inp.cell),
        e2o, w, E.embedding_arena(plan, "cpu"),
    )  # fmt: skip
    plan_u = E.embedding_bwd_plan(
        spec, HIGH_PRECISION, R.ARCH_SM103A, rows=m, packs=p, samples=3, slots=64, device="cpu", fused_embedding=False, **KW
    )  # fmt: skip
    uo = E.embedding_bwd_outputs(plan_u, "cpu")
    E.embedding_bwd_run(
        plan_u,
        R.EmbeddingBwdInputs(dx0=dx, d_nbr_disp_acc=acc.clone(), saved=outs.saved, geom=outs.geom),
        uo, w, E.embedding_arena(plan_u, "cpu"),
    )  # fmt: skip
    assert float((e2o.dpos - uo.dpos).abs().max()) < 5e-5 * max(float(uo.dpos.abs().max()), 1.0)


def test_the_release_pins_no_per_shape_fused_embedding_workspace():
    """The FUSED_EMBEDDING bundles hold their device workspaces themselves (shared grow-only ``_ARENA`` buffers, bounded weight entries, ``_retired``
    for what a live graph may still read; ``bundle_state`` frees them at no live graph). The wrapper must not pin per-shape entries into the
    session arena's keepalive again: those pins were invisible to the session budget."""
    assert not hasattr(FUSED_EMBEDDING, "_pin_caches") and not hasattr(FUSED_EMBEDDING, "_pin")
    assert ".keepalive" not in inspect.getsource(FUSED_EMBEDDING)


_HOST_ONLY = {
    "_CACHE",
    "_MUP",
    "_LONG_RANGE",
    "_ZC",
    "_LONG_RANGE_CUT",
    "_PLANC",
    "_CODE",
    "_PREP_CODE",
    "_COMPILED",
    "_PLAN_CACHE",
    "_NSM",
    "_DT",
    "_GEMMS",
    "_SM_COUNT",
    "_PLANS",
    "_ENTRY",
}  # compiled kernels, host plans / route plans (the sm100 forward plan holds no device memory: bind / unbind), per-call flags
_SHARED = {
    "_ARENA",
    "_retired",
}  # the bundle_state convention: one grow-only buffer per (name, device), and what growth displaced
# zeroed-once row buffers keyed by shape (bundle_state.ROW_CACHE_DICTS, freed by release_all): kernel's hybrid nc (_NC0), LRU-bounded, evicted
# entries retired; the release reaches a few keys per model and device (rows pack at 64 or 128 k and nc_zero needs tb > m, m <= 512)
_ROW_ZEROED = {"_NC0"}
_WEIGHT_DERIVED = {
    "_WPC",
    "_WEIGHT_PLANES",
    "_MODEL_STATE",
    "_PRUNED",
    "_WPL",
    "_WS",
    "_WEIGHTS",
    "_PREP",
}  # bounded per weight set


@pytest.mark.parametrize("bundle", [FUSED_EMBEDDING.FWD_BUNDLE, FUSED_EMBEDDING.BWD_BUNDLE])
@pytest.mark.parametrize("arch", ["sm100", "sm90", "sm80"])
def test_the_fused_embedding_bundles_cache_device_memory_only_in_shared_or_weight_entries(
    bundle, arch
):
    """Every module-level cache dict / list of the FUSED_EMBEDDING kernels is the shared grow-only arena / its retired list, a bounded weight-derived
    entry (named in ``_WEIGHT_CACHES`` when a dict, so invalidation reaches it), or host-only. A new per-shape device cache must not
    appear: it would grow with every structure size of a long evaluation."""
    kernel = BUNDLES / arch / bundle
    if not kernel.is_dir():
        pytest.skip(f"no {arch} entry")
    found = set()
    for p in kernel.glob("*.py"):
        for node in ast.parse(p.read_text()).body:
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                tgt = node.targets[0] if isinstance(node, ast.Assign) else node.target
                val = node.value
                if (
                    isinstance(tgt, ast.Name)
                    and tgt.id.startswith("_")
                    and (tgt.id[1:].isupper() or tgt.id == "_retired")
                ):
                    if isinstance(val, (ast.Dict, ast.List)) or (
                        isinstance(val, ast.Call)
                        and getattr(val.func, "id", "") in ("OrderedDict", "dict")
                    ):
                        found.add(tgt.id)
    extra = found - _SHARED - _WEIGHT_DERIVED - _HOST_ONLY - _ROW_ZEROED
    assert extra == set(), extra
    assert _ROW_ZEROED.issubset(bundle_state.ROW_CACHE_DICTS)  # release_all must reach them
    assert {d for d in found & _WEIGHT_DERIVED if d != "_PREP"} <= set(
        FUSED_EMBEDDING._WEIGHT_CACHES
    )


def test_invalidate_drops_the_weight_caches_of_every_loaded_fused_embedding_module(monkeypatch):
    sib = SimpleNamespace(_WPC={"w": 1, "v": 2}, _WSC={"k": 3})
    mod = SimpleNamespace(_chi_bundle_siblings={"direct": sib}, _LONG_RANGE_CUT={"c": 6.0})
    monkeypatch.setitem(FUSED_EMBEDDING._MODS, FUSED_EMBEDDING.BWD_BUNDLE, mod)
    # an arch_entry bundle: the per-arch kernel module it loads on first run is reachable only through its _ENTRY
    per_arch = SimpleNamespace(_WEIGHTS={"a": 1}, _WS={"b": 2}, _WPL={"c": 3})
    entry = SimpleNamespace(_ENTRY={(9, 0): (per_arch, None)})
    monkeypatch.setitem(FUSED_EMBEDDING._MODS, FUSED_EMBEDDING.FWD_BUNDLE, entry)
    assert FUSED_EMBEDDING.invalidate_weight_caches() == 6
    assert (
        sib._WPC == {} and mod._LONG_RANGE_CUT == {} and sib._WSC == {"k": 3}
    )  # non-weight caches stay
    assert per_arch._WEIGHTS == {} and per_arch._WS == {} and per_arch._WPL == {}
    assert FUSED_EMBEDDING.invalidate_weight_caches() == 0


# ------------------------------------------------------------------------------------------------ the whole pipeline
@pytest.mark.parametrize("prec", ["high_precision", "default"], ids=class_id)
def test_pipeline_gradient_step_with_the_fused_rows_matches_the_unfused_route(monkeypatch, prec):
    """The pipeline wiring: with the FUSED_EMBEDDING rows planned, the ``xn0`` stage and layer 0's ``norm0_bwd`` stage are not run (the
    bundles do both) and the gradient step's forces / virial / stress equal the unfused route's. The rows are admitted
    permissively here (the tiny test model is outside their scope); the stand-ins are dimension agnostic."""
    from tests.models.chi.backends.cute.planning import test_pipeline as tp

    fake.install_fused_embedding(monkeypatch)
    rows = [
        E.StageImpl(
            "fused_embedding",
            "fused_embedding_fused",
            lambda f: None if f["fused_embedding"] else "off",
            FUSED_EMBEDDING.fwd_layout,
            FUSED_EMBEDDING.fwd_run,
        ),
        E.StageImpl(
            "fused_embedding_bwd",
            "fused_embedding_fused",
            lambda f: None if f["fused_embedding"] else "off",
            FUSED_EMBEDDING.bwd_layout,
            FUSED_EMBEDDING.bwd_run,
        ),
    ]
    E.register_impl(E.FWD_IMPLS, rows[0])
    E.register_impl(E.BWD_IMPLS, rows[1])
    try:
        model, w = tp._weights(tp.SPEC)
        b = tp._batch()
        c = tp._slots(model, b)
        p, n = b.pos.shape[:2]
        res = {}
        for arm in (True, False):
            pipe = tp._pipe(tp.SPEC, w, prec)
            plan = pipe.plan(
                p * n, p, 2, c, gradient=True, save="full", embedding={"fused_embedding": arm}
            )
            assert ("fused_embedding" in plan.embedding_fwd.options["impl"]) is arm
            assert ("fused_embedding_bwd" in plan.embedding_bwd.options["impl"]) is arm
            out = pipe.run(tp._inputs(b), plan)
            names = {nd.name for nd in pipe._sessions[plan.key].dag(tp._inputs(b)).nodes}
            assert (
                "xn0" not in names and ("norm0_bwd" in names) is not arm
            )  # the fused layer-0 prologue needs no xn0 stage
            res[arm] = (out.forces.clone(), out.virial.clone(), out.energy.clone())
        fs = float(res[False][0].abs().max())
        assert float((res[True][0] - res[False][0]).abs().max()) < 1e-3 * max(fs, 1.0)
        vs = float(res[False][1].abs().max())
        assert float((res[True][1] - res[False][1]).abs().max()) < 1e-3 * max(vs, 1.0)
        torch.testing.assert_close(res[True][2], res[False][2], rtol=1e-4, atol=1e-4)
    finally:
        E.FWD_IMPLS["fused_embedding"].remove(rows[0])
        E.BWD_IMPLS["fused_embedding_bwd"].remove(rows[1])


def test_kernel_class_default_gradient_keeps_the_saved_state():
    """A default-class GRADIENT step needs ``xn0`` bf16 AND the saved state: the kernels' class argument is 2 there (0 would skip the saved
    stores the backward reads; 1 would write ``xn0`` fp32)."""
    saved = object()
    assert (
        FUSED_EMBEDDING._kernel_class(True, saved) == 1
        and FUSED_EMBEDDING._kernel_class(True, None) == 1
    )
    assert FUSED_EMBEDDING._kernel_class(False, saved) == 2
    assert FUSED_EMBEDDING._kernel_class(False, None) == 0


def test_forward_kernels_treat_class_2_as_bf16_xn_plus_saved_state():
    k = BUNDLES / "sm100" / FUSED_EMBEDDING.FWD_BUNDLE
    src = (k / "kernel.py").read_text()
    # class 2 takes the bf16 branch (``if hp == 1:`` is the only fp32 one) and keeps the saved stores (``hp != 1``); these are the
    # kernel source's own tokens (the bundle keeps its variable names)
    assert contains(src, "if hp == 1:") and contains(src, "hp != 1")
