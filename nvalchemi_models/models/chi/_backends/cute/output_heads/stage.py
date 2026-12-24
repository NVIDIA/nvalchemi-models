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

"""``head_fwd`` (contract: design doc 1.5). There is NO ``head_bwd``: forces / stress of a gradient head
need only the UNIT seed fused into ``head_fwd``.

``head_fwd``: the final RMSNorm, the K-slot stacked SwiGLU head, the per-dataset energy / forces / stress denormalisation
(``predict`` semantics: the dense head over every slot), the element references and the fp64 per-sample energy sum.
Direct heads output ``energy (S, K)`` fp64 + ``forces (1, M, K, 3)`` (+ ``stress (K, S, 6)``); gradient heads output the
energy and, with ``want_saved``, the unit seed ``d_energy_d_h = dE_phys[k*]/dx_last`` of the owning slot (the
backward FUSED into the forward) that ``layer_bwd`` consumes. Stress of a gradient head is the virial from
``embedding_bwd`` assembled at the top level (``stress = virial / V`` with the model's Voigt order and ASE sign), never here.

Routes (one per plan; ``Plan.stages`` / ``Plan.notes`` say which and why):

* ``kernel_mid`` (native, any ``P >= 1``, ``48 <= rows <= 131072``): the ``postlayer_mid`` bundle (deterministic two-stage
  sums), all scratch from the plan's arena, ``sid`` / ``Z`` / ``dataset_id`` (int64) consumed directly: serves EVERY size. Needs ``K <= 8``, ``D`` a multiple of 128 in [256, 4096], ``I`` a multiple of 128 in [256, 8192],
  ``num_elements <= 110``, ``num_datasets <= 4096``.
* ``reference``: the torch unit-seed chain with true-fp32 GEMMs (``reference/head.py``), heap workspace; an arch without a
  native row, a model outside the kernels' shape table (the plan records why; ``require_native`` raises), a shape above a
  kernel limit. There is no torch chain on the native path.

No allocation inside ``run`` on the native route (the arena owns every buffer), no host sync. The kernel compiles at its first call
per shape class: call :func:`head_fwd_warmup` before a CUDA-graph capture. ``P >= 1`` with ``-1`` sample padding: a row whose
``sample_id`` is outside ``[0, S)`` is padding; a sample without atoms reports energy / stress 0.
"""

from __future__ import annotations

import importlib.util
import math
import sys
import threading
from dataclasses import dataclass, replace
from typing import Any

import torch

from nvalchemi_models.models.chi._backends.cute.output_heads.weights import HeadWeights
from nvalchemi_models.models.chi._backends.cute.planning.arena import Arena, ArenaLayout
from nvalchemi_models.models.chi._backends.cute.planning.contracts import (
    Bundle,
    BundleUnsupported,
    HeadFwdInputs,
    HeadFwdOutputs,
    MemoryBudgetExceeded,
    ModelSpec,
    Plan,
    PrecisionClass,
    StagePlan,
    _stage,
    route_plan,
)
from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import Arch, Internal
from nvalchemi_models.models.chi._kernels._layout import (
    COMMON_DIR,
    KERNELS_ROOT,
    resolve_bundle_file,
)
from nvalchemi_models.models.chi._kernels._operations import require_bundle_arch

__all__ = [
    "HeadPlan",
    "head_fwd_plan",
    "head_fwd_run",
    "head_fwd_warmup",
    "head_outputs_alloc",
    "make_arena",
]

MID_D = (256, 4096)
MID_I = (256, 8192)
SMALL_MAX_ELEMENTS = 110
SMALL_MAX_DATASETS = 4096
ARCSINH_ATOM_CLAMP = 6.0
_E_MODE = {"linear": 0, "arcsinh_atom": 1}
_F_MODE = {"linear": 0, "arcsinh": 1, "arcsinh_norm": 2}
_S_MODE = {"linear": 0, "arcsinh": 1}
_MID = KERNELS_ROOT / COMMON_DIR / "output_heads" / "entry.py"
_LOCK = threading.Lock()
_MOD: dict[str, Any] = {}


@dataclass(frozen=True)
class HeadPlan(Plan):
    """:class:`~.contracts.Plan` plus the head facts ``run`` needs (all fixed for a graph's life)."""

    inter: int = 0  # head intermediate size I
    route: str = "reference"  # "kernel_mid" | "reference"
    seed: bool = False  # head_fwd of a gradient head also produces the unit-seed dE/dh

    @property
    def stress(self) -> bool:
        """A direct EFS head (``stress (K, S, 6)`` output)."""
        return self.spec.head_kind != "gradient" and self.spec.head_outputs == 10


# --------------------------------------------------------------------------------------------------------- plan
MID_MAX_SLOTS = 8
MID_MIN_ROWS, MID_MAX_ROWS = (
    48,
    131072,
)  # the head kernel's row scope (head_fwd_plan: rows % 16 == 0; the sm100 kernel refuses fewer than MID_MIN_ROWS rows)


def _mid_reason(spec: ModelSpec, inter: int, arch: Arch | None = None) -> str | None:
    """The registry row decides the arch; the bundle-folder check is a guard."""
    if not resolve_bundle_file(_MID, cap=arch).is_file():
        return "output_heads bundle not installed (for this arch)"
    if spec.head_slots > MID_MAX_SLOTS:
        return f"{spec.head_slots} head slots (output_heads: <= {MID_MAX_SLOTS})"
    if spec.hidden % 128 or not MID_D[0] <= spec.hidden <= MID_D[1]:
        return f"hidden={spec.hidden} (output_heads: a multiple of 128 in {MID_D})"
    if inter % 128 or not MID_I[0] <= inter <= MID_I[1]:
        return f"head intermediate {inter} (output_heads: a multiple of 128 in {MID_I})"
    if spec.num_elements > SMALL_MAX_ELEMENTS or spec.num_datasets > SMALL_MAX_DATASETS:
        return "element / dataset table out of the output_heads scope"
    return None


def _nbytes(reqs: dict[str, tuple[torch.dtype, tuple[int, ...]]]) -> dict[str, int]:
    return {
        n: math.prod(shape) * torch.empty((), dtype=dt).element_size()
        for n, (dt, shape) in reqs.items()
    }


def _requests(plan: HeadPlan) -> dict[str, int]:
    """Arena requests of a plan's native route (empty for the reference: it allocates its own)."""
    stage = plan.stages[0]
    if stage.impl != "native":
        return {}
    s = plan.spec
    m, k, d = plan.max_rows, s.head_slots, s.hidden
    if plan.route == "kernel_mid":
        f32 = torch.float32
        wsb = m * (8 * d + 8 * plan.inter + 256 * k + 512)
        reqs = {
            "kernel_ws": (torch.uint8, (wsb,)), "forces_scr": (f32, (m, k, 3)),
            "stress_scr": (f32, (k, plan.max_samples, 6)), "dedh_scr": (f32, (m, d)),
        }  # fmt: skip
        return _nbytes(reqs)
    raise AssertionError(f"head route {plan.route!r} has no native workspace")  # pragma: no cover


def _plan(
    bundle: Bundle,
    spec: ModelSpec,
    precision: PrecisionClass,
    arch: Arch | None,
    rows: int,
    packs: int,
    samples: int,
    want_saved: bool,
    options: dict[str, Any],
) -> HeadPlan:
    opts = dict(options)
    inter = int(opts.pop("head_intermediate", 2 * spec.hidden))
    budget = opts.pop("workspace_budget_bytes", None)
    mid_kernel = bool(opts.pop("mid_kernel", True))
    require_native = bool(
        opts.pop("require_native", False)
    )  # decided below from the postlayer_mid row (route_plan only validates the call here)
    if spec.energy_transform not in _E_MODE:
        raise BundleUnsupported(
            f"energy transform {spec.energy_transform!r}: the head contract is linear / arcsinh_atom",
            "energy_transform",
        )
    notes: list[str] = []
    # rows outside the head kernel's scope (a ragged / tiny last chunk, a whole owned set above 131072): the torch reference serves them, never an error
    # (require_native refuses). The release scope check of route_plan sees the nearest in-scope row count; the plan keeps the real ``max_rows``.
    oor = bool(rows % 16 or not MID_MIN_ROWS <= rows <= MID_MAX_ROWS)
    if oor and require_native:
        raise BundleUnsupported(
            f"rows={rows}: the head kernel takes rows % 16 == 0 in [{MID_MIN_ROWS}, {MID_MAX_ROWS}]",
            "rows",
        )
    rows_v = min(max(-(-rows // 16) * 16, MID_MIN_ROWS), MID_MAX_ROWS) if oor else rows
    base = route_plan(bundle, spec, precision, arch, rows=rows_v, packs=packs, samples=samples, want_saved=want_saved,
                      **opts)  # fmt: skip
    if oor:
        base = replace(base, max_rows=rows)
    # the head's native kernel is its own internal (``postlayer_mid``): the registry row of (internal, arch) is the decision (availability and the
    # shape limits: rows / packs / rows per pack), ``_mid_reason`` adds the model limits (K / D / I / tables) and the bundle-folder guard
    if oor:
        mid = StagePlan(
            Internal.POSTLAYER_MID,
            "reference",
            f"rows={rows} outside the head kernel scope (rows % 16 == 0 in [{MID_MIN_ROWS}, {MID_MAX_ROWS}])",
        )
    else:
        mid = _stage(
            Internal.POSTLAYER_MID,
            arch,
            {"rows": rows, "packs": packs, "samples": samples, "pack_rows": rows // packs},
        )
    shape_reason = spec.shape_table_reason()
    if (
        shape_reason is not None
    ):  # the model is outside the kernel shape table (as route_plan decides for every bundle)
        if require_native:
            raise BundleUnsupported(
                f"outside the kernel shape table: {shape_reason}", "shape_table"
            )
        mid = StagePlan(
            Internal.POSTLAYER_MID, "reference", f"outside the kernel shape table: {shape_reason}"
        )
    stages = (mid,)
    if mid.impl != "native":
        route = "reference"
        if require_native:
            raise BundleUnsupported(mid.reason or "no native kernel", "native")
    else:
        mid_why = _mid_reason(spec, inter, arch) if mid_kernel else "mid_kernel=False"
        if mid_why is None:
            route = "kernel_mid"
            notes.append(
                "output_heads serves every size: deterministic two-stage sums, int64 ids consumed directly"
            )
        else:  # no torch chain on the native path: the reference serves it (require_native refuses)
            route = "reference"
            stages = (
                StagePlan(
                    Internal.POSTLAYER_MID, "reference", f"output_heads unavailable: {mid_why}"
                ),
            )
            if require_native:
                raise BundleUnsupported(f"output_heads unavailable: {mid_why}", "native")
    seed = bool(want_saved and spec.head_kind == "gradient")
    plan = HeadPlan(
        **{f: getattr(base, f) for f in Plan.__dataclass_fields__ if f not in ("stages", "notes", "workspace")},
        stages=stages, notes=base.notes + tuple(notes), workspace={},
        inter=inter, route=route, seed=seed,
    )  # fmt: skip
    work = _requests(plan)
    if budget is not None and sum(work.values()) > int(budget):
        raise MemoryBudgetExceeded(
            f"head workspace {sum(work.values())} B exceeds the budget {int(budget)} B"
        )
    return replace(plan, workspace=work)


def head_fwd_plan(
    spec: ModelSpec,
    precision: PrecisionClass,
    arch: Arch | None,
    *,
    rows: int,
    packs: int = 1,
    samples: int = 1,
    want_saved: bool = False,
    **options: Any,
) -> HeadPlan:
    """Plan ``head_fwd``: x_last -> energy (+ forces / stress direct, or the ``dEdh`` seed gradient).

    Args:
        spec: The model (one stacked head group: ``head_slots``, ``head_kind``, ``with_stress``, ``energy_transform``,
            ``num_elements``, ``num_datasets``).
        precision: default or high_precision (the head is six_term in both).
        arch: Compute capability, ``None`` = no device (reference).
        rows: Padded atoms ``M = P * N`` of the bucket.
        packs: ``P``.
        samples: ``S_max`` output slots.
        want_saved: Gradient heads: also write the fused unit-seed ``d_energy_d_h``.
        **options: ``head_intermediate`` (head MLP width ``I``, default ``2 * hidden``), ``workspace_budget_bytes`` and the
            ``contracts.route_plan`` options (``require_native``, ...).

    Raises:
        BundleUnsupported: Out of the release scope (rows, packs, ``want_saved`` on a direct head, ``arcsinh`` energy, ...).
        MemoryBudgetExceeded: Workspace above ``workspace_budget_bytes``.
    """
    return _plan(Bundle.HEAD_FWD, spec, precision, arch, rows, packs, samples, want_saved, options)


def make_arena(plan: HeadPlan, device: torch.device | str) -> Arena:
    """The plan's one workspace allocation (zeroed: the small kernel's never-read bookkeeping input)."""
    return Arena(ArenaLayout.from_requests(plan.workspace), device, zero=True)


def head_outputs_alloc(plan: HeadPlan, device: torch.device | str) -> HeadFwdOutputs:
    """Caller-side output buffers matching the plan (allocated once, outside ``run``)."""
    s, f32 = plan.spec, torch.float32
    m, k, d, sm = plan.max_rows, s.head_slots, s.hidden, plan.max_samples
    dev = torch.device(device)
    gradient = s.head_kind == "gradient"
    return HeadFwdOutputs(
        energy=torch.empty((sm, k), dtype=torch.float64, device=dev),
        forces=None if gradient else torch.empty((1, m, k, 3), dtype=f32, device=dev),
        stress=torch.empty((k, sm, 6), dtype=f32, device=dev) if plan.stress else None,
        d_energy_d_h=torch.empty((m, d), dtype=f32, device=dev) if plan.seed else None,
    )  # fmt: skip


# ------------------------------------------------------------------------------------------------------- kernels
def _check_fwd(plan: HeadPlan, inputs: HeadFwdInputs, outs: HeadFwdOutputs, w: HeadWeights) -> None:
    s, m = plan.spec, plan.max_rows
    if tuple(inputs.x_last.shape) != (m, s.hidden) or inputs.x_last.dtype != torch.float32:
        raise ValueError(
            f"head_fwd: x_last must be fp32 ({m}, {s.hidden}), got {tuple(inputs.x_last.shape)}"
        )
    if inputs.sample_id.numel() != m or inputs.atomic_numbers.numel() != m:
        raise ValueError(f"head_fwd: sample_id / atomic_numbers must have {m} entries")
    if inputs.dataset_id.numel() != plan.max_samples:
        raise ValueError(f"head_fwd: dataset_id must have {plan.max_samples} entries")
    if (w.slots, w.hidden, w.out, w.inter, w.datasets) != (
        s.head_slots,
        s.hidden,
        s.head_outputs,
        plan.inter,
        s.num_datasets,
    ):
        raise ValueError(
            "head_fwd: the weight pack does not match the plan's spec / head_intermediate"
        )
    if (
        tuple(outs.energy.shape) != (plan.max_samples, s.head_slots)
        or outs.energy.dtype != torch.float64
    ):
        raise ValueError(f"head_fwd: outs.energy must be fp64 ({plan.max_samples}, {s.head_slots})")
    if s.head_kind == "direct" and (
        outs.forces is None or tuple(outs.forces.shape) != (1, m, s.head_slots, 3)
    ):
        raise ValueError(f"head_fwd: a direct head needs outs.forces (1, {m}, {s.head_slots}, 3)")
    if s.head_kind == "direct" and plan.stress and outs.stress is None:
        raise ValueError("head_fwd: an EFS head needs outs.stress")
    if plan.seed and outs.d_energy_d_h is None:
        raise ValueError("head_fwd: want_saved needs outs.d_energy_d_h")


def head_fwd_run(
    plan: HeadPlan,
    inputs: HeadFwdInputs,
    outs: HeadFwdOutputs,
    weights: HeadWeights,
    arena: Arena | None,
) -> None:
    """Run ``head_fwd``. Destination passing: writes into ``outs`` and ``arena``, no allocation, no host sync.

    Args:
        plan: From :func:`head_fwd_plan`.
        inputs: ``x_last (M, D)`` fp32 (the last layer's residual, BEFORE the final norm), ``sample_id (P, N)``,
            ``atomic_numbers (P, N)``, ``dataset_id (S,)``.
        outs: Caller-owned outputs (:func:`head_outputs_alloc`): ``energy (S, K)`` fp64, direct ``forces (1, M, K, 3)`` /
            ``stress (K, S, 6)``, gradient ``d_energy_d_h (M, D)``.
        weights: :class:`~.head_weights.HeadWeights` from ``prepare_head_weights``.
        arena: :func:`make_arena` of the plan (``None`` for the reference route).

    Raises:
        ValueError: A shape that disagrees with the plan.
    """
    _check_fwd(plan, inputs, outs, weights)
    if plan.route == "reference":
        from nvalchemi_models.models.chi._backends.cute.output_heads.torch_stages import (
            head_fwd_reference,
        )

        ref = head_fwd_reference(plan.spec, weights, inputs, want_saved=plan.seed)
        outs.energy.copy_(ref.energy)
        if outs.forces is not None and ref.forces is not None:
            outs.forces.copy_(ref.forces)
        if outs.stress is not None and ref.stress is not None:
            outs.stress.copy_(ref.stress)
        if plan.seed:
            outs.d_energy_d_h.copy_(ref.d_energy_d_h)
        return
    if arena is None or arena.released:
        raise ValueError("head_fwd: the native routes need the plan's arena")
    if plan.route == "kernel_mid":
        _run_kernel_mid(plan, inputs, outs, weights, arena)
        return
    raise AssertionError(f"head route {plan.route!r}")  # pragma: no cover


def _mid():
    """The postlayer_mid bundle module (imported once, private module name; the bundle directory is on ``sys.path`` during the load
    so the kernel's sibling modules import by bare name)."""
    with _LOCK:
        mod = _MOD.get("mid")
        if mod is None:
            name = "chi_cute_release_postlayer_mid"
            entry = resolve_bundle_file(
                _MID
            )  # the bundle-local kernel/arch_entry.py (it picks kernel.py or sm90/kernel.py by compute capability)
            require_bundle_arch(
                entry
            )  # a shipped bundle loads only on its declared archs (registry.bundle_capabilities)
            spec = importlib.util.spec_from_file_location(name, str(entry))
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            common = entry.parent.parent / COMMON_DIR
            roots = [
                str(entry.parent),
                *([str(common)] if entry.parent != _MID.parent and common.is_dir() else []),
            ]
            sys.path[:0] = roots
            try:
                spec.loader.exec_module(mod)
            except Exception:
                sys.modules.pop(name, None)
                raise
            finally:
                for root in roots:
                    sys.path.remove(root)
            _MOD["mid"] = mod
    return mod


def _i64(t: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    t = t if (t.dtype == torch.int64 and t.is_contiguous()) else t.to(torch.int64).contiguous()
    return t.view(shape)


def _run_kernel_mid(
    plan: HeadPlan, inputs: HeadFwdInputs, outs: HeadFwdOutputs, w: HeadWeights, arena: Arena
) -> None:
    """One ``postlayer_mid`` call (any P >= 1): input casts into arena scratch, scratch from the arena's ``kernel_ws``."""
    m, k, d, p, s = (
        plan.max_rows,
        plan.spec.head_slots,
        plan.spec.hidden,
        plan.max_packs,
        plan.max_samples,
    )
    n = m // p
    f32 = torch.float32
    # sid / Z / dataset_id (int64) go to the kernel as the caller's tensors: no copy, clamp or mask glue (another dtype pays one cast)
    z64, sid64, dsid = (
        _i64(inputs.atomic_numbers, (p, n)),
        _i64(inputs.sample_id, (p, n)),
        _i64(inputs.dataset_id, (s,)),
    )
    wsb = m * (8 * d + 8 * plan.inter + 256 * k + 512)
    ws = arena.tensor("kernel_ws", torch.uint8, (wsb,))
    forces = (
        outs.forces if outs.forces is not None else arena.tensor("forces_scr", f32, (m, k, 3))
    ).view(p, n, k, 3)
    stress = outs.stress if outs.stress is not None else arena.tensor("stress_scr", f32, (k, s, 6))
    dedh = (
        outs.d_energy_d_h
        if outs.d_energy_d_h is not None
        else arena.tensor("dedh_scr", f32, (m, d))
    )
    x = inputs.x_last if inputs.x_last.is_contiguous() else inputs.x_last.contiguous()
    _mid().run(
        x, w.g_final, w.w_gate, w.w_up, w.w_down, w.b_down,
        w.e_mean, w.e_std, w.e_refs_small, w.f_mean, w.f_std, w.s_mean, w.s_std, w.dataset_to_slot,
        z64, sid64, dsid, ws,
        w.eps, w.down_scale, ARCSINH_ATOM_CLAMP, _E_MODE[w.e_transform], _F_MODE[w.f_transform], _S_MODE[w.s_transform], 1,
        outs.energy, forces, stress, dedh,
    )  # fmt: skip


def head_fwd_warmup(
    plan: HeadPlan, weights: HeadWeights, arena: Arena | None, device: torch.device | str
) -> None:
    """Run the plan once on dummy inputs (compiles the CuTe kernels, creates the small kernel's per-shape workspace):
    call BEFORE a CUDA-graph capture and the first real call; a no-op for the reference."""
    if plan.route == "reference":
        return
    dev = torch.device(device)
    if dev.type == "cuda":
        _mid().preload(
            dev
        )  # import the per-arch module on this thread, before any capture / worker thread
    m = plan.max_rows
    inputs = HeadFwdInputs(
        x_last=torch.zeros((m, plan.spec.hidden), dtype=torch.float32, device=dev),
        sample_id=torch.zeros((plan.max_packs, m // plan.max_packs), dtype=torch.int64, device=dev),
        atomic_numbers=torch.ones(
            (plan.max_packs, m // plan.max_packs), dtype=torch.int64, device=dev
        ),
        dataset_id=torch.zeros((plan.max_samples,), dtype=torch.int64, device=dev),
    )
    outs = head_outputs_alloc(plan, dev)
    head_fwd_run(plan, inputs, outs, weights, arena)
    torch.cuda.synchronize(dev)
