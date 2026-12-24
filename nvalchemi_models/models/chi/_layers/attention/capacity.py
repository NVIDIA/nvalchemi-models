# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-call image-list capacity.

The image list is allocated at ``lattice_max_neighbors`` slots per row (1024: the list kernels are
compiled for exactly that capacity), but a 6 A list holds ~72-115 live images per row on a crystal at 0.08 atoms / A^3
and every per-slot tensor of the gradient path -- the builder's list, the differentiable rebuild of the owned rows'
displacements and what autograd keeps of it, the local-column ids, the column gather's keys, the list gradient and its
accumulator -- is ``rows x C`` wide. ``list_slots`` sets the BUILDER's capacity per call:

* ``None`` (default): ``lattice_max_neighbors`` -- today's behaviour, byte for byte;
* ``"auto"``: ``C`` from the batch's measured maximum row count with ``headroom`` (default 10 %), rounded up to the
  builder's 32-slot granularity, at most ``lattice_max_neighbors``. The capacity of the previous call (per device,
  cutoff and ceiling) is the first try; the builder writes the TRUE per-row count even past ``C``, so one host read of
  the maximum is both the measurement and the overflow test: an overflow rebuilds once at ``max(2 C, need)`` (at least
  doubled), a list much wider than needed keeps its live prefix (the builders write live slots first). A row above the
  ceiling raises ``LatticeOverflowError`` as before. ``lattice_overflow_check: deferred`` keeps its semantics (no host
  sync, the overflow raised a step late) and doubles the stored capacity before raising;
* an int: that capacity (rounded up to 32 by the window builder, bundle ``list_images``).

Every live image is kept in all three modes (``C >=`` the batch's maximum count), so the list's CONTENT and slot order
are unchanged and every consumer that stops at the first padding slot is exact. Molecules with live dense heads keep
what they need by the same rule: the dense (30 A) heads read the tile CSR and the list's columns, never a padding slot,
so the list is sized by the 6 A count of its densest row like any crystal's. What stays 1024 wide is a generated kernel
kernels' operand: the list-attention and disp-moments kernels are compiled for 1024 slots (``chi_contract`` ``LIST_C``,
``C_ = 1024`` in the forward and the backward, whose per-call workspace is ~300 B per slot per row), so
each kernel call pads its rows to 1024 (:func:`pad_kernel_list`) and slices the list gradient back; under layer
checkpointing that padded copy lives for one layer call (one row chunk with ``row_chunked_ckpt``) instead of the step.
The exception is a forward-only call of the bf16 line (``list_attn_fwd_bf16``): it takes the list at its own capacity (any
multiple of 32 up to 8192); the C-wide copy is made only for a call with a backward.
"""

from __future__ import annotations

import math

import torch


def allow_in_graph(cls):
    """Register an autograd function (``setup_context`` form) with Dynamo as a graph node (the same 3 lines as ``_common.opaque.allow_in_graph``)."""
    torch._dynamo.allow_in_graph(cls)
    return cls


__all__ = [
    "list_far",
    "AUTO_INITIAL_SLOTS",
    "KERNEL_CAPACITIES",
    "KERNEL_CAPACITY_GRANULE",
    "KERNEL_CAPACITY_MAX",
    "ListCapacityOverflow",
    "check_kernel_capacity",
    "SLOT_GRANULE",
    "auto_slots_for",
    "last_width",
    "list_slots_setting",
    "note_width",
    "pad_kernel_list",
    "reset_auto_slots",
    "set_slots_headroom",
    "slots_headroom",
]

# The six_term list kernels' capacity C is a PARAMETER of the bundles (module key (H, HL, C)): 512 / 768 / 1024
# (``model.list_attn_capacity``; the bundles themselves take any multiple of 256 up to 1024). The saved list tensors keep C between the forward, the first-order backward and the
# double backward, so all three run at the same C.
KERNEL_CAPACITY_GRANULE = 256
KERNEL_CAPACITY_MAX = 1024


class ListCapacityOverflow(ValueError):
    """A list wider than the configured kernel capacity C (or a call the pair cannot take at C): raised, never
    silently truncated -- the slots past C would be dropped images."""


KERNEL_CAPACITIES = (
    512,
    768,
    1024,
)  # the VALIDATED set (both precision lines); 256 is out until gated on both lines


def check_kernel_capacity(c) -> int:
    """The configured kernel list capacity: one of :data:`KERNEL_CAPACITIES` (the config validator)."""
    ok = not isinstance(c, bool) and (
        isinstance(c, int | float) or (isinstance(c, str) and c.strip().isdigit())
    )
    if not ok or float(c) != int(float(c)) or int(float(c)) not in KERNEL_CAPACITIES:
        raise ValueError(
            f"list_attn_capacity must be one of {list(KERNEL_CAPACITIES)} (the validated set), got {c!r}"
        )
    return int(float(c))


SLOT_GRANULE = (
    32  # the window builder's slot granularity (its contract); every capacity is a multiple of it
)
AUTO_INITIAL_SLOTS = (
    128  # first try of ``auto`` when no capacity is stored (crystals at 6 A need ~80-115)
)
_HEADROOM = 0.1  # the ``auto`` capacity's headroom (fixed; was an env variable)


def set_slots_headroom(headroom: float) -> None:
    """The ``auto`` capacity's headroom fraction (default 0.1), process-wide."""
    global _HEADROOM
    if float(headroom) < 0:
        raise ValueError(f"list slots headroom must be >= 0, got {headroom}")
    _HEADROOM = float(headroom)


def slots_headroom() -> float:
    return _HEADROOM


# ``auto``: the capacity of the last call per (device, cutoff, ceiling) -- an MD trajectory keeps its system, so after
# the first step the builder runs once at the right width
_AUTO_STATE: dict[tuple, int] = {}
_LAST_WIDTH: list[int] = [0]


def note_width(c: int) -> None:
    """Record the width of the last image list built (``data_preprocess``; the smokes report it)."""
    _LAST_WIDTH[0] = int(c)


def last_width() -> int:
    """The width (slots per row) of the last image list ``data_preprocess`` built; 0 before the first."""
    return _LAST_WIDTH[0]


def list_slots_setting(cfg) -> tuple[int, bool]:
    """``(capacity, auto)`` of the image-list builder for ``cfg`` (``ChiSettings``): ``capacity`` = the fixed capacity,
    or the CEILING under ``auto`` (``lattice_max_neighbors``)."""
    ceiling = int(cfg.lattice_max_neighbors)
    slots = getattr(cfg, "list_slots", None)
    if slots is None:
        return ceiling, False
    if isinstance(slots, str):
        if slots.strip().lower() == "auto":
            return ceiling, True
        slots = int(slots)
    return min(int(slots), ceiling), False


def list_auto_for_route(cfg, rows: int) -> bool:
    """Whether the builder should run ``list_slots: auto`` for a call of ``rows`` attention rows although the config leaves
    ``list_slots`` UNSET (``None``): the six_term line sends calls above
    ``LIST_ATTN_FIXED_WIDTH_MAX_ROWS`` rows to the REACH pair, whose workspace scales with the list's width, so the list has to be
    built at its LIVE width rather than the 1024-slot ceiling. An explicit ``list_slots`` (a fixed int or
    ``auto``) is never overridden;"""
    if getattr(cfg, "list_slots", None) is not None:
        return False
    from nvalchemi_models.models.chi._layers.attention.state import LIST_ATTN_FIXED_WIDTH_MAX_ROWS

    return cfg.kernel_precision == "six_term" and int(rows) > int(LIST_ATTN_FIXED_WIDTH_MAX_ROWS)


def round_slots(n: int, ceiling: int) -> int:
    """``n`` rounded up to the slot granule, clamped to ``[SLOT_GRANULE, ceiling]``."""
    c = max(SLOT_GRANULE, -(-int(n) // SLOT_GRANULE) * SLOT_GRANULE)
    return min(c, int(ceiling))


def auto_slots_for(max_count: int, ceiling: int, headroom: float | None = None) -> int:
    """The ``auto`` capacity for a batch whose densest row holds ``max_count`` images: ``max_count * (1 + headroom)``
    rounded up to 32, at most ``ceiling``."""
    h = _HEADROOM if headroom is None else float(headroom)
    return round_slots(int(math.ceil(int(max_count) * (1.0 + h))), ceiling)


def auto_state_key(device, cutoff: float, ceiling: int) -> tuple:
    return (str(device), round(float(cutoff), 6), int(ceiling))


def auto_initial(key: tuple, ceiling: int) -> int:
    return min(int(_AUTO_STATE.get(key, AUTO_INITIAL_SLOTS)), int(ceiling))


def auto_store(key: tuple, slots: int) -> None:
    _AUTO_STATE[key] = int(slots)


def reset_auto_slots() -> None:
    """Forget the stored ``auto`` capacities (tests; a new system in the same process re-measures anyway)."""
    _AUTO_STATE.clear()


class _PadSlots(torch.autograd.Function):
    """``disp (P, R, c, 3)`` zero-padded to ``capacity`` slots; the backward hands back the narrow slots' gradient as
    its OWN contiguous buffer -- ``F.pad``'s backward is a slice VIEW, which autograd's accumulator for the list
    displacement would keep (and with it the whole 1024-slot gradient) for the rest of the backward."""

    @staticmethod
    def forward(disp, capacity):  # type: ignore[override]
        return torch.nn.functional.pad(disp, (0, 0, 0, int(capacity) - int(disp.shape[-2])))

    @staticmethod
    def setup_context(
        ctx, inputs, output
    ):  # the setup_context form: torch.func / the compiled vjp split (``opaque``)
        ctx.c = int(inputs[0].shape[-2])

    @staticmethod
    def backward(ctx, g):  # type: ignore[override]
        return g[..., : ctx.c, :].contiguous(), None


allow_in_graph(_PadSlots)


def list_far(list_cutoff: float) -> float:
    """The dead-slot bound the kernels compare ``dist`` against: ``min(2 lc, fp32(2 lc))`` as a Python float.

    Builders store the padding sentinel ``2 lc`` in the list's dtype (fp32 in production) and the kernels test ``dist < 2 x fp32(lc)`` in fp32, which
    is exactly ``fp32(2 lc)``. A reference that upcasts the stored sentinel to fp64 and tests ``dist < 2 lc`` (double) misclassifies every padding slot
    as a live zero-distance image whenever ``fp32(2 lc) < 2 lc`` (lc = 9.9, 10.4, 11.9, 13.2, ...). The minimum covers both a fp32 sentinel and a fp64
    one (``2 lc`` itself): a real image is at ``dist < lc``, far below either."""
    lc2 = 2.0 * float(list_cutoff)
    return min(lc2, float(torch.tensor(lc2, dtype=torch.float32).item()))


def pad_kernel_list(
    disp: torch.Tensor,
    dist: torch.Tensor,
    col: torch.Tensor,
    capacity: int,
    *,
    far: float,
    own_row0: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A narrow image list ``(P, R, c)`` padded to the kernels' ``capacity`` slots: ``disp`` 0, ``dist`` ``far`` (the
    kernels' dead-slot test), ``col`` = the row's OWN column ``own_row0 + r`` (a rank's local columns: what
    every dead slot of the full-width halo list already points at) or 0 (``own_row0`` None:
    ``list_fused_attention.pad_list_to_capacity``'s convention). Differentiable in ``disp`` (the pad's backward slices
    the list gradient back to ``c`` slots); identity when the list is already ``capacity`` wide."""
    c = int(dist.shape[-1])
    if c >= capacity:
        return disp, dist, col
    pad = capacity - c
    disp_p = _PadSlots.apply(disp, int(capacity))
    dist_p = torch.nn.functional.pad(dist, (0, pad), value=float(far))
    if own_row0 is None:
        col_p = torch.nn.functional.pad(col, (0, pad))
    else:
        p_, r_ = int(col.shape[0]), int(col.shape[1])
        own = torch.arange(
            int(own_row0), int(own_row0) + r_, device=col.device, dtype=col.dtype
        ).view(1, r_, 1)
        col_p = torch.cat([col, own.expand(p_, r_, pad)], dim=-1)
    return disp_p.contiguous(), dist_p.contiguous(), col_p.contiguous()
