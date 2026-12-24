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

"""Radial basis + moment aggregation for the layer-0 displacement embedding.

An envelope-weighted embedding ``a_i = sum_j env(d_ij)*sigma(W r_ij) / sum_j env(d_ij)`` has ONE
scalar envelope shared by every channel, applied to a feature of the RAW displacement.
Two measured consequences (the 2026 low-force difficulty analysis):

* **No radial resolution.** One monotone weighting cannot separate the bonded shell at
  1.5 A from the 1-3 band at ~2.3 A; bonded-vs-distant discriminability measured 0.96
  against 1e3-1e4 for a physical basis.
* **Radial and angular are entangled.** ``sigma(w.r) = sigma(d*|w|*cos(theta))`` depends
  on ``d`` and ``cos(theta)`` only through their product.

This module fixes both with a Gaussian radial basis whose moments are aggregated
LINEARLY -- see ``DispBasisEmbedding`` for why the linearity is load-bearing for both
accuracy and kernel cost.

SMOOTHNESS IS A HARD REQUIREMENT, not a nicety. Forces are ``-dE/dx``, so a kink in the
energy is a force discontinuity and MD stops conserving energy. Every per-pair term is
multiplied by the shared cutoff envelope, which vanishes with >=2 derivatives at the
cutoff. That is also why the aggregation is a plain SUM: a normalising ``/ sum_j env``
denominator carries a ``clamp(min=0.1)`` that becomes active -- and therefore kinked --
exactly when a neighbour shell empties, which at a 6 A cutoff is a live case.

 The ``rbf``
and ``cfconv`` per-pair-filter modes, real spherical harmonics (l<=4 tied with l<=1 at
1.04x the cost), ``safe_unit`` (raw ``r`` is equally expressive), the B-spline basis
(better val MAE, 53% worse median f_max), and element-conditioned moments (refuted).
"""

import math
import warnings

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from nvalchemi_models.models.chi._geometry.moments import dm_groups_moments_reference

__all__ = ["DispBasisEmbedding", "GaussianRBF"]


def _group_floors(spec, n_groups: int) -> list[float]:
    """``disp_rbf_width_floor`` (None | float | one float per embedding group) -> one floor (A) per group."""
    if spec is None:
        return [0.0] * n_groups
    if isinstance(spec, (int, float)):
        return [float(spec)] * n_groups
    floors = [float(v) for v in spec]
    if len(floors) != n_groups:
        raise ValueError(
            f"disp_rbf_width_floor has {len(floors)} entries for {n_groups} embedding groups"
        )
    return floors


class GaussianRBF(nn.Module):
    """``M`` Gaussians with frozen centres/widths, uniform on [0, cutoff].

    Uniform (not log-spaced) because at M = 128 over a 6 A cutoff the spacing is already
    0.047 A everywhere — finer than any chemical band we need to resolve — so the extra
    complexity of non-uniform spacing buys nothing. This matches fairchem's
    ``GaussianSmearing(0, cutoff, num_gaussians)``.

    Widths are stored as logs so they stay positive under unconstrained optimisation, and
    are floored: a width collapsing toward 0 would turn the basis into a set of spikes
    that a continuously-moving atom jumps between, which is exactly the non-smoothness
    this design exists to avoid.
    """

    def __init__(
        self, num_basis: int, cutoff: float, width_scale: float = 1.0, width_floor: float = 0.0
    ) -> None:
        super().__init__()
        if num_basis < 2:
            raise ValueError(f"num_basis must be >= 2, got {num_basis}")
        spacing = float(cutoff) / (num_basis - 1)
        # ``width_floor`` (config ``disp_rbf_width_floor``, A): an ABSOLUTE floor from the config, never from the checkpoint, so a
        # trained checkpoint's frozen ``log_width`` buffer cannot silently win over it. Gaussians narrower than ~0.1 A make the l=0
        # occupancy of a high-symmetry site change at second order with a ~1/sigma^2 coefficient: a soft core in the force constant
        # K(d) that rises over ~0.03 A, i.e. spurious third derivatives at phonon displacement scale.
        self._min_width = max(0.25 * spacing, float(width_floor))
        self.register_buffer(
            "min_width", self._nonpersistent_buffer_values()["min_width"], persistent=False
        )
        centers = torch.linspace(0.0, float(cutoff), num_basis)
        log_width = torch.full((num_basis,), math.log(width_scale * spacing))
        # Frozen uniform grid:
        # the state-dict keys of the learnable form, no gradient, so the centres cannot migrate or collapse and the
        # weight-decay policy never sees them.
        self.register_buffer("centers", centers)
        self.register_buffer("log_width", log_width)

    def _nonpersistent_buffer_values(self) -> dict[str, torch.Tensor]:
        """The width floor, from the grid spacing (``pretrained.reset_nonpersistent_buffers``: transformers'
        ``load`` materialises non-persistent buffers uninitialised, so they are rebuilt from this)."""
        return {"min_width": torch.tensor(self._min_width)}

    def widths(self) -> torch.Tensor:
        """The floored widths ``(num_basis,)``.

        Split out from :meth:`forward` because the fused kernel takes the widths
        as a plain ``(M,)`` input: the ``max``/``exp`` stay in torch, so autograd
        owns the floor's subgradient and the kernel can never see a zero divide.
        One definition, so the fused and dense paths cannot drift apart on where
        the floor bites.
        """
        return torch.maximum(self.log_width.exp(), self.min_width)

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        """``(..., ) -> (..., num_basis)``."""
        z = (dist.unsqueeze(-1) - self.centers) / self.widths()
        return torch.exp(-0.5 * z * z)


# The wide-group SHORTCUT. The rows'
# image list already holds every same-sample pair of a NON-PERIODIC molecule that lies
# inside ``list_cutoff`` (one image per pair, the self image at d = 0). When the wide group's clamped cutoff is inside
# the list (trained models: 4.1 - 5.1 A against the 6 A list), the wide group IS group 0's math over that list with group 1's
# grid / widths / envelope swapped into slot 0. The shortcut is used whenever it is exact.


def dm_long_range_shortcut_admitted(
    cutoffs, list_cutoff: float, periodic_long_range: float = 0.0
) -> bool:
    """Whether the wide group(s) may run as group 0 over the image list: no periodic
    sample has a wide group live (a list carries images; the wide contract is non-periodic plain distances), and EVERY
    wide group's clamped cutoff is ``<= list_cutoff`` -- exact containment, no tolerance: a pair inside the cutoff must
    be a list slot (the list holds every image with ``d < list_cutoff``).

    Pure host arithmetic over ``cutoffs`` (the ``[clamped cutoff]`` host list :meth:`DispBasisEmbedding.moments_groups`
    already holds): NO device access, so it adds no host sync and is safe inside a CUDA-graph capture. The list is the
    per-call ``_host_hint`` read; inside a capture it is the hint of the last eager call (frozen, like ``list_live``)."""
    if cutoffs is None or float(periodic_long_range) > 0:
        return False
    wide = [float(c) for c in list(cutoffs)[1:]]
    return bool(wide) and all(math.isfinite(c) and c <= float(list_cutoff) for c in wide)


def _live_and_periodic(group_mask: torch.Tensor, lattice) -> list[float]:
    """``[live_0..., periodic_long_range]`` in ONE host sync: each group's max over the batch's atoms, and
    whether an atom of a periodic sample has a group >= 1 live (those groups run non-periodic)."""
    g = group_mask.reshape(-1, group_mask.shape[-1])
    live = g.amax(dim=0)
    flag = live.new_zeros(1)
    pbc = getattr(lattice, "pbc", None)
    if g.shape[-1] > 1 and pbc is not None:
        rows = int(group_mask.shape[1])
        if int(pbc.shape[1]) != rows:
            pbc = _owned_rows(pbc, lattice, rows)
        periodic = (pbc.reshape(-1, 3).amax(dim=-1) > 0).to(g.dtype)
        flag = (g[:, 1:].amax(dim=-1) * periodic).amax().reshape(1)
    return torch.cat([live, flag]).tolist()


_PERIODIC_LONG_RANGE_WARNED: list[bool] = []


def _warn_periodic_long_range() -> None:
    """Once per process: a periodic sample has an embedding group >= 1 live. dm_fwd and the torch reference sum those
    groups over the same-sample pairs at the PLAIN distance (non-periodic); training pins periodic datasets to group
    0, so only inference meets this (e.g. the omol head on periodic water)."""
    if not _PERIODIC_LONG_RANGE_WARNED:
        _PERIODIC_LONG_RANGE_WARNED.append(True)
        warnings.warn(
            "disp_moments: a periodic sample has the wide embedding group live; that group is non-periodic by contract "
            "(same-sample pairs at the plain distance, no images)",
            stacklevel=3,
        )


def _owned_rows(x: torch.Tensor, lattice, n_rows: int) -> torch.Tensor:
    """The list's rows of a per-atom tensor computed over the lattice's columns: ``[row0, row0 + n_rows)`` when the lattice
    carries a row offset (``LatticeGeom.row0``; the image-sum lattice's rows are its first ``N`` columns, the home atoms),
    every row otherwise."""
    r0 = getattr(lattice, "row0", None)
    if r0 is not None:
        return x.narrow(1, int(r0), int(n_rows))
    return x


class LazyHostCutoffs:
    """The clamped cutoffs as a host list, read (one device -> host sync) only when an entry is first used.

    The dispatch decisions of the single-rank moments path never need the VALUE of a learned cutoff
    (:func:`csr_reuse_static`), and a Python float of a learned parameter that reaches a compiled region is a Dynamo guard
    on its exact value: it fails after every optimizer step, so the frame recompiled every step until the recompile
    limit (then ran eagerly), and read the cutoff back to the host every step."""

    __slots__ = ("_fn", "_val")

    def __init__(self, fn):
        self._fn = fn
        self._val = None

    def _get(self):
        if self._val is None:
            self._val = self._fn()
        return self._val

    def __getitem__(self, i):
        return self._get()[i]

    def __iter__(self):
        return iter(self._get())

    def __len__(self):
        return len(self._get())


class DispBasisEmbedding(nn.Module):
    """Layer-0 displacement embedding as l=0 and l=1 moments of the neighbour density.

    THE ONE INVARIANT: the j-sum is LINEAR in everything that carries a channel index.
    Because no nonlinearity sits between the basis and the sum, the channel map commutes
    with it,

        V_i[c,k] = sum_j f_c(d_ij) w_ij r_ij[k] = sum_m W[c,m] (sum_j g_m(d_ij) w_ij r_ij[k])

    so the O(N^2) reduction runs over the BASIS index m and never over the channel index
    c. A fused kernel therefore accumulates 4 registers per (p,i,m) thread with no D_h
    axis, and the D_h contraction moves to the per-atom readout, which is O(N) and free.

    That invariant is also the accuracy mechanism: a per-pair silu before the sum trained to a clearly worse force error than this
    form, which aggregates linearly like UMA-S. Do not reintroduce a per-pair nonlinearity without re-measuring it.

    RAW ``disp``, not the unit vector: ``f_c`` is a free learned function, so ``f_c(d)*d``
    spans the same space as ``f_c(d)``. Using ``r`` is exactly as expressive and keeps a
    divide, a ``clamp_min``, a ``where`` and the ``(I - u u^T)/d`` JVP term out of the
    hot path.

    The v3 path is the CUTOFF-GROUPS one (:meth:`moments_groups`): the chunked torch reduction of the moments contract
    (an optimized backend's moments kernels keep the ``(P,N,N,M)`` per-pair basis out of HBM). The single-envelope
    path (:meth:`moments`, no ``embed_cutoff_caps``; test models only) is the dense torch reduction, which DOES
    materialise the basis -- and keeps the pack-chunking + gradient-checkpointing this module was born with, because
    chunking alone does NOT bound memory: a Python loop bounds the instantaneous forward
    footprint, but every chunk's intermediates stay alive in the autograd graph until
    backward. At 229 packs x 350 atoms x 128 basis functions one (P,N,N,128) fp32 tensor
    is ~14 GB; the first version of this module OOM'd at 263 GiB of 268.
    """

    # A training route may set a callable ``(basis, lattice, group_mask, nbr_disp, nbr_dist, list_cutoff, step_feats)`` returning
    # ``(agg, occ)`` like :meth:`moments_groups`, or None to leave the call to the torch reference; None here runs the reference.
    moments_fn = None

    def __init__(
        self,
        config,
        envelope: nn.Module | None,
        chunk_size: int = 8,
        group_envelopes: nn.Module | None = None,
    ) -> None:
        super().__init__()
        from nvalchemi_models.models.chi._layers.activations import activation

        if (envelope is None) == (group_envelopes is None):
            raise ValueError(
                "DispBasisEmbedding takes exactly one of `envelope` (single cutoff) or `group_envelopes`"
            )
        self.chunk_size = max(1, int(chunk_size))
        # this model's precision line: the torch moments reference's compute dtype (``list_attn_state.ref_dtype``)
        self.kernel_precision = str(getattr(config, "kernel_precision", "bf16"))
        hidden = int(config.pairwise_disp_hidden_size)
        num_basis = int(getattr(config, "disp_rbf_count", 32))
        # The envelope is SHARED with the parent module: one place enforces the smooth
        # cutoff, so there is one thing to audit for the MD force-continuity guarantee.
        self.envelope = envelope
        # Cutoff GROUPS (``embed_cutoff_caps``; the embedding twin of head_cutoff_caps): one
        # capped envelope per group, its own RBF grid over ``[0, scale * cap_g]`` (so the
        # short group resolves the bonded band finely instead of spending most of a
        # 24 A grid where its envelope is zero), its own l=0 / l=1 readouts. Group
        # features are concatenated into ``post`` and a per-atom ``group_mask`` (from the
        # sample's dataset, ``head_group_datasets``) zeroes the groups a dataset may not
        # use -- the same rule the head groups apply in attention. ``moments_groups`` runs the
        # moments once per group with that group's envelope; ``moments`` / ``forward`` (the
        # single-envelope list path) are not defined for groups.
        self.group_envelopes = group_envelopes
        self.num_groups = int(group_envelopes.num_groups) if group_envelopes is not None else 1
        if group_envelopes is not None:
            scale = float(getattr(config, "embed_group_rbf_radius_scale", 0.8))
            # Caps from the config when it carries them: under transformers' meta-device init
            # (load) the envelope buffer has no data to read.
            cfg_caps = getattr(config, "embed_cutoff_caps", None)
            caps = (
                [float(c) for c in cfg_caps]
                if cfg_caps is not None
                else [float(c) for c in group_envelopes.cutoff_max.tolist()]
            )
            self._host_caps = tuple(
                caps
            )  # host floats: the static bound of every group's clamped cutoff
            floors = _group_floors(getattr(config, "disp_rbf_width_floor", None), len(caps))
            self.rbfs = nn.ModuleList(
                [
                    GaussianRBF(num_basis, scale * cap, width_floor=f)
                    for cap, f in zip(caps, floors, strict=True)
                ]
            )
            self.moment_linears = nn.ModuleList(
                [nn.Linear(num_basis, hidden, bias=False) for _ in caps]
            )
            self.occ_linears = nn.ModuleList(
                [nn.Linear(num_basis, hidden, bias=False) for _ in caps]
            )
            post_in = self.num_groups * 4 * hidden  # per group [s ; vec(V)] = H + 3H
        else:
            # The grid spans [0, envelope_cutoff_max] (the list radius; the v3
            # exports carry 6.0 = their envelope_cutoff_max): every centre inside the envelope's reach, read from the
            # config so a meta-device build needs no buffer data.
            self.rbf = GaussianRBF(
                num_basis,
                float(config.envelope_cutoff_max),
                width_floor=_group_floors(getattr(config, "disp_rbf_width_floor", None), 1)[0],
            )

            # Both readouts are PER-ATOM: they act on the already-reduced moments, so the
            # O(N^2) path carries no channel dimension and no learnable Linear at all.
            self.moment_linear = nn.Linear(num_basis, hidden, bias=False)  # l=1
            self.occ_linear = nn.Linear(num_basis, hidden, bias=False)  # l=0
            post_in = 4 * hidden  # [s ; vec(V)] = H + 3H
        self.post = nn.Sequential(
            nn.Linear(post_in, 2 * hidden, bias=True),
            activation("silu"),
            nn.Linear(2 * hidden, config.hidden_size, bias=False),
            activation("silu"),
        )

    @property
    def num_basis_total(self) -> int:
        """Basis functions across all groups (the ``M`` axis of the published l=1 moments)."""
        if self.group_envelopes is not None:
            return sum(int(r.centers.numel()) for r in self.rbfs)
        return int(self.rbf.centers.numel())

    def _require_single(self, what: str) -> None:
        if self.group_envelopes is not None:
            raise NotImplementedError(
                f"{what} is the single-envelope path; embed_cutoff_caps (embedding cutoff groups) needs "
                "the per-atom lattice geometry (moments_groups)."
            )

    def _aggregate_moment(
        self, disp: torch.Tensor, dist: torch.Tensor, valid: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One chunk, moment mode: ``-> (p,N,M,3) l=1 moment, (p,N,M) l=0 moment``.

        ``valid=None`` is the compacted lattice-image list (
        ``list_images``): its pair axis ``C`` is a (j, image) list that never holds a
        padding or cross-sample entry and whose unused tail sits at ``2 r_c`` where the
        envelope is exactly zero, so there is nothing left for a mask to do.

        The reduction runs over the BASIS index ``m``, never over the channel index
        ``c``. That is what makes this form fusable: because no nonlinearity sits
        between the basis and the ``j``-sum, the channel map commutes with the sum,

            V_i[c,k] = sum_j f_c(d_ij) w_ij r_ij[k]
                     = sum_m W[c,m] ( sum_j g_m(d_ij) w_ij r_ij[k] )

        so a kernel accumulates only ``M`` (not ``D_h``) registers per atom and the
        ``D_h`` GEMM moves to the per-atom stage, which is O(N) and free (the Kernel
        Factory moments kernels of :meth:`moments_groups` are that form; this single-
        envelope path is their dense torch reference).

        RAW ``disp``, not the unit vector: ``f_c`` is a free learned function, so
        ``f_c(d)*d`` spans the same space as ``f_c(d)``. Using ``r`` is exactly as
        expressive and removes a divide, a ``clamp_min`` and a ``where`` from the hot
        path -- along with the ``(I - u u^T)/d`` term, the worst part of the JVP.
        """
        env = self.envelope(dist)
        weight = env if valid is None else valid.to(env.dtype) * env  # (p,N,C)
        radial = self.rbf(dist) * weight.unsqueeze(-1)  # (p,N,N,M)
        occ = radial.sum(dim=-2)  # (p,N,M)      l=0
        moment = torch.einsum("pijm,pijk->pimk", radial, disp.to(radial.dtype))  # (p,N,M,3)

        # SIGN. The reduction above computes ``Σ_j radial · disp[p,i,j]`` verbatim, and
        # ``pairwise_disp_dist`` and the image list emit ``disp[p,i,j] = pos_i - pos_j``.
        # The l=1 moment is defined on the vector **from i to j**, so negate. The
        # aggregation is linear in ``disp``, so negating the reduced (p,N,M,3) result
        # is exactly negating every summand, at 1/N^2 the cost -- and the kernel stays
        # a pure ``Σ radial·disp``, testable against a dense reference without also
        # encoding a model convention.
        #
        # This is load-bearing, not cosmetic: dropping the negation silently trains a DIFFERENT
        # model -- no crash, no shape error, and only ``moment_linear`` would absorb it, so a from-scratch
        # run would look fine while every trained checkpoint became invalid.
        return -moment, occ

    def moments(
        self, disp: torch.Tensor, dist: torch.Tensor, valid: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(P,N,C,3),(P,N,C),(P,N,C)|None -> (agg (P,N,M,3), occ (P,N,M))``: the l=1 / l=0
        moments BEFORE the readout. ``agg`` is equivariant (a weighted sum of displacement
        vectors). The pair axis ``C`` is the atom count for the dense minimum-image geometry
        and the list capacity for the lattice-image list (``valid=None``)."""
        self._require_single("DispBasisEmbedding.moments")
        # Checkpoint whenever a graph is being built. NOT gated on ``disp.requires_grad``: on the direct-force path
        # ``pos`` is not a grad leaf, yet the graph is still built through this module's PARAMETERS, so the
        # intermediates are retained all the same. Gating on the input would have silently disabled checkpointing in
        # exactly the configuration that OOM'd.
        use_ckpt = self.training and torch.is_grad_enabled()
        aggregated, occupancy = [], []
        for start in range(0, disp.shape[0], self.chunk_size):
            stop = start + self.chunk_size
            vchunk = None if valid is None else valid[start:stop]
            args = (disp[start:stop], dist[start:stop], vchunk)
            if use_ckpt:
                chunk_agg, chunk_occ = checkpoint(
                    self._aggregate_moment, *args, use_reentrant=False
                )
            else:
                chunk_agg, chunk_occ = self._aggregate_moment(*args)
            aggregated.append(chunk_agg)
            occupancy.append(chunk_occ)
        return torch.cat(aggregated, dim=0), torch.cat(occupancy, dim=0)

    def forward(self, disp: torch.Tensor, dist: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """``(P,N,N,3),(P,N,N),(P,N,N) -> (P,N,hidden_size)``."""
        self._require_single("DispBasisEmbedding.forward")
        agg, occ = self.moments(disp, dist, valid)
        return self._readout(agg, occ)

    def _readout(self, agg: torch.Tensor, occ: torch.Tensor) -> torch.Tensor:
        """Per-atom readout ``(p,N,M,3), (p,N,M) -> (p,N,hidden_size)``.

        log1p on the l=0 branch only, for dynamic range -- applied AFTER the j-sum, so
        it costs nothing in a kernel and cannot touch the factorisation.

        Cutoff groups: ``M`` is the concatenation of the groups' bases (``moments_groups``
        already applied the per-atom group mask, so a masked group's moments are zero and
        its bias-free readouts stay zero); each group has its own readouts and the
        ``[s_g ; vec(V_g)]`` blocks are concatenated into ``post``.
        """
        p, n, m, _ = agg.shape
        if self.group_envelopes is None:
            v = self.moment_linear(agg.transpose(-1, -2)).reshape(p, n, -1)  # (p,N,3H)
            s_i = self.occ_linear(torch.log1p(occ.clamp_min(0.0)))  # (p,N,H)
            return self.post(torch.cat([s_i, v], dim=-1))
        feats = []
        start = 0
        for rbf, m_lin, o_lin in zip(self.rbfs, self.moment_linears, self.occ_linears, strict=True):
            stop = start + int(rbf.centers.numel())
            agg_g, occ_g = agg[:, :, start:stop], occ[:, :, start:stop]
            feats.append(o_lin(torch.log1p(occ_g.clamp_min(0.0))))  # (p,N,H)
            feats.append(m_lin(agg_g.transpose(-1, -2)).reshape(p, n, -1))  # (p,N,3H)
            start = stop
        return self.post(torch.cat(feats, dim=-1))

    def _host_hint(self, key: str, ref: torch.Tensor | None, compute):
        """Host-side dispatch decisions (which groups are live, the clamped cutoffs) need a device -> host sync, which
        a CUDA-graph capture forbids. Eager calls compute them and remember them per key; a captured call reuses the
        remembered values (the capture is always preceded by an eager warm-up on the same batch / weights), so the
        graph runs EXACTLY the eager path -- the moments with the dead-group skip, not the all-groups
        reference. ``None`` = no hint
        (no mask) -- remembered as such."""
        if ref is None:
            return None
        hints = self.__dict__.setdefault("_host_hints", {})
        if ref.is_cuda and torch.cuda.is_current_stream_capturing():
            if key not in hints:
                raise RuntimeError(
                    f"disp_basis: CUDA-graph capture before any eager forward ({key}); run the step once eagerly first"
                )
            return hints[key]
        val = compute()
        hints[key] = val
        return val

    def moments_groups(
        self,
        lattice,
        group_mask: torch.Tensor | None,
        nbr_disp: torch.Tensor | None = None,
        nbr_dist: torch.Tensor | None = None,
        list_cutoff: float | None = None,
        step_feats: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Cutoff-group moments ``(agg (P, rows, G M, 3), occ (P, rows, G M))``: the chunked torch reduction
        (:func:`~nvalchemi_models.models.chi._geometry.moments.dm_groups_moments_reference`). Group 0 sums over the
        LIST (every image inside ``list_cutoff`` is a slot); every further group sums over the same-sample pairs at the PLAIN
        distance (non-periodic; a periodic sample with such a group live warns once). The list's rows may be a subset
        of the atoms (graph parallelism's owned rows). Groups no atom of the batch may use are skipped.
        ``step_feats``: ``{"image_sum": True, "image_lattice": ...}`` under ``model.dense_periodic: image_sum``."""
        if self.group_envelopes is None:
            raise NotImplementedError("moments_groups is the embedding-cutoff-groups path")
        if nbr_disp is None or nbr_dist is None or list_cutoff is None:
            raise ValueError(
                "moments_groups needs the image list (nbr_disp, nbr_dist, list_cutoff)"
            )
        if self.moments_fn is not None:
            routed = self.moments_fn(
                self, lattice, group_mask, nbr_disp, nbr_dist, list_cutoff, step_feats
            )
            if routed is not None:
                return routed

        live = self._host_hint(
            "list_live", group_mask, lambda: _live_and_periodic(group_mask, lattice)
        )
        if live is not None:
            live, periodic_long_range = live[:-1], live[-1]
        else:
            periodic_long_range = 0.0
        cutoffs = LazyHostCutoffs(
            lambda: self._host_hint(
                "list_cutoffs",
                nbr_dist,
                lambda: self.group_envelopes.clamped_cutoffs().detach().cpu().tolist(),
            )
        )
        over_list = False
        if periodic_long_range > 0 and (step_feats or {}).get("image_sum"):
            # ``model.dense_periodic: image_sum``: the EXACT periodic image sum. A wide group whose clamped cutoff fits inside
            # the image list sums over the list (it holds every image inside ``list_cutoff``: the shortcut, exact for periodic
            # samples too); a wider one sums over the image copies (``image_columns``) on the reference
            periodic_long_range = 0.0
            if dm_long_range_shortcut_admitted(cutoffs, float(list_cutoff), 0.0):
                over_list = True
            else:
                lattice = step_feats["image_lattice"]
        if periodic_long_range > 0:
            _warn_periodic_long_range()
        return self._reference_moments(
            lattice, group_mask, nbr_disp, nbr_dist, list_cutoff, live, cutoffs, over_list=over_list
        )

    def _reference_moments(
        self,
        lattice,
        group_mask,
        nbr_disp,
        nbr_dist,
        list_cutoff,
        live,
        cutoffs,
        groups=None,
        over_list=False,
    ):
        """:meth:`moments_groups` on the torch reference (:func:`~nvalchemi_models.models.chi._backends.cute.embedding.displacement_moments.dm_groups_moments_reference`), in ``nbr_disp``'s dtype;
        ``groups`` restricts it to those groups (the others come back zero)."""
        p_, n_rows = nbr_dist.shape[:2]
        if (
            cutoffs is None
        ):  # inside a capture without a hint, or a gradient reaches the envelope: the live cutoffs
            cutoffs = self.group_envelopes.clamped_cutoffs().detach().cpu().tolist()
        on = [
            (live is None or live[g] > 0) and (groups is None or g in groups)
            for g in range(len(self.rbfs))
        ]
        # dm_fwd's contract: group 0 over the list, every further group over the plain same-sample pairs; a group 0
        # wider than the list (not a shape the model uses) over the plain pairs too
        wide = [g > 0 or cutoffs[g] > float(list_cutoff) + 1e-6 for g in range(len(self.rbfs))]
        if over_list:  # the image-sum shortcut: every wide group fits inside the list (``dm_long_range_shortcut_admitted``)
            wide = [False] * len(self.rbfs)
        n_all = int(lattice.amask.shape[1])
        pos, amask, sid = lattice.pos, lattice.amask, lattice.sid
        rows_pos = _owned_rows(pos, lattice, n_rows) if n_rows != n_all else pos
        rows_sid = _owned_rows(sid, lattice, n_rows) if n_rows != n_all else sid
        gm = (
            torch.ones((p_, n_rows, len(self.rbfs)), dtype=nbr_disp.dtype, device=nbr_disp.device)
            if group_mask is None
            else group_mask.to(nbr_disp.dtype)
        )
        eparams = [self.group_envelopes.lattice_params(g, 0.0)[:3] for g in range(len(self.rbfs))]
        agg, occ = dm_groups_moments_reference(
            nbr_disp, nbr_dist, rows_pos, rows_sid, pos, amask, sid,
            [r.centers for r in self.rbfs], [r.widths() for r in self.rbfs], eparams, gm, float(list_cutoff),
            on, wide, precision=self.kernel_precision,
        )  # fmt: skip
        return -agg, occ
