# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Row-chunked layer checkpointing: gradient-force inference whose recompute + backward run per ROW CHUNK.

``ChiBackbone.enable_layer_checkpointing(row_chunks=k)`` (smoke ``--ckpt-layers --bwd-chunks k``). With plain layer
checkpointing (``torch.utils.checkpoint``) the backward of one decoder layer recomputes the WHOLE layer on all of the
rows and then runs its backward: every saved activation of the attention (``q``, the gate projections, ``o32``,
``lse``, the fused input GEMM outputs), the list-attention backward's per-call workspace and its row outputs all
scale with the rows at once. Here the layer's backward is:

1. the KEY SIDE of every column the layer reads (``keyside_packed`` of the input-normed rows), recomputed exactly as
   the forward computed it (grad mode on, nothing saved) and held as a leaf ``ks (P, n_cols, F)``;
2. per row chunk ``[c0, c1)`` (128-row aligned): the chunk's input norm, query side, the rectangular attention
   call over rows ``row0 + [c0, c1)`` against ALL columns (``ks``), ``o_proj`` / dir-value readout, the layer tail, then
   ``autograd.grad`` of the chunk's output with the incoming cotangent's rows -> the chunk's input gradient, its image
   list gradient (row-local), and PARTIAL column gradients of ``ks`` and of the column positions (the dense heads'
   ``dpos``), summed over the chunks in a fixed order (fp32 accumulator for ``ks``);
3. the summed key-side cotangent rounded once to the key side's dtype (as the kernel rounds its own ``dk / dv`` once),
   then per chunk through ``keyside_packed`` and the input norm.

The forward of the layer is the unchunked forward, byte for byte (grad mode on, no saved tensors), so energies are
independent of ``k``. Gradients are a sum over chunks of the kernels' column partials instead of one call's internal
sum: equal up to summation order (the contract's window-sum tolerance, ``attn_list_r8/contract.md``; fp64 CPU
reference: ~1e-15 relative). The only FULL-size tensors of a layer's backward are its saved input (the checkpoint), the
key side and its cotangent (``n_cols`` rows), the input gradient and the image-list gradient; ``k = 1`` keeps the plain
``torch.utils.checkpoint`` path unchanged.

Gate rule: ``row_chunks > 1`` is a TRAINING / large-system MEMORY lever. On the bf16 kernels its forces sit at the default-class
class's own run-to-run noise, so it is NOT a gate reference: the release gates' reference arms stay at
``row_chunks=1`` (the plain per-layer checkpoint).

Scope (else the caller falls back to the plain checkpoint, :func:`row_chunked_reason`): inference (``not training``),
frozen parameters, the fused list path on the rectangular kernels or their torch reference, one pack; the key side is
the rows themselves.
"""

from __future__ import annotations

import contextlib
import dataclasses
from typing import Any

import torch

from nvalchemi_models.models.chi._layers.attention import state as _las
from nvalchemi_models.models.chi._layers.attention.state import keyside_dtype, set_keyside_dtype

__all__ = ["chunk_ranges", "row_chunked_layer", "row_chunked_reason"]

TILE = 128


def chunk_ranges(n_rows: int, n_chunks: int, tile: int = TILE) -> list[tuple[int, int]]:
    """``n_rows`` split into at most ``n_chunks`` consecutive ``[c0, c1)`` pieces of whole ``tile``-row tiles (the last
    one ragged): the kernels' rectangular calls start on a 128-aligned row."""
    tiles = (int(n_rows) + tile - 1) // tile
    k = max(1, min(int(n_chunks), tiles))
    out = []
    for ch in range(k):
        t0, t1 = ch * tiles // k, (ch + 1) * tiles // k
        if t1 > t0:
            out.append((t0 * tile, min(int(n_rows), t1 * tile)))
    return out


def _pack_drop(_t: torch.Tensor) -> None:
    return None


def _unpack_dropped(_x: Any) -> torch.Tensor:
    raise RuntimeError("row_chunked_ckpt: a no-save recompute was back-propagated")


def _no_saved():
    """Grad mode stays ON (the layer takes exactly the gradient-mode code paths of the forward, so the values are the
    forward's bit for bit) but autograd keeps nothing: the graph built here is dropped with its outputs."""
    return torch.autograd.graph.saved_tensors_hooks(_pack_drop, _unpack_dropped)


def _layer_lattice(lf: dict, kwargs: dict):
    """The geometry the kernels read the COLUMN positions from: the image columns' lattice (``lattice_local``), else the lattice."""
    return lf["lattice_local"] if lf.get("lattice_local") is not None else kwargs.get("lattice")


def row_chunked_reason(layer, hidden_states: torch.Tensor, kwargs: dict) -> str | None:
    """None when :func:`row_chunked_layer` covers this layer call, else why not (the caller then keeps the plain
    checkpoint)."""
    attn = getattr(layer, "self_attn", None)
    if attn is None or not (getattr(attn, "head_groups", None) and attn.fused_list_attn):
        return "not the fused list-attention layer"
    if layer.training or torch.is_grad_enabled() is False:
        return "inference with gradients only"
    if any(p.requires_grad for p in layer.parameters()):
        return (
            "parameters require grad (training): the plain checkpoint accumulates their gradients"
        )
    if int(hidden_states.shape[0]) != 1:
        return "one pack only"
    lf = kwargs.get("list_feats") or {}
    if lf.get("kernel_list") is None or lf.get("tile_csr") is None:
        return "no per-step kernel list / tile CSR"
    if _layer_lattice(lf, kwargs) is None:
        return "no lattice geometry"
    return None


class _ChunkedRecompute(torch.autograd.Function):
    """Identity on the layer output computed outside (no saved tensors); the backward is the row-chunked recompute."""

    @staticmethod
    def forward(ctx, runner, out, hidden_states, disp, pos):  # type: ignore[override]
        ctx.runner = runner
        ctx.save_for_backward(hidden_states)
        return out.view_as(out)

    @staticmethod
    def backward(ctx, g):  # type: ignore[override]
        (h,) = ctx.saved_tensors
        gh, gdisp, gpos = ctx.runner.backward(h, g)
        ctx.runner = None
        return None, None, gh, gdisp, gpos


def _recompute_keyside_dtype(h: torch.Tensor, precision: str) -> torch.dtype | None:
    """The dtype the recomputed key side must be stored in so the backward differentiates at the values the FORWARD's attention consumed
    (None = ``list_attn_state.keyside_dtype``, what :meth:`ChiAttention.keyside_packed` stores by default). ``precision``: the layer's line
    (``ChiAttention.kernel_precision``).

    The forward projects k / v / gk straight from the layer input and the list attention takes them as they are: the kernels round the
    operands to ``keyside_dtype`` themselves (bf16 on the bf16 line, fp32 under the six_term line, which is what ``keyside_dtype`` returns), so
    the default stores the same values; the torch reference with the operand rounding off (``operand_rounding`` False: the exact-parity
    arithmetic, fp64 tests, the precision-class default of the six_term line) consumes the full ``h.dtype`` and a narrower key side rounded
    k / v / gk and the key-side cotangent: the forces of ``row_chunks > 1`` differed from the plain checkpoint by ~5e-3. Never wider than
    ``h.dtype`` and never narrower than the default."""
    from nvalchemi_models.models.chi._layers.attention import list_attention as ref_mod

    if ref_mod.operand_rounding(precision != "six_term"):
        return None
    default = keyside_dtype(precision)
    return (
        h.dtype if torch.promote_types(h.dtype, default) == h.dtype and h.dtype != default else None
    )


@contextlib.contextmanager
def _faithful_keyside(h: torch.Tensor, precision: str):
    """Store the recomputed key side in :func:`_recompute_keyside_dtype` for the duration of the call (the key-side dtype switch restored on
    exit)."""
    dt = _recompute_keyside_dtype(h, precision)
    if dt is None:
        yield
        return
    prev = _las._KEYSIDE_DTYPE
    set_keyside_dtype(dt)
    try:
        yield
    finally:
        set_keyside_dtype(prev)


@dataclasses.dataclass
class _Runner:
    layer: Any
    kwargs: dict
    n_chunks: int
    want_disp: bool
    want_pos: bool

    # ------------------------------------------------------------------------------------------------------ helpers
    def _key_side(self, h: torch.Tensor) -> torch.Tensor:
        """``(P, n_cols, F)`` packed ``[k | v | gk]`` of every column, as the forward's attention built it."""
        layer, attn = self.layer, self.layer.self_attn
        h_rg = h.detach().requires_grad_(
            True
        )  # the forward's input required grad: same code paths, same values
        with torch.enable_grad(), _no_saved(), _faithful_keyside(h, attn.kernel_precision):
            packed = attn.keyside_packed(layer.input_layernorm(h_rg))
        return packed.detach()

    def _chunk_kwargs(
        self, c0: int, c1: int, n_cols: int, disp_c, pos_leaf, csr_cache: dict
    ) -> dict:
        from nvalchemi_models.models.chi._geometry.tiles.csr import rect_tile_csr

        kw = dict(self.kwargs)
        lf = dict(kw["list_feats"])
        disp, dist, col = lf["kernel_list"]
        lf["kernel_list"] = (disp_c, dist[:, c0:c1].detach(), col[:, c0:c1])
        lf["row0"] = int(lf.get("row0", 0)) + c0
        key = (c0, c1)
        if key not in csr_cache:
            rowptr, cols = lf["tile_csr"]
            csr_cache[key] = rect_tile_csr(
                rowptr, cols, c0, c1 - c0, TILE, n_col_tiles=(n_cols + TILE - 1) // TILE
            )
        lf["tile_csr"] = csr_cache[key]
        lat = _layer_lattice(self.kwargs["list_feats"], self.kwargs)
        lat_leaf = dataclasses.replace(lat, pos=pos_leaf) if self.want_pos else lat
        if lf.get("lattice_local") is not None:
            lf["lattice_local"] = lat_leaf
        else:
            kw["lattice"] = lat_leaf
        kw["list_feats"] = lf
        hm = kw.get("head_mask")
        kw["head_mask"] = None if hm is None else hm[:, c0:c1]
        for name in ("nbr_disp", "nbr_dist", "nbr_col"):
            t = kw.get(name)
            kw[name] = None if t is None else t[:, c0:c1].detach()
        return kw

    # ------------------------------------------------------------------------------------------------------ backward
    def backward(self, h: torch.Tensor, g: torch.Tensor):
        layer, attn = self.layer, self.layer.self_attn
        lf = self.kwargs["list_feats"]
        disp = lf["kernel_list"][0]
        lat = _layer_lattice(lf, self.kwargs)
        n_rows = int(h.shape[1])
        chunks = chunk_ranges(n_rows, self.n_chunks)

        ks = self._key_side(h)  # (P, n_cols, F) exactly the forward's key side
        n_cols = int(ks.shape[1])
        # the kernels' k / v / gk operands as three LEAVES -- the strided views of the packed buffer the forward handed
        # them -- so autograd returns the kernel's dk / dv / dgk column partials as they are (no concatenation into a
        # packed copy per chunk), summed into an fp32 accumulator of the packed layout (fp64 tests keep fp64)
        ks_views = attn.split_keyside(ks)
        keyside = tuple(t.detach().requires_grad_(True) for t in ks_views)
        g_ks = torch.zeros(
            ks.shape, dtype=torch.promote_types(ks.dtype, torch.float32), device=ks.device
        )
        acc_views = attn.split_keyside(g_ks)  # the same strided views, of the accumulator
        pos_leaf = lat.pos.detach().requires_grad_(True) if self.want_pos else lat.pos
        gh = torch.empty_like(h)
        gdisp = (
            torch.empty(disp.shape, dtype=disp.dtype, device=disp.device)
            if self.want_disp
            else None
        )
        gpos = None
        tail = getattr(layer, "_tail_compiled", None) or layer._tail
        csr_cache: dict = {}
        for c0, c1 in chunks:
            h_c = h[:, c0:c1].detach().requires_grad_(True)
            disp_c = disp[:, c0:c1].detach().requires_grad_(self.want_disp)
            with torch.enable_grad():
                kw = self._chunk_kwargs(c0, c1, n_cols, disp_c, pos_leaf, csr_cache)
                attn_out, _ = attn(
                    hidden_states=layer.input_layernorm(h_c), keyside_full=keyside, **kw
                )
                out_c = tail(h_c, attn_out)
                inputs = (
                    [h_c, *keyside]
                    + ([disp_c] if self.want_disp else [])
                    + ([pos_leaf] if self.want_pos else [])
                )
                grads = torch.autograd.grad(out_c, inputs, g[:, c0:c1], allow_unused=True)
            del attn_out, out_c, kw
            gh[:, c0:c1] = grads[0] if grads[0] is not None else 0.0
            for acc, gk_part in zip(acc_views, grads[1:4], strict=True):
                if gk_part is not None:
                    acc += gk_part  # in place into the accumulator's strided view (fp32 += the kernel's bf16 partial)
            i = 4
            if self.want_disp:
                gdisp[:, c0:c1] = grads[i] if grads[i] is not None else 0.0
                i += 1
            if self.want_pos and grads[i] is not None:
                gpos = grads[i] if gpos is None else gpos + grads[i]
            del grads
        ks_dtype = ks.dtype
        del keyside, ks_views, acc_views, ks
        # the key side's cotangent: rounded ONCE to its dtype (as the kernels round dk / dv once), then, per chunk,
        # keyside_packed + the input norm back to the rows
        g_own = g_ks.to(ks_dtype)
        del g_ks
        for c0, c1 in chunks:
            h_c = h[:, c0:c1].detach().requires_grad_(True)
            with torch.enable_grad(), _faithful_keyside(h, attn.kernel_precision):
                packed_c = attn.keyside_packed(layer.input_layernorm(h_c))
                (gk,) = torch.autograd.grad(
                    packed_c, [h_c], g_own[:, c0:c1].to(packed_c.dtype), allow_unused=True
                )
            if gk is not None:
                gh[:, c0:c1] += gk
            del packed_c, gk
        return gh, gdisp, gpos


def row_chunked_layer(
    layer, hidden_states: torch.Tensor, n_chunks: int, kwargs: dict
) -> torch.Tensor:
    """``layer(hidden_states, **kwargs)`` whose backward recomputes and differentiates the layer per row chunk (module
    docstring). Gradients reach ``hidden_states``, the image list displacements the kernels read
    (``list_feats["kernel_list"][0]``) and the column positions (the image columns' lattice or the lattice)."""
    lf = kwargs["list_feats"]
    disp = lf["kernel_list"][0]
    lat = _layer_lattice(lf, kwargs)
    want_disp = bool(disp.requires_grad)
    want_pos = bool(lat.pos.requires_grad)
    runner = _Runner(layer, kwargs, int(n_chunks), want_disp, want_pos)
    with _no_saved():
        out = layer(hidden_states, **kwargs)
    return _ChunkedRecompute.apply(
        runner,
        out.detach(),
        hidden_states,
        disp if want_disp else None,
        lat.pos if want_pos else None,
    )
