# Hidden-stream RMSNorm (bf16 backbone)

Entry: `ampere_hopper_entry.py`, function `run` (Ampere and Hopper); Blackwell uses `../../sm100/rmsnorm_hidden/rmsnorm_hidden_kernels.py`, function `run`. Both take the same arguments.

## What it computes
RMSNorm of the fp32 hidden stream with bf16 rounding at each step:
`y = RNE16( RNE16(x) * rsqrt(mean(RNE16(x)^2) + eps) * RNE16(g) )`, where `RNE16` is round-to-nearest-even to bf16.
One `run` call serves four entries: 1 forward, 2 force-leg backward, 3 outer backward, 4 double backward. The
training route `fused_rmsnorm_bf16(..., kind="hidden")` (in `_backends/cute/training/fused_norm_bf16_functions.py`) calls them for the pre-attention and pre-MLP norms of the bf16-backbone policy.

## Inputs and outputs
`run(x, g, dy, dyo, ddx, ddg, rstd_in, gen_code, eps, entry, has_ddg, y, rstd, dx, dxo, dgo, d_dy, dx2, dg2)`. Outputs are
written into the tensors you pass (destination passing); only the slots of the chosen entry are touched. `gen_code` is ignored.

| name | shape | dtype | meaning |
|---|---|---|---|
| `x` | (M, D) | fp32 | hidden input, rounded to bf16 on load |
| `g` | (D,) | fp32 | gain |
| `dy`, `dyo` | (M, D) | bf16 | output cotangents (`dyo` is read by entry 3 on sm100) |
| `ddx` | (M, D) | fp32 | cotangent of `dx` (entry 4) |
| `ddg` | (D,) | fp32 | cotangent of the gain gradient (entry 4 with `has_ddg`) |
| `rstd_in` | (M,) / (M, 1) | fp32 | saved `rstd` for entries 2-4 |
| `eps`, `entry`, `has_ddg` | scalars | | epsilon, 1-4, 0 or 1 |
| `y`, `rstd` | (M, D), (M,) | bf16, fp32 | entry 1 outputs |
| `dx` | (M, D) | fp32 | entry 2: value already rounded to bf16, held in fp32 |
| `dxo`, `dgo` | (M, D), (D,) | fp32 | entry 3: unrounded pieces |
| `d_dy` | (M, D) | bf16 | entry 4 |
| `dx2`, `dg2` | (M, D), (D,) | fp32 | entry 4: unrounded pieces |

## Precision
Single precision class: bf16 rounding of input, gain and output as above; sums and products in fp32. The unrounded
pieces (`dxo`, `dx2`, `dgo`, `dg2`) are summed by the caller and rounded once (`_GradRound` in `fused_norm_bf16_functions.py`).

## Supported GPUs
This directory serves sm80 and sm90 (A100 and H100 class); the same source runs on both (`extra_capabilities=_HOPPER_AMPERE` in `_kernels/_training_operations.py`). Blackwell sm100 has its own kernel: see `../../sm100/rmsnorm_hidden/README.md`.

## Limits and refusals
- `run` raises `ValueError` for `entry` outside 1-4 (`ampere_hopper_entry.py`).
- The route validates before launching (`validate_hidden_layout_bf16`): fp32 `x` and `g`, contiguous, 16-byte aligned,
  D a multiple of 128 in [128, 4096]; otherwise `FusedNormShapeError`. There is no torch fallback behind a fused call.
- A cotangent on the gain gradient (`has_ddg = 1`) is refused by the route with `FusedNormShapeError`.
- M = 0 returns without work (`rmsnorm_hidden_row_kernels.py`).

## Determinism
The source of this kernel contains no atomic operations.

## Notes for maintainers
`ampere_hopper_entry.py` only maps the 19-argument contract onto `rmsnorm_hidden_row_kernels.py` (rank-3 `(M, 1, D)` views, zero-size tensors for unused slots, detached tensors because of the dlpack export). Keep the rounding points of the entries identical to `rmsnorm_hidden_kernels.py`.

