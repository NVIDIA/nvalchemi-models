# Per-head query / key RMSNorm (bf16 backbone)

Entries (one per architecture, same 19-argument contract): `../../sm100/rmsnorm_query_key/rmsnorm_query_key_kernels.py`, function `run`; `../../sm90/rmsnorm_query_key/entry.py` and `../../sm80/rmsnorm_query_key/entry.py`, function `run`. This directory holds only this README.

## What it computes
RMSNorm over the head dimension of the query / key projections with bf16 rounding at each step, one gain shared by all heads:
`y = RNE16( RNE16(x) * rsqrt(mean(RNE16(x)^2) + eps) * RNE16(g) )`, `RNE16` = round-to-nearest-even to bf16.
One `run` serves four entries: 1 forward, 2 force-leg backward, 3 outer backward, 4 double backward. Called through
`fused_rmsnorm_bf16(..., kind="query_key")` in `_backends/cute/training/fused_norm_bf16_functions.py`, the `Bf16Norm.fused` hook applied by `FusedNorms` (`fused_norms.py`) on the `q_norm` / `k_norm` modules.
The hidden-stream counterpart is [`../rmsnorm_hidden/README.md`](../rmsnorm_hidden/README.md).

## Inputs and outputs
`run(x, g, dy, dyo, ddx, ddg, rstd_in, gen_code, eps, entry, has_ddg, y, rstd, dx, dxo, dgo, d_dy, dx2, dg2)`: destination passing; `gen_code` is never read.

| name | shape | dtype | meaning |
|---|---|---|---|
| `x` | (M, H, DH) | bf16 | strided view of the fused projection output (unit inner stride) |
| `g` | (DH,) | fp32 | gain |
| `dy`, `dyo` | (M, H, DH) | bf16 | cotangents, contiguous; entry 3 reads `dyo` on sm100, `dy` on sm90 / sm80 (the route passes the same tensor) |
| `ddx` | as `x` | bf16 | entry 4 cotangent of `dx`, in `x`'s layout |
| `ddg` | (DH,) | fp32 | entry 4 with `has_ddg = 1` (sm90, sm80 only) |
| `rstd_in` | (M, H) | fp32 | saved `rstd`, entries 2-4 |
| `y`, `rstd` | as `dy`, (M, H) | bf16, fp32 | entry 1 outputs |
| `dx` | as `dy` | fp32 | entry 2: value already rounded to bf16, held in fp32 |
| `dxo`, `dgo` | as `dy`, (DH,) | fp32 | entry 3: unrounded pieces |
| `d_dy`, `dx2`, `dg2` | as `dy`, as `dy`, (DH,) | bf16, fp32, fp32 | entry 4: `dx2`, `dg2` unrounded |

## Precision
bf16 activations and cotangents, fp32 `dx` / `dxo` / `dx2` / `dgo` / `dg2`; the caller sums the unrounded pieces and rounds once (`_GradRound` in `fused_norm_bf16_functions.py`). On sm90 and sm80 the gain gradients are accumulated in fp64 and rounded to fp32.

## Supported GPUs
`sm100/` serves compute capability 10.0 and 10.3, `sm90/` 9.0, `sm80/` 8.0 (`_ARCH_DIR_CAPS` in `_kernels/_operations.py`). The three kernel files are separate sources written for their architecture.

## Limits and refusals
- Route (`validate_query_key_layout_bf16`, then `FusedNormShapeError`): `x` bf16 (M, H, DH), H in [1, 64], DH in {64, 128}, unit inner stride, row and head strides multiples of 4 elements, head stride >= DH, row stride >= (H - 1) head strides + DH, 16-byte aligned base; gain contiguous fp32 (DH,). The route cuts inputs into 65536-row calls (`MAX_ROWS`).
- Kernels: `ValueError` for an `entry` outside 1-4; on sm100 also for `has_ddg = 1`. The route refuses `has_ddg = 1` for every arch. On sm90 a DH outside {64, 128} is an `AssertionError` (`assert dh in (64, 128)` in the kernel classes); the sm80 and sm100 kernel files have no DH check, the route is the only guard there.
- sm100 reads strides and pointers of `ddx`, `ddg`, `dx`, `dxo`, `dx2` for its 32-byte alignment test, so pass real tensors (the route passes placeholders).

## Determinism
- sm100: the gain gradients end in fp32 atomic adds after a zero kernel, and the entry keeps one work counter per device (`_counter`); two overlapping calls of the same entry on two streams would share it, so the callers' `NormRuntime` orders them.
- sm90: fixed-order fp64 finalize for entry 3 below 32768 rows (`M * H`) and entry 4 below 131072; at or above those sizes, fp32 atomics.
- sm80: fp64 per-CTA partial rows and a fixed-order finalize; no atomics in the file.

## Notes for maintainers
No test under `tests/models/chi` calls this operation: `test_fused_norms.py` covers the fp32 kinds only. Keep the three arch files' rounding points identical.
