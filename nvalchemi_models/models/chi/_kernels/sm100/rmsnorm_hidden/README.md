# Hidden-stream RMSNorm, Blackwell kernel

Entry: `rmsnorm_hidden_kernels.py`, function `run`. Same 19-argument contract and outputs as `../../common/rmsnorm_hidden/README.md`.

## What it computes
The hidden-stream RMSNorm with bf16 rounding, `y = RNE16( RNE16(x) * rsqrt(mean(RNE16(x)^2) + eps) * RNE16(g) )`, and
its backward entries (1 forward, 2 force-leg backward, 3 outer backward, 4 double backward). Called through `fused_rmsnorm_bf16(..., kind="hidden")` in `_backends/cute/training/fused_norm_bf16_functions.py`.

## Design
One persistent row kernel per entry: CTAs of 8 warps, one warp owns one row at a time, two passes over the row with
warp-level reductions. Entries 3 and 4 keep per-warp gain accumulators in shared memory and write one partial row per CTA to a per-call
workspace; a second kernel sums the partial rows in a fixed order.

## Precision
As in the common README: fp32 `x`, `g`, bf16 `dy` / `dyo` / `y` / `d_dy`, fp32 `dx`, `dxo`, `dgo`, `dx2`, `dg2`.

## Supported GPUs
Compute capability 10.0 and 10.3 (`_BW` in `_kernels/_operations.py`). Ampere and Hopper use the common kernel.

## Limits and refusals
- D a multiple of 128 in [128, 4096] at the route; entries 3 and 4 accept D <= 2048 (`_SM_ACC_MAX_D`); larger D raises `ValueError`.
- `has_ddg = 1` raises `ValueError` (the gain-cotangent terms of entry 4 are not computed); an `entry` outside 1-4 raises `ValueError`.

## Determinism
The gain-gradient sums use a fixed order (a tree over the 8 warps of a CTA, then a fixed-order finalize over the partial rows), no atomics, no counters and no process-global state (stated in the comments of `rmsnorm_hidden_kernels.py`).

## Notes for maintainers
Keep the summation order of the finalize kernel (blocks of 8 rows as balanced trees, blocks in sequence); a purely serial chain lost precision at large M.
