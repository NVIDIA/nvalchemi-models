# RMSNorm double backward (fp32)

Entry: `rmsnorm_double_backward_kernels.py`, function `run` (Blackwell and Hopper); Ampere uses `../../sm80/rmsnorm_double_backward_high_precision/rmsnorm_double_backward_cp_async_kernels.py`, function `run` with the same arguments (see [that README](../../sm80/rmsnorm_double_backward_high_precision/README.md)).

## What it computes
The second derivative of the fp32 RMSNorm `y = g x r`, `r = rstd`, for both norm kinds: the hidden norms as rows of `(M, 1, D)` and the per-head query / key norms as `(M, H, DH)`. With `u = g dy`, `a = ddx`, `A = mean(a x) r`, `B = mean(u a)`, `c = mean(u x) r`:
`d_dy = r g (a - A r x)`, `dx2 = r^3 (3 A c - B) x - r^2 c a - r^2 A u`, `dg2 = sum_rows r dy (a - A r x)`.
Called as entry 4 of both fp32 kinds by `_dbl_call` in `_backends/cute/training/fused_norm_functions.py` (`DOUBLE_BACKWARD_OP`); the hidden kind is passed through `unsqueeze(1)`. The forward and first backwards are in [`../rmsnorm_hidden_high_precision/README.md`](../rmsnorm_hidden_high_precision/README.md) and [`../rmsnorm_query_key_high_precision/README.md`](../rmsnorm_query_key_high_precision/README.md).

## Inputs and outputs
`run(dy, x, g, ddx, ddg, rstd, eps, has_ddg, d_dy, dx2, dg2)`: destination passing, all fp32. `eps` is not read (`r` is the given `rstd`); `ddg` is passed to the kernel but its terms are not computed.

| name | shape | meaning |
|---|---|---|
| `dy` | (M, H, DH), row-contiguous | cotangent of `y` |
| `x` | (M, H, DH), unit inner stride | input, row and head strides read from the tensor |
| `g` | (DH,) | gain |
| `ddx` | (M, H, DH) | cotangent of `dx`; its own strides are read here (the route passes `x`'s layout) |
| `rstd` | (M * H,) flat | saved `r` of the forward |
| `has_ddg` | int | must be 0 |
| `d_dy`, `dx2` | (M, H, DH), row-contiguous | outputs |
| `dg2` | (DH,) | gain-gradient output |

## Precision
fp32 arithmetic and fp32 outputs.

## Supported GPUs
Compute capability 10.0, 10.3, 9.0 use this directory; 8.0 uses `sm80/` (`_BW + _HOPPER_AMPERE` in `_kernels/_training_operations.py`, the `("sm80", ...)` row in `TRAINING_ENTRIES`).

## Limits and refusals
- `has_ddg = 1` raises `ValueError` here; the route raises `FusedNormShapeError` first (`_dbl_call`).
- The kernel checks no shapes. The route requires `ddx` to have `x`'s shape and strides (`FusedNormShapeError`) and cuts inputs into 65536-row calls, summing `dg2`.
- One compile per `DH` for the row kernel and one for the finalize kernel, at the first call of each `DH`; the route's `NormRuntime` warns when a shape first appears inside a CUDA-graph capture, so run one eager call per shape before capturing.

## Determinism
The file header states: static grid-stride schedule, per-CTA partial rows of `dg2` summed by a finalize kernel in a fixed order, no atomics anywhere. No test asserts bitwise repeatability.

## Notes for maintainers
A producer warp streams row blocks through a shared-memory ring with bulk copies (`CLUSTER = 2` pads the grid; padded CTAs contribute zero rows to the workspace); consumer warps hold a row. Keep the finalize's fixed order. Tests: `tests/models/chi/training/test_fused_norms.py` (every double-backward check in it goes through this operation).
