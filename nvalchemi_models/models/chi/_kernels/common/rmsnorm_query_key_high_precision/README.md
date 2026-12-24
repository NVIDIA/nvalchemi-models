# Per-head query / key RMSNorm (fp32)

Entry: `entry.py`, function `run`. One source serves every supported architecture. Entries 1 and 2 go to `row_kernels.py`, entry 3 to `gain_gradient_kernels.py`.

## What it computes
RMSNorm over the head dimension of fp32 query / key rows, one gain shared by all heads, no bf16 rounding. With
`r = rsqrt(mean(x^2) + eps)`, `xh = x r`, `u = g dy`: entry 1 forward `y = g xh`, `rstd = r`; entry 2 force-leg backward `dx = r (u - xh c)`, `c = mean(u xh)`;
entry 3 outer backward `dxo = r (g dyo - xh co)`, `dgo = sum_rows dyo xh`.
The double backward is a separate operation ([`../rmsnorm_double_backward_high_precision/README.md`](../rmsnorm_double_backward_high_precision/README.md)); `entry` 4 raises.
Called by `fused_rmsnorm(..., kind="query_key")` in `_backends/cute/training/fused_norm_functions.py`, applied by `FusedNorms` (`fused_norms.py`) on `q_norm` / `k_norm` modules in training mode. The bf16 variant is [`../rmsnorm_query_key/README.md`](../rmsnorm_query_key/README.md).

## Inputs and outputs
`run(x, g, dy, dyo, ddx, ddg, rstd_in, gen_code, eps, entry, has_ddg, y, rstd, dx, dxo, dgo, d_dy, dx2, dg2)`: destination passing, outputs of the chosen entry only.

| name | shape | dtype | meaning |
|---|---|---|---|
| `x` | (M, H, DH) | fp32 | strided view of the fused projection output, unit inner stride |
| `g` | (DH,) | fp32 | gain |
| `dy`, `dyo` | (M, H, DH) | fp32 | cotangents of entries 2 and 3, contiguous |
| `rstd_in` | (M, H) | fp32 | entry 3: saved `rstd` (read in some size classes, recomputed in others); not read by entry 2 |
| `y`, `rstd` | (M, H, DH), (M, H) | fp32 | entry 1 outputs |
| `dx` | (M, H, DH) | fp32 | entry 2 output |
| `dxo`, `dgo` | (M, H, DH), (DH,) | fp32 | entry 3 outputs |

`ddx`, `ddg`, `has_ddg`, `gen_code`, `d_dy`, `dx2`, `dg2` complete the signature; the kernels read only the strides and pointers of `ddx`, `ddg`, `dx`, `dxo`, `dx2` for a 32-byte alignment test, so pass real tensors.

## Precision
fp32 throughout. The forward uses `rsqrt`; where entries 2 and 3 recompute `r` they use the fast-math `rsqrt` plus one Newton step (`RECOMP` in the two kernel files).

## Supported GPUs
Compute capability 10.0, 10.3, 9.0 and 8.0 (`extra_capabilities=_BW + _HOPPER_AMPERE` in `_kernels/_training_operations.py`). `arch_gate.py` turns off, below sm90, PDL, clusters, vector float atomics (scalar atomics instead) and the L2 prefetch.

## Limits and refusals
- Kernel: `ValueError` for entry 4 or any entry outside the file's own (`entry.py`, `row_kernels.py`: only 1 and 2; `gain_gradient_kernels.py`: only 3). The kernel files check no shapes.
- Route (`validate_query_key_layout`, then `FusedNormShapeError`): fp32 `x` (M, H, DH), H in [1, 64], DH in {64, 128}, unit inner stride, row and head strides multiples of 4, head stride >= DH, row stride >= (H - 1) head strides + DH, 16-byte aligned base, gain contiguous fp32 (DH,). Longer inputs are cut into 65536-row calls and the gain gradients summed.
- The 32-byte vector path needs strides multiples of 8 and 32-byte pointers; otherwise two 16-byte vectors are used (`row_kernels.py` header).

## Determinism
- Entries 1 and 2 (`row_kernels.py`) contain no atomic operations.
- Entry 3: a zero kernel clears `dgo` and 16 work-queue counters; CTAs take warp chunks from the queues with atomic tickets and add their partial gain gradient with fp32 vector atomics (`gain_gradient_kernels.py`). Neither the chunk-to-CTA assignment nor the add order is fixed. Two overlapping entry-3 calls do not share counters (a private counter buffer per call).

## Notes for maintainers
Tests: `tests/models/chi/training/test_fused_norms.py` (`test_query_key_strided_view_matches_the_fp64_norm`, `test_query_key_head_dim_64`, `test_query_key_four_dim_packed_view_keeps_its_shape`) compare forward, force backward and double backward with an fp64 chain on random scaled rows in a fused-projection-like strided view.
