# Hidden-stream RMSNorm (fp32)

Entry: `entry.py`, function `run`. One source serves every supported architecture; it routes each call to a backend file in this directory.

## What it computes
RMSNorm of an fp32 hidden stream, no bf16 rounding. With `r = rsqrt(mean(x^2) + eps)`, `xh = x r`, `u = g dy`:
entry 1 forward `y = g xh`, `rstd = r`; entry 2 force-leg backward `dx = r (u - xh c)`, `c = mean(u xh)`;
entry 3 outer backward `dxo = r (g dyo - xh co)`, `co = mean(g dyo xh)`, `dgo = sum_rows dyo xh`.
The double backward is a separate operation: [`../rmsnorm_double_backward_high_precision/README.md`](../rmsnorm_double_backward_high_precision/README.md); `entry` 4 raises.
Called by `fused_rmsnorm(..., kind="hidden")` in `_backends/cute/training/fused_norm_functions.py`, which the `FusedNorms` route (`fused_norms.py`) applies to the fp32 `RMSNorm` modules in training mode.
The bf16-rounded variant is [`../rmsnorm_hidden/README.md`](../rmsnorm_hidden/README.md).

## Inputs and outputs
`run(x, g, dy, dyo, ddx, ddg, rstd_in, gen_code, eps, entry, has_ddg, y, rstd, dx, dxo, dgo, d_dy, dx2, dg2)`: destination passing, only the slots of the chosen entry are used. All tensors are contiguous fp32.

| name | shape | meaning |
|---|---|---|
| `x` | (M, D) | hidden input |
| `g` | (D,) | gain |
| `dy` | (M, D) | entry 2 cotangent |
| `dyo` | (M, D) | entry 3 cotangent |
| `rstd_in` | (M,) | entry 3: saved `rstd`, the fp32 `1 / sqrt(mean(x^2) + eps)` (read by `outer_split` and `small_rows_backward`, not by `forward_outer_ring`); a placeholder in entry 2 |
| `eps` | scalar | epsilon |
| `entry` | scalar | 1, 2 or 3 |
| `y`, `rstd` | (M, D), (M,) | entry 1 outputs |
| `dx` | (M, D) | entry 2 output |
| `dxo`, `dgo` | (M, D), (D,) | entry 3 outputs |

`ddx`, `ddg`, `has_ddg`, `gen_code`, `d_dy`, `dx2`, `dg2` complete the shared 19-argument signature and are not read.

## Precision
fp32 throughout. Where a kernel recomputes `r` it uses `rsqrt`: `force_backward_rows.py`, `small_rows_backward.py` and `outer_split.py` add one Newton step, `forward_outer_ring.py` uses the plain `rsqrt`, `forward_warp_row.py` the fast-math one.

## Supported GPUs
Compute capability 10.0, 10.3, 9.0 and 8.0 (`extra_capabilities=_BW + _HOPPER_AMPERE` in `_kernels/_training_operations.py`); the same source runs on all of them. `arch_gate.py` switches off, below sm90, the features Ampere lacks: PDL, clusters, vector float atomics (scalar atomics instead), L2 prefetch.

## Limits and refusals
- `ValueError` (`entry.py`): `entry` 4 or any value outside 1-3; `x` not 2-D; D not a multiple of 128 in [128, 4096]; M above 65536; a tensor of the entry that is not contiguous fp32 or has the wrong shape. M = 0 returns without writing.
- The route chunks longer inputs into 65536-row calls and sums the gain gradients (`MAX_ROWS` in `fused_norm_functions.py`), and raises `FusedNormShapeError` for inputs outside the table; there is no torch path behind a fused call.
- Routing in `entry.py`: entry 3 with M <= 1536 and D not 768 or 2048 goes to `outer_split`; entry 1 with D = 768 and 128 <= M < 24576, or D = 2048 and M < 2048, goes to `forward_warp_row`; entry 2, and entry 3 with M <= 2048, go to `small_rows_backward` where its `supported(D, M, entry)` holds; everything else uses `force_backward_rows` (entry 2) or `forward_outer_ring` (entries 1, 3).

## Determinism
- `dgo` from `forward_outer_ring` (entry 3, larger M) is accumulated with fp32 vector atomics after a zero kernel (`zero_prefetch.py`), so the add order across CTAs is not fixed.
- `small_rows_backward` and `outer_split` state in their file headers: no zero kernel, no atomics (`outer_split`: deterministic).
- Row sums in `forward_outer_ring` and `force_backward_rows` are per-thread fixed-order sums, warp butterflies and a fixed-order shared-memory combine (file headers). No test asserts bitwise repeatability.

## Notes for maintainers
The entry-3 gain gradient must be zeroed before the row kernel's atomics; `zero_prefetch.py` is that first launch. Tests: `tests/models/chi/training/test_fused_norms.py` (hidden kind at D 768, 1024, 1280, 2048 and M 1 to 8193 against an fp64 chain through the double backward; rows above one chunk).
