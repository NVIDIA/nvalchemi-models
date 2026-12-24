# Embedding and head GEMM, six_term

Entries: `entry.py` in `sm100/`, `sm90/` and `sm80/embedding_gemm_six_term/`: `run_plain(a, w_hi, w_mid, w_lo, variant, y, pdl)` on all three, `split(x, h, m, lo)` on sm100, `run_act(a, w_hi, w_mid, w_lo, bias, sid, variant, y, y2, pdl)` on sm90 and sm80. The host caller is `_backends/cute/embedding/six_term_gemm.py` (`run`, `run_presplit`, `run_act`, `split`, `admits`, `impl_for`). This `common/` directory holds only this README.

## What it computes
`y[:, :N] = A (w_hi + w_mid + w_lo)^T`: the fp32 activation `A` is split on chip into bf16 pieces, the fp32 weight arrives pre-split into three bf16 planes with `x = hi + mid + lo` exactly (`split`), and the MMAs accumulate into bounded partial accumulators that are promoted into fp32. `run_act` adds the fused readout: `y = silu(A W^T [+ bias])`, `y2` = the pre-activation when saved, rows with `sid < 0` exactly 0. Callers: `six_term_matmul` (`_backends/cute/gemm/six_term_matmul.py`, the fp32-class linears and the large-M weight gradient) and `SixTermCoreRunner` (`six_term_runners.py`, instances `embedding_readout_in` and `embedding_readout_out` of `spec.py`).

## Inputs and outputs
M = rows, K = reduction length, N = output width.

| name | shape | dtype | meaning |
|---|---|---|---|
| `a` | (M, K); with `A_MN` the `(K, M)` row-major buffer viewed as `(M, K)` | fp32 | activation |
| `w_hi`, `w_mid`, `w_lo` | (N, K) K-contiguous; with `B_NMAJOR` the `(K, N)` buffer of each plane | bf16 | weight planes |
| `variant` | int | | layout bits: 32 `A_MN`, 64 `B_NMAJOR`, 128 `LDC` (sm90, sm80); sm100 reads bits 5 and 6 |
| `y` | (M, NY), NY >= N | fp32 | only `y[:, :N]` is written |
| `bias`, `sid`, `y2` | (N,), (M,), (M, N) | fp32, int32, fp32 | `run_act` only; the host sets `variant = (0 if with_bias else 1) + (8 if save else 0) + (16 if pdl else 0)` |
| `x`, `h`, `m`, `lo` | flat | fp32 in; bf16 out | `split`: `numel % 8 == 0`, 16-byte aligned base |

## Precision
fp32 in and out, bf16 pieces on the multiplier path as above; accumulation runs in bounded partial accumulators promoted into fp32 (module header of `six_term_matmul.py`).

## Supported GPUs
sm100 (10.0 and 10.3, tcgen05), sm90 (wgmma), sm80 (mma): `impl_for(device)` returns `"tcgen05"`, `"wgmma"`, `"mma"` by compute-capability major, else `"none"`. `run_act` has no sm100 engine: `ActUnavailableError` (a `NotImplementedError`, code `six_term_act_not_on_blackwell`). The planner rows `gemm-core-x6` and `six_term-pair` are registered for the Blackwell archs, sm90 and sm80 (`_SIX_TERM_ARCHS` in `tables.py`).

## Limits and refusals
- Host `admits(m, n, k)`: M in [16, 131072], N in [16, 32768], K >= 1, `M*N` and `M*min(K, 16384)` at most 2^31 - 1; `_run_views` raises `ValueError` outside it. A reduction above `K_MAX` = 16384 is chunked (balanced, 64-aligned) and the chunk results are added in order.
- sm100 `split`: `ValueError` unless `x` is contiguous fp32, 16-byte aligned, `numel % 8 == 0`. sm100 `run_plain` pads the planes when they are K-contiguous and `K % 8 != 0`.
- sm100 `plain.gemm` raises `OutputStrideError` (a `ValueError`) when the row length or row stride of `y` is not a multiple of 8 floats; the host passes a `ceil16(N)` view. The sm90 entry raises nothing; sm80 copies through a padded temporary when the row length of `y` is not a multiple of 8. Their shape contract is enforced by the host.

## Determinism
The sources of the three directories contain no atomic operations (searched for `atomic`, `red.add`, `semaphore`). `tests/models/chi/backends/cute/gemm/test_x6_gemm.py` (sm100 only, random normal inputs seeded from the shape, e.g. (M, K, N) = (256, 768, 4096)) asserts bitwise equality of eight `run_presplit` calls on alternating CUDA streams with a reference call, and of a route-cache hit with the engine's own `run_plain`.

## Notes for maintainers
The host creates the engines' lazily cached placeholder tensors before any CUDA-graph recording (`warm_cache_tensors`); a new cached tensor in an engine must be added there. sm90 additionally loads `tma_store_epilogue` and `tiny_full_k` as lazy siblings (`family()`).
