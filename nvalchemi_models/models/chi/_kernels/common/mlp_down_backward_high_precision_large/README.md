# MLP down backward, large M (three_term)

Entry: `entry.py` in this directory, function `run(a, w, trans, y)`; it imports the kernel of the device's compute-capability major from `sm80/`, `sm90/` or `sm100/mlp_down_backward_high_precision_large/entry.py` (each defines its own `run`).

## What it computes
A plain GEMM with fp32 activation and bf16 weight: `y = a W^T` (`trans = 0`, `w` is `(N, K)`) or `y = a W` (`trans = 1`, `w` is `(K, N)`). It serves one instance, `mlp_down_backward` (see [../layer_gemm_forward/README.md](../layer_gemm_forward/README.md)): after the residual-norm backward rows pass, `dh = dy W_d` is `run(dy, w_d, 1, dh)` (`LargeMEcEntries.run_down_bwd` in `_backends/cute/gemm/mlp_down_backward_high_precision_large.py`). `attention_output_backward` is not routed here: its `gd` columns would need a second GEMM and a copy out of the product tile. The small-M kernels of the same instance are in [../layer_gemm_backward_high_precision/README.md](../layer_gemm_backward_high_precision/README.md).

## Inputs and outputs
M = rows, K = reduction length, N = output width.

| name | shape | dtype | meaning |
|---|---|---|---|
| `a` | (M, K) | fp32 | activation (`dy`); contiguous on sm90 and sm80 |
| `w` | (N, K) for `trans` 0, (K, N) for `trans` 1 | bf16 | weight; contiguous on sm90 and sm80 |
| `trans` | int | | 0 or 1 |
| `y` | (M, N) | fp32 | output, written in place; contiguous on sm90 and sm80 |

## Precision
`spec.py: Precision.THREE_TERM`: the fp32 activation is split into three bf16 pieces against the bf16 weight, fp32 output.

## Supported GPUs
`entry.py` loads `sm80/` for major 8, `sm90/` for major 9 and `sm100/` otherwise. The planner rows `kernel-large-m-high_precision` (Blackwell), `-sm90` and `-sm80` (`_backends/cute/gemm/tables.py`) are registered after `kernel-three_term-high_precision`, cover only `mlp_down_backward`, take rows in the window `LARGE_M_HIGH_PRECISION_WINDOWS` = (2048, 131072) (from 512 rows when the hidden width is at least `LONG_RANGE_D` = 2048), and gate hidden <= 4096 and MLP width <= 12288. The planner rows for sm80 are registered for compute capability 8.0 only.

## Limits and refusals
- All three `run` functions raise `ValueError` for: `trans` not 0 or 1; K not a multiple of 64 in [256, 16384]; N not a multiple of 128 in [256, 32768]; M outside [1, 524288] or `M*K` / `M*N` at or above 2^31; a weight or activation of the wrong rank or dtype (fp32 `a`, bf16 `w`), or a `y` of the wrong shape; sm90 and sm80 also check `y` for rank 2 and fp32 and require contiguous `a`, `w`, `y`.
- The planner's `admits(m, n, k)` repeats this contract and the row declines otherwise (`LargeMEcImpl.reason`).

## Determinism
The sources of the three directories contain no atomic operations (searched for `atomic`, `red.add`, `semaphore`). Tail tiles are split along K into a workspace and summed by a separate reduce kernel (sm100 `three_term_tail_reduce8_kernel`, sm90 `compile_reduce`, sm80 `_compile_reduce`). No test asserts run-to-run equality.

## Notes for maintainers
Tests: `tests/models/chi/backends/cute/gemm/test_mlp_down_backward_high_precision_large.py` (contract, window, table order), `test_mlp_down_backward_high_precision_large_bundle_gpu.py` (arithmetic), `tests/models/chi/kernels/gemm/test_large_m_tail_reducers.py` (sm100 tail reducer). The sm100 `entry.py` loads its two kernel sources under variant constants (`_VARIANTS`) chosen by `trans`, `K` and `tail_plan`.
