# RMSNorm double backward (fp32), Ampere kernel

Entry: `rmsnorm_double_backward_cp_async_kernels.py`, function `run`. Same arguments and outputs as [`../../common/rmsnorm_double_backward_high_precision/README.md`](../../common/rmsnorm_double_backward_high_precision/README.md).

## What it computes
The same double backward, `d_dy`, `dx2`, `dg2`, called from the same route. Unlike the common kernel it also computes the `ddg` terms when `has_ddg = 1`: `d_dy` gains `+ ddg xh` and `dx2` the `ddg dy` terms (file docstring).

## Precision
Row sums accumulate fp32 4-element partials in fp64; the elementwise outputs are fp32; `dg2` accumulates per thread in fp32 and the finalize sums the per-CTA rows in fp64 (docstring and `Float64` use in the file).

## Supported GPUs
Compute capability 8.0 (`("sm80", "rmsnorm_double_backward_high_precision")` in `TRAINING_ENTRIES`, `_kernels/_training_operations.py`).

## Limits and refusals
- The file raises nothing. `ddx` is read with `x`'s row and head strides (`x.stride(0)`, `x.stride(1)`), so it must have `x`'s layout; `dy`, `d_dy`, `dx2` are addressed as contiguous rows.
- The route still refuses `has_ddg = 1` before the call (`FusedNormShapeError` in `_dbl_call`), so the `ddg` path is not reached from the training route.
- One compile per `(DH, has_ddg)` pair at the first call (`_compiled` key `(N, hd)`) and one workspace per `(device, grid, N)`; run one eager call per shape before a CUDA-graph capture.

## Determinism
File docstring: no atomics, fixed-order finalize. No test asserts bitwise repeatability.

## Notes for maintainers
Persistent CTAs take most row groups (`TAIL_FRAC = 0.08` of the groups go to small tail CTAs that the block scheduler places); rows stream through per-thread cp.async rings in shared memory. With `has_ddg = 0` a row whose `ddx` is all zero skips its `x` / `dy` / `rstd` reads and stores exact zeros.
