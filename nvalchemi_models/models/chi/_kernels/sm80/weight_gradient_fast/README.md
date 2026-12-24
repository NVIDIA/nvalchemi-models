# Fast weight gradient (Ampere kernel)

Entry: `entry.py`, function `run`. Formula, argument table and admitted shapes: [../../sm100/weight_gradient_fast/README.md](../../sm100/weight_gradient_fast/README.md).

## What it computes
Same operation as the Blackwell directory. `entry.run` only adapts the call: it passes `x = b`, `dy = a`, `dw = y` and variant 4 (every row live) to the kernel module; the row mask is never read, so a view of `a` stands in for it.

## Supported GPUs
Compute capability 8.0 (`_HOPPER_AMPERE` in `_kernels/_operations.py`). Blackwell is served by the sm100 directory.

## Limits and refusals
`entry.run` raises `ValueError` for `trans != 3` and for an `a` that is not a flat fp32 buffer of at least R elements; it does not repeat the other checks of the Blackwell entry (no check of `b`, `y` or alignment at this level). `_plan.run` (`three_term_mma.py`) raises `ValueError` ("outside the wgrad contract") outside the same admission and `RuntimeError` when shared memory is insufficient for the tile.

## Determinism
No atomic operations in the source of this directory.

## Notes for maintainers
Engines: `three_term_mma.py` (called as `_plan.run`): tiles with a stream-K or split-K schedule whose partial sums are reduced by `fixup_streamk` / `reduce_partials`; a separate path for min(M, N) < 64 and one for R <= 8.
Tests: `tests/models/chi/training/test_weight_gradient_route.py`.
