# Fast weight gradient (Hopper kernel)

Entry: `entry.py`, function `run`. Formula, argument table and admitted shapes: [../../sm100/weight_gradient_fast/README.md](../../sm100/weight_gradient_fast/README.md).

## What it computes
Same operation as the Blackwell directory. `entry.run` only adapts the call: it passes `x = b`, `dy = a`, `dw = y` and variant 4 (every row live) to the kernel module; the row mask is never read, so a view of `a` stands in for it.

## Supported GPUs
Compute capability 9.0 (`_HOPPER_AMPERE` in `_kernels/_operations.py`). Blackwell is served by the sm100 directory.

## Limits and refusals
`entry.run` raises `ValueError` for `trans != 3` and for an `a` that is not a flat fp32 buffer of at least R elements; it does not repeat the other checks of the Blackwell entry (no check of `b`, `y` or alignment at this level). `launch_plan.run` raises `ValueError` for the shapes, strides, offsets, int32 scope and buffer lengths of the common table (messages "unsupported matrix view", "unsupported offset", "matrix view exceeds int32 scope", "matrix view exceeds input buffer"); M and N may also be swapped there (N a multiple of 4, M a multiple of 128).

## Determinism
No atomic operations in the source of this directory.

## Notes for maintainers
Engines: `launch_plan.py`: 128-row tiles with split-K (`register_a_tile.py`, summed by `split_k_reduce.py`) or 192-row tiles (`tall_192_tile.py`, last partial wave K-split, `TailReduce`), chosen in `run` from the tile count and shared memory; otherwise a plain shared-memory kernel.
Tests: `tests/models/chi/training/test_weight_gradient_route.py`.
