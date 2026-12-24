# List images

Entry module `_kernels/common/list_images/entry.py`, function `run(pos, cell, inv, pbc, amask, sid, cutoff, C, row0, NR, nbr_disp, nbr_dist, nbr_col, nbr_cnt)` (destination-passing: the last four arguments are outputs).

## What it computes
Builds the compacted periodic-image list of one pack: for every query row `i` in `[row0, row0 + NR)` and every column atom `j` of the same sample (live, equal `sid`), every lattice image whose displacement is shorter than `cutoff` (squared distance below `cutoff^2`; the self image is included with distance 0). The images of a row are written to slots in column order, then in lexicographic shift order, up to `C` slots; the remaining slots are padding. `nbr_cnt` holds the true image count of the row, also when it exceeds `C`. The lists feed the list attention. Called from `geom_prep_dag` in `_backends/cute/geometry/prep.py` (`_list_images_build`), from `_build_pack` in `_backends/cute/training/fused_image_lists.py`, and from `_backends/cute/periodic_dense/step.py` and `route.py`.

## Inputs and outputs
N = columns of the pack (atoms), NR = rows built, C = slots per row.

| name | shape | dtype | meaning |
|---|---|---|---|
| `pos` | (N,3) | fp32 | positions |
| `cell`, `inv` | (N,3,3), (N,3,3) | fp32 | per-atom cell and its inverse |
| `pbc` | (N,3) | fp32 | periodicity flags per atom |
| `amask`, `sid` | (N,), (N,) | int32 | atom mask, sample id (`amask == 1` and `sid >= 0` for a live atom) |
| `cutoff` | float | | list cutoff |
| `C` | int | | slots per row |
| `row0`, `NR` | int | | row window `[row0, row0 + NR)` of the N columns |
| `nbr_disp` | (NR,C,3) | fp32 | displacement of each listed image; padding 0 |
| `nbr_dist` | (NR,C) | fp32 | its length; padding `2 * cutoff` |
| `nbr_col` | (NR,C) | int32 | column index `j`; padding 0 |
| `nbr_cnt` | (NR,) | int32 | true image count of the row |

Output row `r` belongs to atom `row0 + r`. The padding of a row starts at `min(count, C)`; a dead row has count 0 and is all padding (`tests/models/chi/kernels/geometry/test_list_images_padding.py`).

## Precision
fp32 geometry. The list distance is `sqrt` with approximate rounding, 0 when the squared distance is at most 1e-12 (`_list_dist` in `large_rows.py`).

## Supported GPUs
One source for every architecture, switched by constexpr flags at compile time (`large_rows._compile`: fp32 reductions and PDL / bulk copies depend on the compute capability). Registration: Blackwell 10.0 / 10.3, Hopper 9.0, Ampere 8.0 (`FLAT_BUNDLE_CAPS["list_images"]`). The planner serves capacities up to 2048 slots on sm_90 / sm_80 (`_PORTED_MAX_SLOTS`). `entry.py` holds no architecture branch (`tests/models/chi/kernels/geometry/test_list_images_wide_arch.py`).

## Limits and refusals
- `entry.py` routes by the number of columns N: N <= 350 to `small_rows.py`, every other call to `large_rows.py`, for any C. `entry.py` and the kernels raise no Python exception of their own; the compiled functions take contiguous, 16-byte-aligned tensors of the dtypes above (a tensor of another dtype or layout fails inside the compiled call).
- The padding stores of a row assume C is a multiple of 4 (`_pad_cta`); the callers use multiples of 32.
- `large_rows.py` compiles the workspace extent as a 64-bit symbolic size (`cute.SymInt(width=64)`) with `Int64` offsets.
- The lattice shift count per axis is capped at `N_CAP` = 8 in each direction (`nc = min(..., N_CAP)` in `small_rows.py`).

## Determinism
`small_rows.py` has no atomics: slot positions come from a warp prefix scan in a fixed order. `large_rows.py` uses integer atomics (exchange, compare-and-swap, add) in its hash and counter phases; no floating-point atomics. No test asserts run-to-run equality of the list order.

## Notes for maintainers
- Every output cell of a row is written: the live slots by `_write_slot`, the rest by `_pad_cta` / `_pad_range`; callers pass `torch.empty` buffers (`_build_pack`).
- `fused_image_lists.py` copies a pack view whose base is not 16-byte aligned before the call (`_pack`).
