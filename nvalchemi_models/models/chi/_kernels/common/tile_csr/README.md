# Tile-pair CSR

Entry modules `common/tile_csr/tile_csr.py` (square builder: `run`, `tile_csr`, `supports`) and `common/tile_csr/tile_csr_rect.py` (rectangular builder: `run`).

## What it computes
The list of 128-atom tile pairs that can hold a pair of dense-head atoms within the dense cutoff, as a CSR. Tiles are 128 consecutive atoms in the pack's order. Pair (a, b) is listed when both tiles contain a live atom (`amask != 0`, `dense_live > 0`), their sample-id ranges overlap, and the gap between the bounding boxes of those atoms is below `cutoff` (the gap is computed as in the torch builder, operation for operation). Not listed means no pair inside the cutoff; listed does not guarantee one. The square builder takes rows = columns; the rectangular one takes the first `n_rows` atoms as rows against all columns. The CSR is read by the dense-head attention and the periodic dense step. Callers: the `geom.tile` stage of `_backends/cute/geometry/prep.py` (square `run`), and `local_rect_tile_csr` in `_backends/cute/periodic_dense/step.py` through `_backends/cute/geometry/tile_csr.py` (`rect_tile_csr_native`, `rect_tile_csr_native_blocked`).

## Inputs and outputs
Square `run(pos, amask, sid, dense_live, cutoff, rowptr, cols, fbox, ibox, bits, tile=128)`; P packs, N atoms, T = ceil(N / tile).

| name | shape | dtype | meaning |
|---|---|---|---|
| `pos` | (P, N, 3) | fp32, contiguous | positions |
| `amask`, `sid`, `dense_live` | (P, N) | int32, contiguous | atom mask, sample id, dense-live flag |
| `cutoff` | scalar | | box-gap threshold |
| `rowptr` | (P, T + 1) | int32 | output row pointers |
| `cols` | (P, T * T) | int32 | output column tiles, -1 padded |
| `fbox`, `ibox`, `bits` | (P, T, 6), (P, T, 2), (P, T, ceil(T / 32)) | fp32, int32, int32 | scratch (boxes, sample ranges, keep bits) |

`tile_csr(...)` allocates all of these and returns `(rowptr, cols)`. Rectangular `run(pos, am32, sid, dl32, dense_cutoff, n_rows, tile_rowptr, tile_cols)`: `pos (NC, 3)` fp32, the three flags `(NC,)` int32, `tile_rowptr (TR + 1,)` zero-initialised int32, `tile_cols (TR * TC,)` int32 filled with -1 (the wrapper `rect_tile_csr_native` prepares them), TR = ceil(n_rows / 128), TC = ceil(NC / 128).

## Precision
fp32 positions; the gap, its square and the sum use nearest-even operations to match torch. Integer outputs.

## Supported GPUs
One source for both builders on sm100 (10.0, 10.3), sm90 and sm80 (`tile_csr` in `FLAT_BUNDLE_CAPS`, `_kernels/_operations.py`). Without the kernel (CPU, `kernel_impl=reference`) the torch builder runs.

## Limits and refusals
- Square: `supports` requires CUDA, fp32 contiguous `pos (P, N, 3)`, int32 contiguous `(P, N)` flags, `tile` a multiple of 32 up to 1024, 0 < T <= 4096 and `P * max(T * T, N * 3) < 2^31`; otherwise `run` raises `ValueError`. `native_reason` in geometry prep reports the native path unavailable above 4096 tiles per pack.
- Rectangular: `rect_tile_csr_native` returns `None` unless `tile == 128` and, with `row_start > 0`, both `row_start` and `n_rows` are multiples of 128; `rect_tile_csr_native_blocked` cuts problems with more than 4096 column tiles or more than 2^28 table entries into several launches and raises `RuntimeError` past 2^31 kept entries. `local_rect_tile_csr` raises `BundleUnsupported` (`rect_tile_csr_not_native`) for a CUDA call the kernel cannot take. The rectangular `run` checks nothing.

## Determinism
The square kernel has no atomic operations; each output slot comes from a warp-level prefix scan. The rectangular source uses integer `atomic_or` and `atomic_add` on bit masks and counters. Tests: `test_cute_builder_is_bitwise_the_torch_builder` (`tests/models/chi/backends/cute/geometry/test_tile_csr.py`) asserts the square output equals the torch builder bit for bit on several shapes and that a captured CUDA graph equals the eager call; `test_native_beyond_the_kernel_bound` (`test_rect_tile_csr_blocked.py`, needs a GPU on which the rectangular kernel loads) asserts the rectangular output equals the torch builder's entries.

## Notes for maintainers
The square contract fixes `cols` at T * T per pack. Output order within a row is ascending column tile in both builders (stated in `local_rect_tile_csr`); the torch builder produces the same order.
