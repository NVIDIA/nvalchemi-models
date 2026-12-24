# List column gradient

Two kernel files in `_kernels/common/list_column_gradient/`, loaded by file through `load_segsum_backend` and `load_scatter_backend` in `_backends/cute/attention/list_column_gradient.py`: `list_col_segsum.py` (function `segsum(keys, perm, grad, n_out)`, destination-passing form `run(keys, perm, grad, out)`) and `list_col_scatter.py` (function `run(dst, src, idx, live)`). The directory has no `entry.py`.

## What it computes
`list_col_segsum.py`: the backward of the image list's column gather `pos[col]`: `out[s] = sum over k with keys[k] == s of grad[perm[k]]` for `s` in `[0, n_out)`, one warp per output row. `keys` are the slot keys `p * N + col` sorted ascending (dead slots keyed past the last row) and `perm` the sorting permutation. Called by `_segsum` in `_backends/cute/attention/list_column_gradient.py` (`gather_list_columns`), which the gradient heads use when they rebuild the image list differentiably.
`list_col_scatter.py`: the column scatter-add of the graph-parallel gradient chunk, `dst[idx[m], :D] += src[m]` for every live slot `m`; columns `D..D+2` of `dst` are not touched. Called by `col_scatter_add` in the same module.

## Inputs and outputs
Segmented sum (`M` slots, `S` output rows):

| name | shape | dtype | meaning |
|---|---|---|---|
| `keys` | (M,) | int32 | sorted slot keys, contiguous |
| `perm` | (M,) | int64 | permutation that sorted the keys |
| `grad` | (M,3) | fp32 | per-slot gradient, contiguous |
| `out` | (S,3) | fp32 | result, contiguous; every row is written |

Scatter-add (`M` slots, `N` destination rows, `D` a multiple of 128):

| name | shape | dtype | meaning |
|---|---|---|---|
| `dst` | (N,D+3) | fp32 | in and out, contiguous, 16-byte aligned |
| `src` | (M,D) | fp32 | slot values, contiguous, 16-byte aligned |
| `idx` | (M,) | int64 or int32 | destination row; live entries are unique (caller contract) |
| `live` | (M,) | bool | slots to add; dead slots are skipped and their `idx` is not used |

## Precision
fp32 throughout; no rounding to a lower precision.

## Supported GPUs
Both files are registered with the capabilities Blackwell 10.0 / 10.3, Hopper 9.0 and Ampere 8.0 (`FLAT_BUNDLE_CAPS`: `list_column_gradient` and the narrower key `list_column_gradient/list_col_scatter.py`); one source serves every architecture. Where the kernel does not load, `col_scatter_add` takes `col_scatter_add_reference` (an `index_add_` on the live rows), and `_segsum` takes `torch.segment_reduce`.

## Limits and refusals
- `segsum`: `supports()` requires CUDA, int32 keys, int64 `perm`, fp32 `grad` (M,3), contiguous tensors, `0 < M < 2^31 - 64` and `0 < n_out < 2^31 - 64`; `run` raises `ValueError` otherwise (also for a wrong `out`).
- `scatter`: `supports()` requires fp32 `dst` / `src`, int64 or int32 `idx`, bool `live`, `D` a multiple of 128, `dst.shape[1] == D + 3`, contiguity, 16-byte alignment of `dst` and `src`, `0 < M < 2^31 - 64`, `0 < N < 2^40`; `run` raises `ValueError` otherwise.
- On CUDA, a call that misses the kernel is reported as a fallback and raises unless the run is an explicit reference run (`route_report.note_fallback`).

## Determinism
The segmented sum has no atomics: each output row is reduced by one warp in a fixed lane assignment and combine tree, so repeated calls on the same sorted input give the same bits (`tests/models/chi/backends/cute/attention/test_list_col_gather.py::test_cute_segsum_matches_torch` compares two kernel runs with `torch.equal`). The scatter-add has no atomics either, each destination row is written once, and its result equals the torch pair bit for bit (`tests/models/chi/backends/cute/attention/test_list_col_scatter.py::test_kernel_is_bitwise_the_torch_pair`).

## Notes for maintainers
- The scatter reads and writes `dst` rows with 16-byte vector accesses after peeling the first `idx mod 4` columns; two live slots with the same `idx` would race, so the caller must pass unique live indices.
- `D` is a compile-time constant: one compile per `D`, not per `(N, M)` (checked by `test_kernel_is_bitwise_the_torch_pair`).
