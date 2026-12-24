# Strided copy

Entry modules `common/strided_copy/strided_copy.py` (functions `run`, `refill`, `gather_rows`, `virial_flush`, `supports`) and `common/strided_copy/rows.py` (functions `cvt`, `groups`). Callers import them through `_backends/cute/layers/strided_copy.py` (`copy_`, `put3`, `get3`, `rows_`, `refill_`, `gather_rows_`, `virial_flush`).

## What it computes
CUDA-core copies with a dtype conversion and the per-step strain virial of the periodic tiles route.
- `run(dst, src)`: `dst[...] = src[...]` for tensors of up to 5 dimensions with any strides.
- `refill(pos_dst, pos_src, cell_dst, cell_src)`: position and cell copies in one launch.
- `gather_rows(dst, src, idx)`: `dst[r] = src[idx[r]]` where `idx[r] >= 0`; other rows are left unchanged.
- `virial_flush(virial, tcell, stack)`: `virial += tcell^T @ stack.sum(0)[0]`, then `stack` is zeroed.
- `rows.cvt(srcs, dsts, hs, h, n, ss, sd, c)`: for 1 to 3 planes, `dst[head, row, :c] = src` for heads below `hs` and zeros for heads `hs` to `h - 1`, strides `ss` / `sd` given as (head, row).
Used by `_backends/cute/periodic_dense/tiles.py` (`prepare`, `finish`, `_restage`), `route.py` (`put3`, `get3`, `virial_flush`, `refill_`) and `runtime.py` (`gather_rows_`).

## Inputs and outputs
Destination passing; all functions write into the tensors given.

| function | operands | dtypes | meaning |
|---|---|---|---|
| `run` | `dst`, `src` of equal shape | fp64, fp32, bf16, fp16, int32 | cast to `dst.dtype` |
| `refill` | contiguous `pos_*`, optional `cell_*` | same set | equal element count per pair |
| `gather_rows` | `dst (R, W)`, `src (T, W)`, `idx (R,)` | dtypes of the table above; `idx` int32 contiguous | row gather |
| `virial_flush` | `virial (3, 3)`, `tcell (3, 3)`, `stack (L, 1, 3, 3)` | fp32, contiguous | virial update |
| `rows.cvt` | planes `(head, row, c)`; default `c` = 128 | fp32, bf16 | row conversion with head padding |

## Precision
One dtype conversion per element, as torch `copy_`. `virial_flush` is fp32: for each output the layers are added in index order, then the product with `tcell`.

## Supported GPUs
Declared for sm100 (10.0, 10.3), sm90, sm80 (`strided_copy` in `FLAT_BUNDLE_CAPS`, `_kernels/_operations.py`); one source. The wrappers fall back to the torch operation on CPU, under `kernel_impl=reference`, on an architecture not declared, or when the operands do not meet a kernel's contract (`ROUTES` counts kernel and torch uses).

## Limits and refusals
- `run`: unsupported operands (not CUDA, shapes differ, more than 5 dimensions, dtype outside the table, different devices) `ValueError`.
- `refill`, `gather_rows`, `virial_flush`: operands outside the table above `ValueError`.
- `rows.cvt` has no argument check; a dtype other than fp32 / bf16 is a `KeyError`. The wrappers use it only for 4-D `(1, H, N, 128)` views with unit last stride (`_rows_ok`).

## Determinism
Elementwise: every destination element is written by one thread, and the sources of both files have no atomic operations. `virial_flush` runs in one CTA, thread `tx < 9` owning output `(tx // 3, tx % 3)`. Tests (`tests/models/chi/backends/cute/layers/test_strided_copy.py`): `test_copy_matches_torch_on_strided_views` and `test_cvt_vector_and_scalar_paths_match_torch` assert bit equality with torch; `test_virial_flush_matches_torch` asserts `assert_close` with rtol and atol 1e-6.

## Notes for maintainers
`rows.cvt` has a 4-wide vector path (aligned operands, strides multiples of 4) and a scalar path; both must keep producing zeros on padded heads. `virial_flush` zeroes `stack` after the barrier that follows the reads; keep that order.
