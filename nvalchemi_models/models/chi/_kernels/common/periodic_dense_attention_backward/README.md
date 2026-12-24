# Periodic dense attention backward, bf16

Entry modules `sm100/periodic_dense_attention_backward/entry.py`, `sm90/.../entry.py`, `sm80/.../entry.py`, each with `run(...)`: 31 positional arguments, the layout of `periodic_dense_attention_backward_high_precision` (below). All three set `TAKES_VIEWS = True`.

## What it computes
The gradient of `periodic_dense_attention_forward` (formulas there) for the default (bf16) precision class: `dq`, `dk`, `dv` and the cotangents of the build tables, `dlb`, `dent_t`, `dent_b`, given `o`, `lse` and `do`. The scores are recomputed per tile from `q`, `k` and the tables; only `o` and `lse` are kept from the forward (oracle: `attention_bwd` in `tests/models/chi/kernels/_oracles/periodic_tiles.py`). The table cotangents go to `periodic_pair_tiles_build_backward`. Called once per layer from `PeriodicTileAttn.bwd` in `_backends/cute/periodic_dense/route.py` through `tiles.bwd_bf16`.

## Inputs and outputs
Same argument list and table layout as in the high-precision directory's README (`../periodic_dense_attention_backward_high_precision/README.md`); what differs is the dtype.

| name | shape | dtype | meaning |
|---|---|---|---|
| `q`, `k`, `v`, `do` | (1, 1, HD, N, 128); `do` as `o` | bf16 | operands; the kernels need `q`, `k`, `v`, `dq`, `dk`, `dv` on one stride set (sm100 small-N engine: row stride 128) |
| `o`, `lse` | (1, 1, N, HD, 128), (1, 1, HD, N) | fp32 | forward results, read by their strides |
| `dq`, `dk`, `dv` | as `q` | bf16 | outputs |
| `dlb`, `dent_t`, `dent_b` | (1, CAPT, 128, 32), (1, CAPE), (1, CAPE) | fp32 | table cotangents (`_ws` buffers in the caller) |

`tiles.bwd_bf16` accepts fp32 or bf16 caller views and, through `tiles.prepare` / `tiles.finish`, converts only what the kernels do not take as is (one dtype conversion per element, `strided_copy` row kernel) and zero-pads the head count to 12 when HD is not 4, 8 or 12.

## Precision
bf16 `q`, `k`, `v`, `do`, `dq`, `dk`, `dv`; fp32 `o`, `lse` and table cotangents (`tiles.py`: `prepare`).

## Supported GPUs
One kernel set per architecture directory: sm100 (compute capability 10.0 and 10.3), sm90, sm80. Row split: sm100 `entry.py` sends N <= 512 to `periodic_bwd_small_n.py`, else `periodic_bwd_large_n.py`; sm90 uses `periodic_bwd_small_n.py` up to 4096 rows and `periodic_bwd_large_n.py` above (`LARGE_ROWS`).

## Limits and refusals
- `tiles.bwd_bf16`: NL or P other than 1, `BundleUnsupported` code `periodic_tiles_nl`; N <= 32, `periodic_tiles_rows`; N > 32,768, `ValueError`; HD above 12, `ValueError` (`prepare`).
- sm100 `entry.py`: N not a multiple of 128 or above 32,768, `ValueError`; stride and contiguity conditions of the engines are `AssertionError`s.
- sm90: above 4096 rows the kernels run 12 heads (`FIXED_HEADS_ABOVE`, the wrapper pads); a first call at such N under CUDA graph capture without a warmed workspace raises `RuntimeError`; N not a multiple of 128 or more than 256 row tiles, `AssertionError`.
- sm80 `kernel.py`: `head_dim != 128`, N > 32,768, or CAPT / CAPE beyond int32 indexing, `ValueError`.

## Determinism
No atomic instructions in the sources of this directory. Source comments state fixed-order reductions: sm100 `periodic_bwd_small_n.py` (head groups summed in a fixed order, nothing accumulated across CTAs), sm90 `periodic_bwd_large_n.py` (row-owner `dQ`, column-owner fixed-order `dK` / `dV`) and `periodic_bwd_small_n.py` (group order), sm80 `kernel.py` (heads in a fixed order). No test in `tests/models/chi` asserts bitwise repeatability for this directory.

## Notes for maintainers
Keep `TAKES_VIEWS` consistent with `tiles.bwd_bf16`: without it the wrapper accepts bf16 operands only.
