# Periodic dense attention backward, high precision

Entry modules `sm100/periodic_dense_attention_backward_high_precision/dispatch.py`, `sm90/.../dispatch.py`, `sm80/.../dispatch.py`, each with `run(...)`: 31 positional arguments (table below).

## What it computes
The gradient of `periodic_dense_attention_forward` (formulas in `../periodic_dense_attention_forward/README.md`) for the high-precision class, in fp32: `dq`, `dk`, `dv` and the cotangents of the build tables (`dlb` for `lb`, `dent_t`, `dent_b` for the band entries) from `o`, `lse` and `do`. The scores are recomputed from `q`, `k` and the tables. The table cotangents are turned into `dpos` and `dcell` by `periodic_pair_tiles_build_backward`. Called once per layer from `PeriodicTileAttn.bwd` in `_backends/cute/periodic_dense/route.py` through `tiles.bwd`. The bf16 class is `../periodic_dense_attention_backward/README.md`.

## Inputs and outputs
NL = P = 1 at the call sites; HD = dense heads, N = padded rows.

| name | shape | dtype | meaning |
|---|---|---|---|
| `q`, `k`, `v` | (1, 1, HD, N, 128) | fp32 | forward operands, one stride set on sm90 |
| `o`, `do` | (1, 1, N, HD, 128) | fp32 | forward output and its cotangent, one stride set |
| `lse` | (1, 1, HD, N) | fp32 | forward log-sum-exp |
| `amask`, `sid`, `params` | (1, N), (1, N), (1, 2, 4) | int32, int32, fp32 | as in the forward |
| `pos`, `cell`, `tile_rowptr`, `tile_cols` | | | passed as `None` |
| `pt_rowptr` ... `pt_counts` | as the forward tables | int32 / fp32 / int64 | build tables of the layer |
| `scale`, `delta`, `periodic`, `layout` | | | as the forward (0.5, 1, 2 from the route) |
| `dq`, `dk`, `dv` | as `q` | fp32 | outputs |
| `dlb`, `dent_t`, `dent_b` | (1, CAPT, 128, 32), (1, CAPE), (1, CAPE) | fp32 | table cotangents |

## Precision
fp32 operands and outputs. The sm100 kernels are named `six_term` (`periodic_bwd_six_term_*.py`) and keep bf16 workspaces next to fp32 ones (`xp`, `xpr` in `periodic_bwd_six_term_large_n.py`).

## Supported GPUs
sm100 (compute capability 10.0, 10.3), sm90, sm80, one directory each. sm100: N <= 128 `periodic_bwd_six_term_small_n.py`, else `periodic_bwd_six_term_large_n.py`. sm90: `shape_dispatch.py` picks among `tensor_core`, `tensor_core_large_n`, `mid_n`, `column_large_n`, `sparse` from CAPT, CAPE, N and strides. sm80: N <= 8192 `periodic_bwd_six_term_persistent.py`, else `persistent_large_n.py`. Head count: sm100 and sm80 take the call's 4, 8 or 12 (`tiles.bwd_takes_call_heads`); sm90 runs 12 only.

## Limits and refusals
- `tiles.bwd`: NL != 1 or N <= 32 `BundleUnsupported` (`periodic_tiles_nl`, `periodic_tiles_rows`); head count other than 12 where the arch lacks call-head support `ValueError`; N above `bwd_max_rows` (65,536 on sm100, 32,768 elsewhere) `ValueError`.
- The route refuses more than 16,384 rows on sm80 (`check_tiles_size`, `periodic_tiles_size`).
- sm100: HD outside (4, 8, 12) `ValueError`; N above 65,536 (`128 * SLCAP`) `ValueError`.
- sm90: NL * P != 1, HD != 12 or N % 128 != 0 `ValueError`; engines also raise `ValueError` for N > 32,768, NL * P * N > 131,072, strides, and a table capacity the workspace cannot hold.
- sm80: N above 16,384 `ValueError`; head dim != 128 `AssertionError`.

## Determinism
`tests/models/chi/backends/cute/periodic_dense/test_tiles_fp32_bwd_call_heads.py` asserts two calls are bitwise equal on sm80 and sm100 at the student head counts. The sm80 source has one integer atomic add (`persistent_common.py`, a popcount); the sources of sm90 and sm100 contain none. `dq`, `dk`, `dv` and the entry cotangents at HD 4 or 8 equal the 12-head padded call on sm100; `dlb` does as well except for 128 < N < 2048 on the large-N kernel, where two head parts are summed in a different grouping (same test).

## Notes for maintainers
sm90 needs `q`, `k`, `v`, `dq`, `dk`, `dv` on one stride set and `o`, `do` on another; `tiles.bwd` restages operands to meet that. The sm100 small-N engine reads `o`, `lse`, `do` and writes `dq`, `dk`, `dv` contiguous, and `tiles.bwd` copies for it.
