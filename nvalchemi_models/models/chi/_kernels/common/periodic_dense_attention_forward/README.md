# Periodic dense attention forward

Entry modules `sm100/periodic_dense_attention_forward/entry.py`, `sm90/.../entry.py`, `sm80/.../entry.py`, each with `setup(context)` and `run(...)` (25 positional arguments, below). Default-class forward on sm80 and sm90: `call_heads.py` in the same directories, `setup(context)` and `run(...)`.

## What it computes
Attention of the dense head group of one periodic structure over the home atoms, where every pair (i, j) is scored by the sum over all periodic images of j. With `c = cap(scale * q_i . k_j)` per head (`cap` is the identity for |x| <= 8, else `sign(x) (8 + 2 tanh((|x| - 8) / 2))`), the build tables `lb` (log of the summed core-image weights), and the band entries `(t_m, b_m)` give the pair score `s_ij = log( exp(c + lb_ij) + sum_m exp(t_m c + b_m) )` (the tables hold log2 units; oracle: `periodic_scores` in `tests/models/chi/kernels/_oracles/periodic_dense.py`). The output is `o_i = sum_j softmax_j(s_ij) v_j`, with `lse` the log-sum-exp of the scores. The tables come from `periodic_pair_tiles_build`. Called once per layer from `PeriodicTileAttn.fwd` in `_backends/cute/periodic_dense/route.py` (through `tiles.fwd`, or `tiles.fwd_call_heads` for the default class on sm80 and sm90).

## Inputs and outputs
One layer, one pack (NL = P = 1 at the call sites). HD = dense heads, N = padded rows, DH = 128.

| name | shape | dtype | meaning |
|---|---|---|---|
| `q`, `k`, `v` | (NL, P, HD, N, DH) | sm100 and the 12-head sm80 / sm90 entry: fp32; `call_heads.py`: bf16 | operands, read by their strides (unit last stride) |
| `amask`, `sid` | (1, N) | int32 | atom mask, sample id (used by `call_heads.py`) |
| `params` | (1, 2, 4) | fp32 | row 1 is `[c1, alpha, beta, m]` of the layer; read by sm100 and by the sm80 / sm90 entries (c1 selects the route) |
| `pt_rowptr`, `pt_cols` | (1, 1, TR + 1), (1, 1, CAPT) | int32 | tile CSR of the build |
| `pt_lb` | (1, 1, CAPT, 128, 32) | fp32 | `lb` per kept tile (`tiles.fwd_call_heads` requires it contiguous) |
| `pt_off`, `pt_pair`, `pt_t`, `pt_b`, `pt_counts` | (1, 1, CAPT + 1), (1, 1, CAPE) x3, (1, 1, 3) | int64, int32, fp32, fp32, int32 | band entries and counts of the build |
| `scale`, `delta` | scalars | | logit scale; taper width (the route passes 0.5) |
| `periodic`, `layout` | ints | | must be 1 and 2 as the route passes them (`periodic != 1` is refused on sm100) |
| `state` | dict | | from `setup`, keyed on (N, CAPT, CAPE, HD) |
| `o` | (NL, P, N, HD, DH) | fp32 | output; `call_heads.py` also writes `o` in bf16 on the same strides (`o32` fp32 + `o` bf16) |
| `lse` | (NL, P, HD, N) | fp32 | log-sum-exp, unit last stride |

`pos`, `cell`, `tile_rowptr`, `tile_cols` are accepted and passed as `None` by the caller.

## Precision
sm100: fp32 operands; `run` first converts K and V into bf16 split images (three terms per element) held in workspaces allocated by `setup`, and the products run on the tensor cores. `call_heads.py` (sm80, sm90): bf16 `q` / `k` / `v` in, `o32` fp32 out, and `o` is `o32` converted to bf16 (`test_tiles_fwd_call_heads_sm90.py`, `_sm80.py` assert bit equality).

## Supported GPUs
sm100 directory: Blackwell, compute capability 10.0 and 10.3. sm90 and sm80 directories: Hopper and Ampere (`_ARCH_DIR_CAPS` in `_kernels/_operations.py`). Heads: sm100 compiles HD in (4, 8, 12) (`_check_hd`); the sm80 / sm90 `entry.py` setups refuse HD != 12 (the caller zero-pads); `call_heads.py` takes HD 1 to 12.

## Limits and refusals
- sm100: HD outside (4, 8, 12) `ValueError`; N above 65,536 `ValueError`; `head_dim != 128`, `periodic != 1` or `o` with more heads than `q` `ValueError`; `o` / `lse` strides not writable `ValueError`; a state built for another shape `ValueError`.
- sm80 / sm90 `entry.py` setup: NL != 1 (sm90: NL * P != 1), HD != 12 or N % 128 != 0 `ValueError`.
- `tiles.fwd_call_heads` (before any launch, `ValueError`): HD outside 1 to 12; N not a multiple of 128 or outside [128, 32,768]; CAPE >= 2^31; operand dtype, stride or alignment; `k` and `v` on different strides; `lb` not contiguous. sm90 `call_heads.run`: `NotImplementedError` if `periodic != 1`, `TypeError` for dtypes.
- The route refuses an envelope whose band weight bound `m (1 - env(c1 - delta)) log2 e` is not below -20 (`_check_band_weight`, code `periodic_band_weight`): the kernels assume band entries weigh far less than the core.
- Kept column tiles per row tile above 1024 are not checked in the kernel; the route refuses past 32,768 rows (`check_tile_lists`, `periodic_tiles_list_overflow`).

## Determinism
The sm100 forward adds band entries into shared memory with atomic adds (`scatter` in `periodic_presplit.py`); sm90 `call_heads.py` uses an atomic counter. Tests assert that two calls and a captured CUDA graph give the same bits: `test_tiles_fwd_call_heads.py` (sm100, HD 4 / 8 / 12), `test_tiles_fwd_call_heads_sm80.py`, `test_tiles_fwd_call_heads_sm90.py` (two calls; graph for each case).

## Notes for maintainers
`setup` plans the column splits from the SM count (`_nsplit` on sm100, `_plan` on sm80, `_nspl` on sm90; the sm90 state also holds band records sized by CAPE, `rec`); the splits change the fp32 summation order of the partials, not the formulas. The call-head-count tests compare against the 12-head padded call at the same split count.
