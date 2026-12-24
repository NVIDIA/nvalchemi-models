# List attention double backward

Entry module `_kernels/common/list_attention_double_backward/entry.py`, function `run(*args)` (43 positional arguments: 33 inputs, 10 outputs).

## What it computes
The vector-Jacobian product of [`list_attention_backward`](../list_attention_backward/README.md), the second derivative that gradient-force training needs. The kernel evaluates the first-order backward on dual numbers (value, tangent) in fp32 and returns the tangents with respect to every operand of that backward. It runs once per layer when the force loss is differentiated, through `_bf16_launch` in `_backends/cute/training/double_backward.py` (registered by `double_backward.enable`) and the autograd function `_ListFusedAttentionR7Bwd` in `_backends/cute/attention/list_attention.py`. Smooth cutoff and soft radial-gate clamp only; the taper width is a compile-time constant (`CM_DELTA` = 0.5). The high-precision line has its own directory, `list_attention_double_backward_high_precision`.

## Inputs and outputs
P, H, HL, NR, N, C, DH as in the common forward. Argument order: `q, k, v, nbr_disp, nbr_dist, nbr_col, gq, gk, pos, amask, sid, params, head_mask, scale, list_cutoff, dv_cubic_scale, want_geom, want_params, tile_rowptr, tile_cols`, then `row0`, `o32, lse, go, dD`, the eight second cotangents `dd_*`, the ten outputs `g2_*`.

| name | shape | dtype | meaning |
|---|---|---|---|
| first 20 inputs | as in the common backward | as there | the backward's operands; `params` is the untailed (2,4) table |
| `row0` | int | | first query row; rows `[row0, row0+NR)` of N columns |
| `o32`, `lse`, `go`, `dD` | (P,NR,H,DH), (P,H,NR), (P,NR,H,DH), (P,NR,HL,24) | fp32, fp32, bf16, fp32 | forward results and the first cotangents (as the backward takes them) |
| `dd_q`, `dd_k`, `dd_v`, `dd_gq`, `dd_gk`, `dd_params`, `dd_nbr_disp`, `dd_pos` | as the matching gradients of the backward | fp32 | the second cotangents |
| `g2_q`, `g2_k`, `g2_v` | (P,H,NR,DH), (P,H,N,DH), (P,H,N,DH) | fp32 | outputs |
| `g2_gq`, `g2_gk` | (P,NR,HL,64), (P,N,HL,64) | fp32 | outputs |
| `g2_params`, `g2_nbr_disp`, `g2_pos` | (P,2,3), (P,NR,C,3), (P,N,3) | fp32 | outputs |
| `g2_go`, `g2_dD` | (P,NR,H,DH), (P,NR,HL,24) | fp32 | outputs |

Row outputs carry NR rows; column outputs (`g2_k`, `g2_v`, `g2_gk`, `g2_pos`) are partial sums over the call's rows. The caller allocates the outputs with `torch.empty` (`_bf16_launch`).

## Precision
Dual-number arithmetic in fp32; `q`, `k`, `v`, `gq`, `gk`, `go` are bf16 strided operands (unit last stride, strides multiples of 8, 16-byte aligned), everything else fp32.

## Supported GPUs
`entry.py` picks the module by compute-capability major: 9 loads `sm90/list_attention_double_backward/kernel.py`, 8 loads `sm80/.../kernel.py`, anything else `sm100/.../entry.py`; each calls its `_run_one`. Registration lists sm_90 and sm_80 as extra architectures (`_HOPPER_AMPERE` in `_training_operations.py`).

## Limits and refusals
- C a multiple of 256 in [256, 1024]: `ValueError`; the training wrapper refuses a wider list with `NotImplementedError` first (`_check_width`).
- H = 2 HL, HL a multiple of 4 in [4, 16], DH = 128: `ValueError`.
- `row0 >= 0` and `row0 + NR <= N`: otherwise `ValueError`. `params` not the untailed (2,4) fp32 table: `ValueError`.
- Argument count other than 43: `TypeError`.
- A process `attn_cutoff_delta` different from `CM_DELTA` (0.5): `RuntimeError`, on every architecture.
- A doubled workspace past 2^31 - 1 elements: `RuntimeError`.
- The training route sends the call to the torch reference instead of this kernel when the list has fewer than 8 heads and the pair-bias floor can bind (`_floor_net`); with `mode='kernel'` this raises `RuntimeError`.

## Determinism
The column and pack reductions use fp32 atomic adds (`atomic_add` in `sm100/list_attention_double_backward/kernel.py`), so the outputs can differ in the last bits between calls on identical inputs. No test asserts run-to-run equality.

## Notes for maintainers
- Every output element must be written by the kernel; callers pass uninitialised buffers.
- The kernel is checked against the torch reference at (H, HL) = (8,4), (16,8), (24,12): `tests/models/chi/kernels/attention/test_list_attn_double_backward_hl_gpu.py`.
