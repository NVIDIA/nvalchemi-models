# List attention backward

Entry module `_kernels/common/list_attention_backward/entry.py`, function `run(*args)` (35 positional arguments with geometry accumulators, or 33 without).

## What it computes
The gradient of the list-attention layer (the forward `list_attention_forward`) with respect to its operands: queries, keys, values, the radial-gate projections `gq` / `gk`, the envelope parameters, and, when requested, the neighbour displacements and atom positions (the force path). It runs once per layer on the backward pass, called from `_backends/cute/attention/list_attention.py` (`_bwd_launch`) and from `AttnImpl.bwd` in `_backends/cute/attention/stage.py`. The cutoff is the smooth taper only.

## Inputs and outputs
P = systems, H = heads, HL = list heads, NR = query rows, N = key columns, C = list slot capacity, DH = 128.

| name | shape | dtype | meaning |
|---|---|---|---|
| `q`, `k`, `v` | (P,H,NR,DH), (P,H,N,DH), (P,H,N,DH) | bf16 | forward operands |
| `gq`, `gk` | (P,NR,HL,64), (P,N,HL,64) | bf16 | radial-gate projections |
| `nbr_disp`, `nbr_dist`, `nbr_col` | list of C slots per row, `nbr_dist.shape[-1]` = C | as built by the caller | compacted image list |
| `pos`, `amask`, `sid` | (P,N,3), (P,N), (P,N) | `amask`, `sid` int32 | geometry, atom mask, sample id |
| `params`, `head_mask` | (2,4) or 16 values; (P,N,H) | fp32 | envelope parameters; head mask |
| `scale`, `list_cutoff`, `dv_cubic_scale`, `row0` | scalars | | forward constants; first query row |
| `want_geom`, `want_params` | ints | | request geometry / parameter gradients |
| `tile_rowptr`, `tile_cols` | tile CSR | int32 | tile structure of the rows |
| `o32`, `lse`, `go`, `dD` | (P,NR,H,DH), (P,H,NR), output gradient, (P,NR,HL,24) | `o32`, `lse`, `dD` fp32; `go` bf16 | forward results and incoming gradients |
| `d_nbr_disp_acc`, `dpos_acc` | as `d_nbr_disp`, `dpos` | fp32 | accumulators, only in the 35-argument call |
| `dq`, `dk`, `dv` | as q, k, v | bf16 | outputs |
| `dgq`, `dgk` | as gq, gk | fp32 | outputs |
| `dparams`, `d_nbr_disp`, `dpos` | (P,2,3), (P,NR,C,3), (P,N,3) | fp32 | outputs |

In the 35-argument call the geometry outputs are accumulator plus gradient (accumulators may alias them); in the 33-argument call they are the plain gradients. The model wrapper reads `dparams` only when `want_params` is 1 (`list_attention.py`); a caller of the raw entry must do the same.

## Precision
The default (bf16) line: `q`, `k`, `v`, `gq`, `gk` and `dq`, `dk`, `dv` are bf16; everything else listed is fp32. The high-precision line is a separate directory, `list_attention_backward_high_precision`.

## Supported GPUs
`entry.py` picks the module by compute-capability major: 9 loads `sm90/list_attention_backward/kernel.py`, 8 loads `sm80/list_attention_backward/entry.py`, any other value loads `sm100/list_attention_backward/kernel.py`. Registration lists sm_90 and sm_80 as the extra architectures (`_HOPPER_AMPERE` in `_kernels/_operations.py`). When a kernel row is unusable or the bundle does not load, `stage.py` falls back to the torch reference.

## Limits and refusals
- Slot capacity C: a multiple of 32 in [32, 8192]; otherwise `ValueError` (sm100 `_bundle`).
- `check_list_bwd_limits`: more than 8192 slots raises `ValueError`; more than 16,777,184 key columns raises `NotImplementedError`.
- Argument count other than 33 or 35 on sm100: `TypeError`.
- The smooth-only kernel raises `RuntimeError` if the process cutoff mode is not `smooth`; a taper width that is not positive raises `ValueError`.
- `params` with 8 values is extended to 16 on sm80 (`ValueError` if neither count).

## Determinism
Not bitwise run to run. The column and pack reductions use fp32 atomic adds, so `dk`, `dv`, `dgk`, `dparams` and `dpos` can differ between calls on identical inputs; because `dv` is stored as bf16, a different summation order can move an element by one bf16 step. Through the whole model this can make forces differ between runs in discrete steps.

## Notes for maintainers
- Every output cell must be written by the kernel; callers pass `torch.empty` buffers.
- The 33-argument call on sm80 / sm90 is turned into the 35-argument one by clearing `d_nbr_disp` and `dpos` with `_flat_clear`, never `Tensor.zero_`.
- Column predicates must not depend on C beyond what the compiled copy keys on (`H`, `HL`, `C`, taper width).
