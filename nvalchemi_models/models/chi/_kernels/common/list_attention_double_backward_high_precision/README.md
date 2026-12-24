# List attention double backward, high precision

Entry module `_kernels/common/list_attention_double_backward_high_precision/entry.py`, function `run(*args)` (44 positional arguments: 34 inputs, 10 outputs).

The operation is the one of [`list_attention_double_backward`](../list_attention_double_backward/README.md); this file lists what differs.

## What it computes
The vector-Jacobian product of [`list_attention_backward_high_precision`](../list_attention_backward_high_precision/README.md): dual-number evaluation of the first-order backward, with the high-precision (six-product) form on every tensor-core product and fp32 CUDA-core arithmetic elsewhere. It takes the fp32 attention output `o32` and `lse` of the matching forward (`o32` is not read by the kernel). Smooth cutoff and soft radial-gate clamp only. Called through `_six_term_launch` in `_backends/cute/training/double_backward.py` and the autograd function `_ListFusedAttentionR9Bwd` in `_backends/cute/attention/list_attention.py`.

## Inputs and outputs
Order as in the bf16 double backward, with `gen_code` after the eight `dd_*` arguments and before the ten `g2_*` outputs:

| name | shape | dtype | meaning |
|---|---|---|---|
| `q`, `k`, `v`, `gq`, `gk`, `go` | as in the bf16 double backward | fp32 | strided: unit last stride, 16-byte rows, 16-byte aligned |
| all other inputs and all `g2_*` outputs | as in the bf16 double backward | fp32 / int32 as there | `params` is the (2,4) table; `head_mask` (P,NR,H); `lse` (P,H,NR); `dD` (P,NR,HL,24) |
| `gen_code` | (1,1) | int32 | never read |

`want_geom` and `want_params` are only range-checked (0 or 1) by `contract.py`; both gradients are always computed. `run` returns `None`.

## Precision
fp32 operands and outputs; high-precision (six-product) tensor-core contractions with promoted partials.

## Supported GPUs
`entry.py` picks the entry by compute-capability major: 9 loads `sm90/list_attention_double_backward_high_precision/entry.py`, 8 loads `sm80/.../entry.py`, anything else `sm100/.../entry.py`; the sm100 and sm90 entries call `run_rect` of the folder's `kernel.py`, the sm80 entry runs the contract check and calls its `kernel.run`. Registration lists sm_90 and sm_80 as extra architectures (`_HOPPER_AMPERE`). The training route gates sm_90 to HL <= 12 (`_SIX_TERM_MAX_HL`): an HL = 16 call goes to the torch reference.

## Limits and refusals
- C a multiple of 256 in [256, 1024], H = 2 HL with HL a multiple of 4 in [4, 16]: `ValueError`; the training wrapper refuses a wider list with `NotImplementedError` first (`_check_width`).
- `contract.py` runs first (`ContractError`, a `ValueError`): dtype, device, contiguity, 16-byte alignment, shapes, P < 65536, P * N <= 699,050, flattened extents below 2^31 (`NR * C * 3`). Value checks (sample-id layout and range, mask values, parameter ranges) run only after `set_value_checks(True)` and are skipped during CUDA-graph capture.
- `row0 >= 0`, `row0 + NR <= N`: `ValueError`.
- On sm100 and sm90 there is no cap on N or NR beyond those extents: `run_rect` splits packs, and 128-aligned row ranges of one pack, to stay inside an 8 GiB workspace budget (`_WS_BUDGET`); the first chunk zeroes the column partials and later chunks accumulate. The sm80 kernel has no such splitting.
- The taper width is a runtime value: the kernel appends it to `params` as `params[8]` (`cm_params_tail`; on sm80 in `entry.py`).

## Determinism
Column partials are accumulated with fp32 atomic adds (`atomic_add` in `sm100/list_attention_double_backward_high_precision/kernel.py`, `sm90/.../kernel.py`), including across row chunks. No test asserts run-to-run equality.

## Notes for maintainers
- Raw sample ids in any order within a pack, empty packs (`amask` 0, `sid` -1) and dead-slot junk are handled inside the kernel; `contract.py` documents the limits (sample ids below 2^24).
- The kernel is checked against the torch reference at (H, HL) = (8,4), (16,8), (24,12) in `tests/models/chi/kernels/attention/test_list_attn_double_backward_hl_gpu.py`.
