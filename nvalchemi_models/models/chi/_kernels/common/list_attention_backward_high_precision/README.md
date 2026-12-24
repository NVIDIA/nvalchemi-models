# List attention backward, high precision

Entry module `_kernels/common/list_attention_backward_high_precision/entry.py`, function `run(*args, **kw)` (33 positional arguments, or 35 with the two geometry accumulators last).

The operation is the one of [`list_attention_backward`](../list_attention_backward/README.md): the gradient of the list-attention layer with respect to `q`, `k`, `v`, `gq`, `gk`, the envelope parameters and, on request, the displacements and positions. This file lists what differs.

## What it computes
The same gradients in the fp32-class line, for the forward [`list_attention_forward_high_precision`](../list_attention_forward_high_precision/README.md); smooth cutoff and soft radial-gate clamp only. Called from `_bwd_launch` in `_backends/cute/attention/list_attention.py` (bundle `LIST_ATTN_BWD_SIX_TERM_REACH_BUNDLE`, buffers from `_bwd_buffers`) and from `AttnImpl.bwd` in `_backends/cute/attention/stage.py`. The wrapper passes `want_geom = 1` when a gradient of `nbr_disp` or `pos` is needed and `want_params = 1` when one of `params` is needed.

## Inputs and outputs
Names, shapes and order as in the common backward, with these differences:

| name | shape | dtype | meaning |
|---|---|---|---|
| `q`, `k`, `v`, `gq`, `gk`, `go` | as the common backward | fp32 | strided: unit last stride, strides multiples of 4 elements, 16-byte aligned |
| `dq`, `dk`, `dv` | as q, k, v | fp32 | outputs (bf16 in the common backward) |
| `dgq`, `dgk`, `dparams`, `d_nbr_disp`, `dpos` | as the common backward | fp32 | outputs |
| `d_nbr_disp_acc`, `dpos_acc` | as `d_nbr_disp`, `dpos` | fp32 | optional accumulators, LAST (keywords, both or neither); the common backward takes them before `dq` |
| `params` | (2,4) or 16 values | fp32 | on sm90 / sm80 an 8-float table is extended to 16 with the taper width 0.5 |

Without accumulators the sm100 kernel zeroes `d_nbr_disp` and `dpos` itself; the sm90 / sm80 entries clear them with `_flat_clear`. `dparams` is written only when `want_params` is 1 (a compile-time flag of the dense kernels, `dense_plain.py`); the wrapper reads it only then (`list_attention.py`, `gparams = ... if want_params else None`), and a raw caller must do the same.

## Precision
fp32 operands, outputs and accumulation; the contractions use the six-product form of the high-precision forward.

## Supported GPUs
`entry.py` picks the module by compute-capability major: 9 loads `sm90/list_attention_backward_high_precision/entry.py`, 8 loads `sm80/.../entry.py`, anything else `sm100/.../kernel.py`. Registration lists sm_90 and sm_80 as extra architectures (`_HOPPER_AMPERE`). The planner serves sm_90 / sm_80 up to 1024 slots (`_PORTED_HIGH_PRECISION_ATTN_MAX_SLOTS`).

## Limits and refusals
- The taper width is the compile-time constant 0.5: any other process `attn_cutoff_delta` raises `RuntimeError` on every architecture.
- Only one of `d_nbr_disp_acc` / `dpos_acc` given: `ValueError`; accumulator shapes different from `d_nbr_disp` / `dpos` (sm100 general route): `ValueError`.
- H = 2 HL, HL a multiple of 4 in [4, 24], DH = 128: `ValueError` on sm90 and sm80 ("geometry outside the envelope"); sm100 checks the same. sm90 also refuses C not a multiple of 32, and sm90 / sm80 refuse a `params` that is not 16 floats after the adapter.
- Process cutoff mode not `smooth`: `RuntimeError` (sm100 `list_heads.py`).
- Key-side columns above 8,388,608 (`LIST_ATTN_BWD_SIX_TERM_MAX_COLS`): `NotImplementedError` from the model wrapper (`list_cols_limit`, `check_list_columns`).
- sm100 serves P = 1, N = NR <= 256, `row0` = 0, C <= 384 with a separate kernel (`list_bwd_six_term_small_n`, `small_n_route.handles`); every other call takes the general route.

## Determinism
Floating-point atomic adds into `dpos` (`dense_large.py`, `dense_plain.py`) and into `dq` (`dense_plain.py`) make the sm100 outputs depend on the order of the adds; no test asserts run-to-run equality. No number is stated for the size of the differences.

## Notes for maintainers
- The sm90 / sm80 entries copy `dpos_acc` when `want_geom` is 0 and it aliases `dpos` (`tests/models/chi/kernels/attention/test_hp_attn_bwd_arch_adapter.py`).
- The sm90 / sm80 adapters refuse a taper width other than 0.5 (same test file).
