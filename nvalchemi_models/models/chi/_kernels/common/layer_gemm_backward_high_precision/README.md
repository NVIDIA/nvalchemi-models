# Layer GEMM backward (three_term)

Entries: `entry.py` in `sm100/`, `sm90/` and `sm80/layer_gemm_backward_high_precision/`, functions `run_qkv_norm_bwd`, `run_gate_up_bwd`, `run_o_dv_bwd`, `run_down_bwd`. This `common/` directory holds `input_norm_bwd_rows.py` (`run_p3`, `run_p3_in`, `p3_contract`, `supports_p3_in`), the row kernels sm90 and sm80 import as `P`.

## What it computes
The same four backward instances, prologues and products as [../layer_gemm_backward/README.md](../layer_gemm_backward/README.md) (formulas there; instance table in [../layer_gemm_forward/README.md](../layer_gemm_forward/README.md)), on fp32 operands. `run_p3` is the residual-norm backward rows pass; `run_p3_in` is the plain input-norm backward of layer 0, `dx = [dx_res +] rmsbwd(x, g, dn)` with exact zeros where `mask == 0`. Called through the `kernel-three_term-high_precision*` rows of `_backends/cute/gemm/tables.py`.

## Inputs and outputs
Argument lists as in the bf16 backward README. Weights are bf16 `(N, K)`; every activation, cotangent, saved tensor and output is fp32, so `dq`, `dk`, `dv`, `gu`, `dh`, `dy`, `go`, `gd`, `dx` are fp32 here.

| name | shape | dtype | meaning |
|---|---|---|---|
| `p3` | `(eps, dn, x_v, y_br, g_a, g_b, scalar, dx_res, mask, dt_out)` | tensors fp32, `mask` int32 (M,) | `run_o_dv_bwd` and `run_down_bwd` accept `p3` and form the operand from it (sm80 and the sm90 output GEMM require `dy` to be `None`); `scalar` and `dx_res` optional |
| `defer_ws` | (ns, M, K) | fp32 | sm100 `run_gate_up_bwd` only; see `gate_up_bwd_defer`, `deferred_dn`, `DeferredDn` |
| `dn`, `x`, `dx` | (M, D) | fp32, contiguous, 16-byte aligned | `run_p3_in` operands; `g` (D,) fp32, `mask` (M,) int32 |

## Precision
`spec.py: Precision.THREE_TERM`: fp32 operands are split into three bf16 pieces that sum to them exactly, each multiplied by the bf16-valued weight; outputs are fp32.

## Supported GPUs
`sm100/` 10.0 and 10.3, `sm90/` 9.0, `sm80/` 8.0 (see the forward README on 8.6 and 8.9). Planner rows `kernel-three_term-high_precision` (hidden <= 4096, MLP width <= 12288, rows 64 to 131072), `-sm90` and `-sm80` (hidden <= 2048, MLP width <= 8192, rows <= 131072). The `mlp_down_backward` row for large M is in [../mlp_down_backward_high_precision_large/README.md](../mlp_down_backward_high_precision_large/README.md).

## Limits and refusals
- sm100 (`dispatch.py`): M a multiple of 16 in [16, 131072]; weight bf16 row-major `(N, K)` with N a multiple of 128 in [128, 32768] and K a multiple of 64 in [64, 16384], 16-byte aligned; fp32 tensors at least 2-D, at most 2^31 elements, unit last stride, row strides multiples of 4; qkv: `hq` a multiple of 4 in [4, 32], GW a multiple of 4 NB in [4 NB, 16 NB]; output GEMM: `w_o` columns = HQ DH, `w_dv` columns = HL CD with HL a multiple of 4 in [4, 16]; gate/up: N a multiple of 256. `ValueError`.
- sm90: `ValueError` for P3 with D not a multiple of 128 up to 4096, qkv geometry or gate/up N out of scope; `odv_bwd.py` (the output-GEMM backward that `entry.py` calls) defines only that entry; its other three names raise `ValueError`.
- sm80 (`_check_common`): M a multiple of 16 in [16, 131072], N a multiple of 128 up to 32768, K a multiple of 64 up to 16384, `M * max(N, K) <= 2^31`; output GEMM: K a multiple of 512 in [512, 4096], K2 a multiple of 96 in [96, 384]; `ValueError`. `BundleUnsupported` codes `small_m_three_term_bwd_sm80_strided_copy` (unaligned strided output) and `small_m_three_term_bwd_sm80_strided_splitk` (split-K into a row-strided output).
- `input_norm_bwd_rows.py`: M a multiple of 16, D a multiple of 128 up to 4096, M*D <= 2^31; `ValueError` from `run_p3` and `run_p3_in`.

## Determinism
The sources of these directories contain no atomic operations (searched for `atomic`, `red.add`, `semaphore`). No test in the tree asserts run-to-run equality of these GEMMs.

## Notes for maintainers
sm80 `entry.py` imports its GEMM variants (`alternating_banks.py`, `staggered_promotion.py`), the flat split-K fixup (`reduce_flat_scalar.py`) and `prologue_rows_cached.py` at module level after its definitions. The sm90 and sm80 entries rely on `input_norm_bwd_rows.py` from `common/` being on the import path.
