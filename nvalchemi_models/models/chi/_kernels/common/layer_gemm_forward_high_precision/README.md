# Layer GEMM forward (three_term)

Entries: `entry.py` in `sm100/`, `sm90/` and `sm80/layer_gemm_forward_high_precision/`, functions `run_qkv_norm`, `run_o_dv`, `run_gate_up`, `run_down`; `sm100/` also has `run_mlp` and `mlp_ok`. This `common/` directory holds the shared row-pass sources of sm90 and sm80: `prologue_rows_plain.py` (`run_p2`, `supports_p2`) over `rows_last.py` (`run`).

## What it computes
The same four forward linears and the same prologue and epilogue as [../layer_gemm_forward/README.md](../layer_gemm_forward/README.md) (formulas, instance table, `p2` tuple), on fp32 activations. `run_mlp` (sm100) is gate/up with the SwiGLU epilogue followed by down in one call: `y = swiglu(A W_gu^T) W_d^T`, `A` from the `p2` rows pass. Called through the `kernel-three_term-high_precision*` rows of `_backends/cute/gemm/tables.py`.

## Inputs and outputs
Argument lists as in the bf16 README; the differences are the dtypes. The weights are bf16 `(N, K)`; every activation, side input and output is a 2-D fp32 tensor with M rows.

| name | shape | dtype | meaning |
|---|---|---|---|
| `x`, `o`, `dmom`, `h` | (M, K), (M, HQ DH), (M, HL CD), (M, I) | fp32 | activations |
| `y`, `save` | as in the bf16 README | fp32 | outputs; qkv `y` is fp32 too |
| `y_col0` | keyword int (sm100 `run_qkv_norm`) | | write the key side into a column window of `y`; only where `qkv_window_ok` holds |
| `w_gu`, `w_d`, `h`, `y` | `run_mlp(w_gu, w_d, h, y, *, pdl, save, p2)` | bf16, bf16, fp32, fp32 | MLP chain: `h` (M, I), `y` (M, D) |

## Precision
`spec.py: Precision.THREE_TERM`: the fp32 activation is split into three bf16 pieces that sum to it exactly, each multiplied by the bf16-valued weight; outputs are fp32. There is no bf16 rounding of the activation.

## Supported GPUs
`sm100/` 10.0 and 10.3, `sm90/` 9.0, `sm80/` 8.0 (planner rows for 8.0 only, as the bf16 directory). Planner rows: `kernel-three_term-high_precision` (Blackwell: hidden <= 4096, MLP width <= 12288, rows 64 to 131072; below 64 rows the planner takes the next row), `kernel-three_term-high_precision-sm90` and `-sm80` (hidden <= 2048, MLP width <= 8192, rows <= 131072); each serves all eight forward and backward instances.

## Limits and refusals
- sm100 (`dispatch.py`, `_check`): M a multiple of 16 in [64, 131072], K a multiple of 64 in [64, 16384], N a multiple of 128 in [128, 32768], at most 2^31 elements per tensor, fp32 activation and bf16 weight; qkv: `hq` a multiple of 4 in [4, 32], `scatter` needs `hq <= 16`, 2 GW = 2 HL NB with HL a multiple of 4 in [4, 16]; gate/up: N a multiple of 256; violations raise `ValueError`.
- sm100: a call with M < 128 that no 64-row route takes raises `NoRoute` (a `NotImplementedError`; its message says rows are 64 or a multiple of 128).
- `mlp_ok(m, d, i)`: M a multiple of 16 in [64, 512], D a multiple of 128 up to 4096, I a multiple of 128 up to 16384; the MLP chain raises `BundleUnsupported` code `small_m_x3_mlp_chain_odd_nb` for a partial-block count NB that is not a multiple of `RG` (= 2) when M is not 64.
- sm80 (`_check_common`, `_chk`): M a multiple of 16 in [16, 131072], K a multiple of 64 up to 16384, N a multiple of 128 up to 32768; `ValueError`. sm90: `ValueError` for N not matching `3 HQ DH + 2 GW`, gate/up N not a multiple of 256, a P2 K that is not a multiple of 128 in [128, 4096], or an activation over 2^31 elements.
- `common/` rows pass: `supports_p2` accepts D in `D_VALIDATED` = (768, 1024, 1280, 2048) and M a multiple of 16 up to 131072; `run_p2` raises `ValueError` with the reason otherwise, and refuses the dead-head scatter (`dead`).

## Determinism
The sources of these directories contain no atomic operations (searched for `atomic`, `red.add`, `semaphore`). No test in the tree asserts run-to-run equality of these GEMMs.

## Notes for maintainers
The `mlp_chain_*` files (`mlp_chain.py`, `mlp_chain_fused.py`, `mlp_chain_mid_m.py`, `mlp_chain_phases.py`, `mlp_chain_split.py`, `mlp_chain_prologue_rows.py`) serve only `run_mlp`. `mlp_chain_prologue_rows.py` and `persistent_pair_stream_k.py` are thin pins of `layer_fwd_three_term_prologue_rows` (`chain=True`) and `persistent_pair` (`chk=True`).
