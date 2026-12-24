# Layer GEMM backward (bf16)

Entries: `entry.py` in `sm100/layer_gemm_backward/` (`run_qkv_norm_bwd`, `run_gate_up_bwd`, `run_o_dv_bwd`, `run_down_bwd`) and in `sm90/`, `sm80/layer_gemm_backward/` (`run_p5_bf16`, `run_p4_bf16`, `run_p3_bf16`). This `common/` directory holds only this README.

## What it computes
The backward of the four layer linears of [../layer_gemm_forward/README.md](../layer_gemm_forward/README.md) (instance table there). Each builds one operand `P` or `A` in a prologue, then multiplies it with the forward weight (`trans_w`, `spec.py`):

| instance | entry (sm100) | prologue | product |
|---|---|---|---|
| `attention_qkv_backward` | `run_qkv_norm_bwd` | head-norm backward of q and k, packed into the `[q gq k v gk]` cotangent (`run_p5_bf16`) | `dx = P W_qkv` |
| `attention_output_backward` | `run_o_dv_bwd` | residual-norm backward of `dn` (`run_p3_bf16`) | `go = A W_o`, `gd = A W_dv` |
| `mlp_gate_up_backward` | `run_gate_up_bwd` | SwiGLU backward from `gu` and `dh` (`run_p4_bf16`) | `dx = P W_gu` |
| `mlp_down_backward` | `run_down_bwd` | residual-norm backward of `dn` (`run_p3_bf16`) | `dh = A W_d` |

SwiGLU backward: `P[:, 256j+c] = dh * u * silu'(g)`, `P[:, 256j+128+c] = dh * silu(g)`. Residual-norm backward (`spec.py: ResNormBwd`): `dv = [dx_res +] rstd_v (g_b dn - v rstd_v^2 mean(dn v g_b))`, `dt = s dv`, `A = rstd_y (g_a dt - y_br rstd_y^2 mean(y_br g_a dt))`; `dt` is also written (`dt_out`). On sm90 and sm80 these directories hold only the three prologue kernels; the GEMMs run on cuBLASLt (`CublasSpBwd` in `_backends/cute/gemm/kernels.py`).

## Inputs and outputs
sm100 entries; HQ, HL, GW, I, D as in the forward README, DH = 128.

| name | shape | dtype | meaning |
|---|---|---|---|
| `dq`, `dk`, `dv` | (HQ, M, DH) | bf16 | q, k, v cotangents |
| `dgq`, `dgk`, `qk` | (M, GW), (M, GW), (M, 2 HQ DH) | fp32 | gate-projection cotangents, saved pre-norm q and k |
| `g_q`, `g_k`, `hq`, `eps` | (DH,), (DH,), int, float | fp32 | gains, heads, epsilon |
| `dh`, `gu` | (M, I), (M, 2 I) | bf16 | gate/up inputs |
| `dy`, `p3` | `p3 = (eps, dn, x_v, y_br, g_a, g_b, scalar, dx_res, mask, dt_out)` | `dn`, `x_v`, `y_br`, `dt_out` fp32 (M, N); `mask` int32 (M,) | `run_o_dv_bwd` and `run_down_bwd` on sm100 take `p3` and raise `ValueError` without it |
| `w`, `w_o`, `w_dv` | (N, K) as in the forward | bf16 | weights |
| `dx` | (M, K) | fp32 | qkv and gate/up outputs |
| `go`, `gd` | (M, HQ DH), (M, HL CD) | bf16, fp32 | output-GEMM results |
| `dh` (down output) | (M, I) | bf16 | |
| `defer_ws` | (ns, T, cols) | fp32, contiguous | optional; the route leaves split-K partials here and returns a `DeferredDn` for the consumer's P3 rows |
| `p` / `a` (sm90, sm80) | (M, 3 HQ DH + 2 GW), (M, 2 I), (M, D) | bf16, contiguous | operands written by `run_p5_bf16`, `run_p4_bf16`, `run_p3_bf16(p3, a)` |

## Precision
`spec.py: Precision.BF16`: the operand is rounded once to bf16, weights are bf16, accumulation is fp32. `CublasSpBwd` raises `TypeError` for a `dy` that is not bf16.

## Supported GPUs
`sm100/` serves 10.0 and 10.3 through planner row `kernel-small-m-bwd`; `sm90/` (9.0) and `sm80/` (8.0; see the forward README on 8.6 and 8.9) through rows `cublaslt-bwd-sm90` and `cublaslt-bwd-sm80` (the prologue kernels of this directory plus cuBLASLt). All rows serve the four backward instances, gated to hidden <= 2048, MLP width <= 8192, 8/16/24/32 heads with HL = H/2 and rows <= 131072 (`BWD_GATED_ROWS`).

## Limits and refusals
- sm100 `_p3_check`: `dn`, `x_v`, `y_br`, `dt_out` of shape (M, N), `mask` (M,), M*N below 2^31; otherwise `ValueError`. The weights' reduction length must equal the rows' width (`ValueError`). `defer_ws` of another shape, dtype or device raises `ValueError`.
- sm90 `_check_m`: M a multiple of 16 in [16, 131072]. `run_p5_bf16`: `hq` a multiple of 4 in [4, 32], GW a positive multiple of 256; `run_p4_bf16`: I a multiple of 128; `run_p3_bf16`: D a multiple of 128 in [128, 4096]; `p` at most 2^31 elements. `ValueError`.
- sm80: the same scopes with `_check` (`ValueError`); GW a multiple of 4; P3 needs M a multiple of 16.

## Determinism
The sources of these directories contain no atomic operations (searched for `atomic`, `red.add`, `semaphore`). Split-K routes write partials to a workspace that a reduce launch, or the consumer's P3 rows (`DeferredDn`), sum. No test in the tree asserts run-to-run equality of these GEMMs.

## Notes for maintainers
`gate_up_bwd_defer` and `qkv_norm_bwd_defer` report the workspace shape a route would defer; the planner (`_backends/cute/layers/stage.py`, `_DEFER_WS`) allocates it, so both must agree with the route actually taken. sm90 pins the qkv prologue outputs bitwise in `tests/models/chi/kernels/gemm/test_small_m_gemm_bwd_sm90_qkv_pro.py`.
