# Layer GEMM forward (bf16)

Entries: `entry.py` in `sm100/layer_gemm_forward/`, `sm90/layer_gemm_forward/` and `sm80/layer_gemm_forward/` (`ENTRIES` in `_kernels/_layout.py`), functions `run_qkv_norm`, `run_o_dv`, `run_gate_up`, `run_down`. This `common/` directory holds only this README; it also carries the formulas for the other layer GEMM directories (links below).

## What it computes
The four forward linears of one decoder layer, each as one GEMM with its prologue and epilogue fused. The instance names are those of `_backends/cute/gemm/spec.py`; the planner (`_backends/cute/layers/stage.py`) calls them per layer.

| stage | instance | entry | computes |
|---|---|---|---|
| attention qkv | `attention_qkv` | `run_qkv_norm` | `y = headnorm(A W_qkv^T)`: per-128-column RMSNorm (gains `g_q`, `g_k`) of the q and k columns of the packed `[q gq k v gk]` product; optional save of the pre-norm `[q k]` |
| attention output | `attention_output` | `run_o_dv` | `y = o W_o^T + dmom W_dv^T` |
| MLP gate/up | `mlp_gate_up` | `run_gate_up` | `h[:, 128j+c] = silu(g) * u` with `g = acc[:, 256j+c]`, `u = acc[:, 256j+128+c]`; optional save of `acc` |
| MLP down | `mlp_down` | `run_down` | `y = h W^T` |

`A` is either the plain input `x` or, when `p2` is given, the residual-norm rows pass of the layer boundary (`spec.py: ResNorm`): `v = (x_res + y_br * rsqrt(mean(y_br^2)+eps) * g_a) * s`, `A = v * rsqrt(mean(v^2)+eps) * g_b`, with `v` returned in `v_out`.
The backward instances (`attention_qkv_backward`, `attention_output_backward`, `mlp_gate_up_backward`, `mlp_down_backward`) are in [../layer_gemm_backward/README.md](../layer_gemm_backward/README.md). The three_term variants of all eight: [../layer_gemm_forward_high_precision/README.md](../layer_gemm_forward_high_precision/README.md), [../layer_gemm_backward_high_precision/README.md](../layer_gemm_backward_high_precision/README.md). The large-M `mlp_down_backward` row: [../mlp_down_backward_high_precision_large/README.md](../mlp_down_backward_high_precision_large/README.md). The x6 embedding / head GEMM: [../embedding_gemm_six_term/README.md](../embedding_gemm_six_term/README.md).

## Inputs and outputs
M = rows, N = weight rows, K = reduction length, I = MLP width, D = hidden width, HQ = q heads, HL = list heads, DH = 128, CD = 24, NB = 64. Weights are `(N, K)` row-major.

| name | shape | dtype | meaning |
|---|---|---|---|
| `x` | (M, K) | bf16 | plain A; unused when `p2` is given |
| `p2` | 9-tuple `(pro, eps, x_res, y_br, g_a, g_b, scalar, mask, v_out)` | `x_res`, `y_br`, `g_a`, `g_b`, `v_out` fp32; `mask` int32 (M,) | residual-norm rows pass; `pro` 1 to 3 (1: plain norm of `x_res` with gain `g_b`; 3 takes a 1-element fp32 `scalar`); `v_out` must not alias an input |
| `w` | (N, K) | bf16 | qkv: N = 3 HQ DH + 2 GW with GW = HL NB; gate/up: N = 2 I (gate and up in 128-row blocks); down: (D, I) |
| `g_q`, `g_k`, `hq`, `eps` | (DH,), (DH,), int, float | fp32 | qkv gains, head count, epsilon |
| `y` (qkv) | (M, N), or (M, N + 3 HQ DH) with `scatter` | bf16 | packed output; `scatter` writes the dead-head layout (needs `hq <= 16`) |
| `save` | qkv (M, 2 HQ DH); gate/up (M, N) | qkv fp32; gate/up bf16 | optional pre-norm / accumulator save |
| `o`, `dmom` | (M, HQ DH), (M, HL CD) | `o` bf16; `dmom` fp32 | attention output operands |
| `w_o`, `w_dv` | (D, HQ DH), (D, HL CD) | bf16 | output weights |
| `h` | (M, I) | bf16 | gate/up output and down input |
| `y` (output, down) | (M, D) | fp32 | |
| `pdl` | keyword bool | | programmatic dependent launch; some routes ignore it |

## Precision
`spec.py: Precision.BF16`: the activation is rounded once to bf16, weights are bf16, products accumulate in fp32. `y` of the output and down GEMMs is fp32; the qkv and gate/up outputs are bf16.

## Supported GPUs
`sm100/` serves compute capability 10.0 and 10.3, `sm90/` 9.0, `sm80/` 8.0 (`ARCH_CAPS` in `_layout.py` also maps 8.6 and 8.9 to `sm80/`, but the planner rows are registered for 8.0 only, `ARCH_SM80`). The planner rows `kernel-small-m-fwd`, `kernel-small-m-fwd-sm90`, `kernel-small-m-fwd-sm80` (`_backends/cute/gemm/tables.py`) serve all four instances and gate them to hidden <= 2048, MLP width <= 8192, 8/16/24/32 heads with HL = H/2, rows <= 131072; outside, the planner takes the next row of the instance.

## Limits and refusals
- sm80 (`_check_common`): M a multiple of 16 in [16, 131072], K a multiple of 64 in [64, 16384], N a multiple of 128 in [128, 32768], M*K <= 2^31, `hq` a multiple of 4 in [4, 32]; otherwise `ValueError`. gate/up: N a multiple of 256.
- sm80 `BundleUnsupported` (exception with `reason` and `code`): `small_m_fwd_sm80_splitk` (split-K shapes), `small_m_fwd_sm80_odv_narrow_n` (output GEMM with N <= 512 that no route serves).
- sm90 (`down_validate.py`, `entry.py`): the same M/K/N ranges; P2 needs K a multiple of 128 in [128, 4096]; `hq` in {HL, 2 HL}, `scatter` needs `hq == HL`; `ValueError`. `run_down` has a fixed table of 29 shapes (`_DOWN_ROUTES`); other shapes use the planner.
- sm100 (`dispatch.py`): typed refusals `small_m_fwd_deep_k`, `small_m_fwd_hq_group0_unscattered`, `small_m_fwd_pair_short_k`, `small_m_fwd_zdead_unwritten` (`BundleUnsupported`); `entry.py` raises `ValueError` if `x_res` is not 2-D fp32.

## Determinism
The sources of the three architecture directories contain no atomic operations (searched for `atomic`, `red.add`, `semaphore`). No test in the tree asserts run-to-run equality of these GEMMs.

## Notes for maintainers
The entry names and argument lists above are called by `_backends/cute/gemm/runners.py` (`FusedPhaseRunner`) and must stay equal on all three architectures. The sm90 and sm80 entries are separate sources from sm100, not variants of one file.
