# Output heads (final norm, stacked SwiGLU head, energy / forces / stress or unit seed)

Entry module `common/output_heads/entry.py`, function `run(x, *args)` (28 further positional arguments, below), plus `preload(device=None)`. It loads `sm100/output_heads/kernel.py`, `sm90/...` or `sm80/...` by the device's compute-capability major (9: sm90, 8: sm80, anything else: sm100) and calls that module's `run`.

## What it computes
For a packed batch: the final RMSNorm of the last layer's residual, the K-slot SwiGLU head (gate, up, down with a scale `down_scale`), then per dataset the denormalised outputs: the extensive energy with element references summed per sample in fp64, and for a direct head the forces `(M, K, 3)` and, with stress, `stress (K, S, 6)`. A gradient head (`OUT == 1`) instead writes the unit seed `dEdh (M, D)`, the derivative of the owning slot's physical energy with respect to the last hidden state, fused into the forward. Called by `head_fwd_run` through `_run_kernel_mid` in `_backends/cute/output_heads/stage.py`, once per forward; there is no separate backward.

## Inputs and outputs
M = P * N rows, K slots, D hidden, I head intermediate, DS datasets, S samples, OUT = 10 (direct with stress) or 1 (gradient).

| name | shape | dtype | meaning |
|---|---|---|---|
| `x` | (M, D) | fp32 | last residual, before the final norm |
| `g_final` | (D,) | fp32 | final RMSNorm gain |
| `w_gate`, `w_up` | (K, D, I) | fp32 | head projections |
| `w_down`, `b_down` | (K, I, OUT), (K, OUT) | fp32 | down projection (as stored) and bias |
| `e_mean`, `e_std`, `f_mean`, `f_std`, `s_mean`, `s_std` | (K, DS) | fp64 | normaliser tables |
| `e_refs` | (K, DS, 110) | fp64 | element references (`e_refs_small` of `HeadWeights`) |
| `dataset_to_slot` | (DS,) | int64 | owning slot of each dataset |
| `Z`, `sid` | (P, N) | int64 | atomic numbers, sample ids |
| `dataset_id` | (S,) | int64 | dataset of each sample |
| `workspace` | bytes | uint8 | `M (8 D + 8 I + 256 K + 512)` bytes, from the plan's arena |
| `eps`, `down_scale`, `atom_clamp` | scalars | | norm epsilon, down-projection factor, 6.0 |
| `e_mode`, `f_mode`, `s_mode`, `s_pool` | ints | | transform codes (energy 0 linear / 1 arcsinh_atom; forces 0 / 1 arcsinh / 2 arcsinh_norm; stress 0 / 1 arcsinh); `s_pool` is 1 |
| `energy` | (S, K) | fp64 | output |
| `forces`, `stress`, `dEdh` | (P, N, K, 3), (K, S, 6), (M, D) | fp32 | outputs; the caller points unused ones at arena scratch |

## Precision
fp32 input and weights, fp64 normalisers and energy. The head GEMM operands are staged as bf16 in the workspace on all three architectures. Both precision classes give the same plan and workspace (`test_the_numerics_class_is_a_noop_for_the_head`).

## Supported GPUs
Native rows: Blackwell sm100a / sm103a; ported rows for sm90 and sm80 (`_NATIVE_ARCHS`, `_PORTED_MID_ARCHS` in `_backends/cute/planning/kernel_table.py`); each architecture has its own `kernel.py`. Elsewhere, or outside the limits below, the plan uses the torch reference (`torch_stages.head_fwd_reference`).

## Limits and refusals
- Plan (`head_fwd_plan`): K <= 8; D a multiple of 128 in [256, 4096]; I a multiple of 128 in [256, 8192]; at most 110 elements and 4096 datasets; rows a multiple of 16 in [48, 131072]. Outside these the reference serves the call; with `require_native` the plan raises `BundleUnsupported`. An energy transform other than linear / arcsinh_atom raises `BundleUnsupported` (`energy_transform`).
- `head_fwd_run`: shapes disagreeing with the plan `ValueError`; a native plan without its arena `ValueError`.
- sm100 `run`: M < 48 `ValueError` (the plan's row floor, `MID_MIN_ROWS`); workspace too small `AssertionError`. sm90: `RuntimeError` for a workspace too small.
- Rows with a sample id outside [0, S) are padding; a sample without atoms gets energy and stress 0 (`stage.py` docstring; `test_padding_garbage_nan_does_not_leak` and `test_gradient_padding_nan_and_out_of_range_ids` check the reference route).

## Determinism
The sources of the three `kernel.py` files contain no atomic operations; the plan note in `stage.py` describes the sums as deterministic two-stage sums. No test I found runs a kernel twice and compares.

## Notes for maintainers
The kernels compile at the first call per shape class: call `head_fwd_warmup` (it calls `preload`) before a CUDA graph capture; `entry.run` holds a lock around the first call of each signature. Dataset ownership (`dataset_to_slot`) must equal the model's slot ownership.
