# List attention forward, high precision

Entry module `_kernels/common/list_attention_forward_high_precision/entry.py`, function `run(*args, **kw)` (25 positional arguments).

The operation is the one of [`list_attention_forward`](../list_attention_forward/README.md) (same geometry, gate, envelope, softmax and outputs); this file lists what differs.

## What it computes
The same list-attention layer in fp32-class arithmetic: the fp32 operands are split into three bf16 pieces and each score contraction runs six ordered products accumulated in fp32 (`sm100/list_attention_forward_high_precision/kernel.py`, the three-piece split and the six-product `S = Q K^T`). Smooth cutoff and the soft radial-gate clamp (`RAD_CLAMP_SOFT_KNEE`) only. It is the forward of the model's high-precision line, called from `_fwd_launch` in `_backends/cute/attention/list_attention.py` and from `AttnImpl.fwd` in `_backends/cute/attention/stage.py` (bundle `LIST_ATTN_FWD_SIX_TERM_REACH_BUNDLE`). Its outputs feed the matching backward and the double backward (`o32` and `lse`).

## Inputs and outputs
Same names, shapes and order as the common forward, except:

| name | shape | dtype | meaning |
|---|---|---|---|
| `q`, `k`, `v`, `gq`, `gk` | as the common forward | fp32 | strided: unit last stride, 16-byte rows, 16-byte aligned |
| `o` | | | absent: the argument list is `..., row0, gen_code, o32, D, lse` |
| `params` | (2,4) or 16 values | fp32 | the 8-float table is extended to 16 by the sm100 kernel, the sm90 kernel and (in `entry.py`) the sm80 path |

On sm100 `run` also accepts the keywords `stage` and `state`: `stage="check"` returns `False`, any other `stage` raises `ValueError`. The rest of the tensors keep the common forward's shapes and dtypes; `D` is (P,NR,HL,24), `lse` (P,H,NR), `o32` (P,NR,H,DH).

## Precision
fp32 operands and outputs; every tensor-core contraction is the six-product form above.

## Supported GPUs
`entry.py` picks the module by compute-capability major: 9 loads `sm90/.../kernel.py`, 8 loads `sm80/.../kernel.py`, anything else `sm100/.../entry.py` (which calls `kernel.run`). Registration lists sm_90 (`_HOPPER_ONLY`); the sm80 folder exists and `bundle_capabilities` takes its capability from the folder, so the registry accepts 8.0 as well. The planner serves sm_90 / sm_80 up to 1024 slots (`_PORTED_HIGH_PRECISION_ATTN_MAX_SLOTS`); wider lists run the torch reference.

## Limits and refusals
- sm100: C a multiple of 32 in [32, 8192], `row0` a multiple of 128 with `row0 + NR <= N`, H = 2 HL with HL a multiple of 4 in [4, 24], DH = 128, non-fp32 `q`, `k`, `v`, `gq`, `gk`, a `params` that is not 16 floats after the tail, a tile CSR of the wrong shape: `ValueError`; `entry.py` raises `ContractError` (a `ValueError` subclass) when an operand's shape or dtype disagrees with `q`.
- Process cutoff mode not `smooth`: `RuntimeError` (sm100). A taper width that is not positive: `ValueError`.
- sm90 / sm80: the kernels make no shape check beyond the taper width; the limits come from the planner above.
- Key-side column count above 6,291,456 with dense heads live: `NotImplementedError` from the model wrapper (`check_list_columns`).
- sm100 emits a `RuntimeWarning` once when a row tile touches more occupied column pages than the paged preparation holds and takes the slower fallback.

## Determinism
The only atomics in `sm100/list_attention_forward_high_precision/kernel.py` are Int32 counters; there is no floating-point atomic add. No test asserts run-to-run equality.

## Notes for maintainers
- `gen_code` is never read; keep it in the signature, the callers pass a (1,1) int32 tensor.
- The sm80 grid puts the list CTAs of a pack in `gridDim.x` and the packs in `gridDim.y` (`tests/models/chi/kernels/attention/test_list_attn_fwd_reach_sm80_grid.py`).
- The sm80 entry path appends the taper width (`_params_tail`, `tests/models/chi/kernels/attention/test_attn_params_tail_contract.py`).
