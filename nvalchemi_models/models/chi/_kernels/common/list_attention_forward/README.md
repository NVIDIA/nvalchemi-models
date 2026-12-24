# List attention forward

Entry module `_kernels/common/list_attention_forward/entry.py`, function `run(*args)` (26 positional arguments: 21 inputs, `gen_code`, then four outputs).

## What it computes
One list-attention layer for the bf16 line. For the list heads, each query atom attends over its compacted list of periodic images: every image gets a radial gate logit from `gq` and `gk` expanded on a 64-channel image basis (softly saturated, knee 9.0, cap 10.0), a distance-envelope weight, and the images of one column atom are merged into one pair score (pairs without an in-window image get the hard mask -1e4). The dense heads use a capped-envelope bias on the plain distance over the tile-pair CSR, hard-masked beyond their cutoff. The result is the softmax output `o = a v`, the direction-value moments `D`, the log-sum-exp `lse`, all multiplied by the per-atom head mask. The cutoff is the smooth taper only. Called from `_fwd_launch` in `_backends/cute/attention/list_attention.py` and from `AttnImpl.fwd` in `_backends/cute/attention/stage.py`.
The high-precision twin is `list_attention_forward_high_precision`; it shares this contract and is described by its differences.

## Inputs and outputs
P = systems (packs), H = heads, HL = H / 2 list heads, NR = query rows, N = key columns, C = list slots per row, DH = 128.

| name | shape | dtype | meaning |
|---|---|---|---|
| `q`, `k`, `v` | (P,H,NR,DH), (P,H,N,DH), (P,H,N,DH) | bf16 | operands, unit last stride, other strides multiples of 8 |
| `nbr_disp`, `nbr_dist`, `nbr_col` | (P,NR,C,3), (P,NR,C), (P,NR,C) | fp32, fp32, int32 | compacted image list |
| `gq`, `gk` | (P,NR,HL,64), (P,N,HL,64) | bf16 | radial-gate projections |
| `pos`, `amask`, `sid` | (P,N,3), (P,N), (P,N) | fp32, int32, int32 | positions, atom mask, sample id |
| `params` | (2,4) or 16 values | fp32 | envelope parameters of the list and the dense group; 16 = the table plus the taper width |
| `head_mask` | (P,NR,H) | fp32 | per-atom head mask |
| `scale`, `list_cutoff`, `dv_cubic_scale` | scalars | | forward constants |
| `want_geom`, `want_params` | ints | | the callers pass 0 |
| `tile_rowptr`, `tile_cols` | (P,TR+1), (P,W) | int32 | tile CSR, TR = ceil(NR/128) |
| `row0` | int | | first query row; rows are `[row0, row0+NR)` of the N columns |
| `gen_code` | (1,1) | int32 | never read |
| `o`, `o32` | (P,NR,H,DH) | bf16, fp32 | outputs |
| `D`, `lse` | (P,NR,HL,24), (P,H,NR) | fp32 | outputs (19 moments plus zero padding) |

## Precision
bf16 tensor-core operands (`q`, `k`, `v`, `gq`, `gk`, `o`); `o32`, `D`, `lse` and the geometry are fp32.

## Supported GPUs
`entry.py` picks the module by compute-capability major: 9 loads `sm90/list_attention_forward/kernel.py`, 8 loads `sm80/list_attention_forward/kernel.py`, anything else `sm100/list_attention_forward/kernel.py`. The registry accepts Blackwell 10.0 and 10.3, Hopper 9.0 and Ampere 8.0 (`_ACCEPTED_CAPABILITIES`, `_HOPPER_AMPERE`, the arch folders). On Hopper the entry sends packs of more than 256 columns (`_SM90_MAX_N`) to the sm80 module. On sm_90 / sm_80 the entry appends the taper width to an 8-float `params` (`_params_tail`) and requires the smooth cutoff.

## Limits and refusals
- C a multiple of 32 in [32, 8192]: `ValueError` on sm100; sm80 and sm90 check the multiple of 32 only. The planner serves sm_90 / sm_80 up to 1024 slots (`_PORTED_ATTN_MAX_SLOTS`); wider lists run the torch reference.
- H = 2 HL, HL a multiple of 4 in [4, 24], DH = 128, 64 gate channels: `ValueError` (on sm100 and sm80; the sm90 `run` checks H = 2 HL, HL a multiple of 4 and DH).
- `row0` a multiple of 128 with `row0 + NR <= N`: `ValueError`. `q`, `k`, `v`, `gq`, `gk`, `o` not bf16, a non-contiguous list tensor, a stride or alignment violation, a tile CSR of the wrong shape, a `params` shape other than (2,4) / 16 floats: `ValueError`.
- Process cutoff mode not `smooth`: `RuntimeError`. A taper width that is not positive: `ValueError`.
- sm100: more than `ATTN_NOFB_NMAX` key columns with a dense cutoff `params[1, 0] >= 64` (`DC_C1MAX`): `NotImplementedError`.
- The model wrapper refuses a key-side column count above 6,291,456 with dense heads live (and above the backward's limit when a backward follows): `NotImplementedError` (`check_list_columns`, `list_cols_limit`).

## Soft radial-gate clamp

The gate logit is saturated softly (knee `RAD_CLAMP_SOFT_KNEE` = 9.0, cap `GATE_CLAMP` = 10.0; `gate_soft`) at both gate sites of
`list_fwd_general.py` (the general gate and the small-square gate) and in the sm80 `list_fwd_general.py`; the loader checks the knee against
`gate_clamp.KNEE`.

## Determinism
The only atomics in the sources are Int32 counters and bit-sets; there is no floating-point atomic add. No test asserts run-to-run equality of the outputs.

## Notes for maintainers
- A kernel file that forms the gate logit defines `RAD_CLAMP_SOFT_KNEE` (`sm100/list_attention_forward/list_fwd_general.py`, `mid_n_long_list.py`, `sm80/list_attention_forward/list_fwd_general.py`); the loader (`gate_clamp.note_bundle_loaded`) compares it with `gate_clamp.KNEE`.
- sm80 / sm90 kernels read the taper width from `params[8]`; the tail construction must stay identical to `cm_params_tail` in `sm100/list_attention_forward/list_fwd_general.py` (`tests/models/chi/kernels/attention/test_attn_params_tail_contract.py`).
- Each PDL kernel of `sm100/list_attention_forward/` ends with an unconditional `griddepcontrol_wait` (`tests/models/chi/kernels/attention/test_pdl_tail_wait_fwd.py`).
