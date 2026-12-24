# Fused SwiGLU activation, bf16, Ampere

Entry: `entry.py`, functions `run_fwd`, `run_bwd`, `run_dbl_bwd` and the generic `run`.

## What it computes
Same operation and entry signatures as `sm100/mlp_swiglu` (formulas in `common/mlp_swiglu_high_precision`), implemented in this directory's `swiglu_elementwise.py`.

## Inputs and outputs
Identical to `sm100/mlp_swiglu`: bf16 `(M, I)` views, layouts `halves` and `planes`. The keyword `pdl` is accepted and ignored (no `griddepcontrol` on sm_80).

## Precision
Identical: bf16 operands, fp32 math, one rounding per output.

## Supported GPUs
Ampere, compute capability 8.0. Hopper is served by `sm90/mlp_swiglu`, Blackwell by `sm100/mlp_swiglu`.

## Limits and refusals
The entries in this directory contain no operand checks of their own (no `assert`); the operand contract (bf16 `(M, I)` views, unit inner stride, row stride a multiple of 8 and `>= I`, 16-byte aligned base, `I` a multiple of 128) is the one `sm100/mlp_swiglu` checks and the route enforces before launching. The row limit of this kernel is not stated in its source. `run` with a layout other than 0 or 1 raises `ValueError`; with an entry outside 0..2 raises `ValueError`.

## Determinism
Elementwise: each output element is written once, and the source contains no atomic adds.

## Notes for maintainers
Each lane owns one 16-byte packet per operand. Large backward and double-backward calls (`M*I > 2^25`) pipeline four column tiles per CTA through `cp.async` stages.
