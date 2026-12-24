# Fused SwiGLU activation, bf16, Hopper

Entry: `entry.py`, functions `run_fwd`, `run_bwd`, `run_dbl_bwd` and the generic `run`.

## What it computes
Same operation and entry signatures as `sm100/mlp_swiglu` (formulas in `common/mlp_swiglu_high_precision`), implemented in this directory's `swiglu_elementwise.py`.

## Inputs and outputs
Identical to `sm100/mlp_swiglu`: bf16 `(M, I)` views, layouts `halves` and `planes`, keyword `pdl`.

## Precision
Identical: bf16 operands, fp32 math, one rounding per output. The forward sigmoid uses the single a fast approximate exponential plus reciprocal form without an `|a|` branch, except in the scaled tail carrier (`|a| > 64`).

## Supported GPUs
Hopper, compute capability 9.0. Blackwell is served by `sm100/mlp_swiglu`, Ampere by `sm80/mlp_swiglu`.

## Limits and refusals
The entries in this directory contain no operand checks of their own (no `assert`); the operand contract (bf16 `(M, I)` views, unit inner stride, row stride a multiple of 8 and `>= I`, 16-byte aligned base, `I` a multiple of 128) is the one `sm100/mlp_swiglu` checks and the route enforces before launching. The row limit of this kernel is not stated in its source.

## Determinism
Elementwise: each output element is written once, and the source contains no atomic adds.

## Notes for maintainers
Layout of the kernel: 256-thread CTAs over two rows by 128 lanes by a vector width; 128-bit packets for forward and double backward, 64-bit for backward.
