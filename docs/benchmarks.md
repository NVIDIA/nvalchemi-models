# Measure native capacity and execution cost

The capacity runner measures native executions on alpha-quartz structures.
Its upstream 576-atom reference checks numerical results per model and mode.
Results apply to the recorded checkpoint, source revision, runtime, input size
and execution route.

## Prepare and run

Install the native development environment, provision the selected
[upstream environments](../tools/upstream_envs/README.md), and prepare verified
checkpoint sources. UMA is local-only: place the authorized source in the cache
with the catalog filename and digest, as described in
[conversion](converting_models.md#convert-a-local-uma-checkpoint).

The following selects MACE-MPA-0 and unmerged UMA-S at the 576-atom native
measurement size. It assumes UMA's source is in `checkpoints/` and both
interpreters exist. The upstream interpreters provide correctness references.

```bash
uv run --no-sync python -m tools.capacity.run \
  --models mace-mpa-0,uma-s-1p2p1-omat --atoms 576 \
  --upstream-python "mace=$PWD/.venvs/upstream/mace/bin/python" \
  --upstream-python "uma=$PWD/.venvs/upstream/uma/bin/python" \
  --cache-dir checkpoints --output outputs/capacity/results.jsonl
uv run --no-sync --with-requirements tools/bench_requirements.txt \
  python -m tools.capacity.plot \
  --input outputs/capacity/results.jsonl --output-dir outputs/capacity/plots
```

Omit `--atoms` to measure the full native ladder: 576, 1,125, 2,268, 4,608,
9,000, 18,252, 36,864 and 72,000 atoms. The upstream correctness check always
runs once at 576 atoms, even when that size is omitted from the native selection.
Omit `--models` to select the catalog's capacity models; provide an interpreter
for each selected family. `--reconvert` forces fresh native conversion. Use a
new result path, or explicitly request `--force` to replace an existing result
after a complete run.

The defaults are three warmups, at least three samples and at least 200 ms of
accumulated sample time. `--warmups`, `--samples` and `--min-elapsed-ms` control
those choices. More samples do not repair failed correctness qualification.

## What native timing includes

Inference measures requested energy, force and stress work. Training additionally
includes loss construction, gradient clearing, backward and the optimizer step.
Neighbor construction and initial batch preparation occur before sampling.
Geometry evaluated by a native predictor or a complete compiled calculation
remains inside the measured call. For example, native MACE prepares edge vectors
and derivative geometry from positions, cells and image shifts during its
predictor call. Upstream execution is used only to produce the 576-atom
correctness reference and is not timed.

Pristine model and optimizer restoration occurs before each warmup and sample,
outside CUDA events. Events use the selected device's current stream.

The benchmark restores AdamW state saved before the optimizer allocated its
state tensors. Each timed update therefore allocates that state again. Report
this setup when comparing against a continuously running training loop.

Canonical results are checked against upstream. Optional accelerated comparisons
use the qualified native canonical result for the same checkpoint. If a reference
fails, the native unavailable row retains the reason.

## Native execution routes

EFS means energy, forces and stress.

| Model/route | Execution measured |
| --- | --- |
| Native AIMNet2, MACE and SevenNet EFS (default) | Compiled energy forward, derivatives outside the compiled call |
| Native UMA EFS, FastF32 EFS, and both `--aimnet2-cute` routes | Compiled forward and requested first derivatives |
| Native training | Compiled forward and first derivatives with graph retention; loss backward forms required parameter derivatives |

Native compilation uses PyTorch's selected backend; failures are recorded instead
of falling back to eager. Keep route labels in native comparisons.

UMA-S-1.2.1 OMAT uses unmerged MoLE for inference and training. UMA-M-1.1 OMAT
uses merged MoLE for inference and has no training measurement because the merge
is frozen. Both use neutral charge and native `spin=0`, corresponding to FairChem
multiplicity one. Merge preparation is outside native timing. UMA native training
admission checks physical outputs, finite force/stress-loss parameter gradients
and a finite optimizer update before sampling.

Use `--fastf32` to add an optimized EFS result for UMA-S or UMA-M OMAT.

## Compare AIMNet2 canonical and CuTe EFS

Use `--aimnet2-cute` for an inference comparison on the same converted
checkpoint. Both the canonical Warp and CuTe routes compile the forward and
first derivatives with TF32 and CUDA Graphs disabled. The benchmark measures
the standalone native model, so the results exclude external Coulomb and
D3(BJ). This example uses the
[AIMNet2 interpreter and checkpoint cache](converting_models.md#convert-aimnet2-and-aimnet2-nse).

```bash
uv run --no-sync python -m tools.capacity.run \
  --aimnet2-cute --models aimnet2-wB97M-member-0,aimnet2-nse-wB97M-member-0 \
  --atoms 576,1125 --upstream-python "aimnet2=$PWD/.venvs/upstream/aimnet2/bin/python" \
  --cache-dir checkpoints --output outputs/capacity/aimnet2.jsonl
uv run --no-sync --with-requirements tools/bench_requirements.txt \
  python -m tools.capacity.plot \
  --input outputs/capacity/aimnet2.jsonl --output-dir outputs/capacity/aimnet2-plots
```

To start with empty compiler caches, set these variables before running the
commands above. The benchmark subprocesses can reuse caches within the same run.

```bash
capacity_cache="$(mktemp -d)"
export TORCHINDUCTOR_CACHE_DIR="$capacity_cache/inductor"
export TRITON_CACHE_DIR="$capacity_cache/triton"
export WARP_CACHE_PATH="$capacity_cache/warp"
export CUTE_DSL_CACHE_DIR="$capacity_cache/cute"
export CUDA_CACHE_PATH="$capacity_cache/cuda"
```

At 576 atoms, the runner checks canonical EFS against upstream and CuTe EFS
against canonical. It includes that size even when omitted from `--atoms`. The
padding probe adds 16 slots with geometry and valid neighbors held fixed and
checks each route against its original padding. At 1,125 atoms, when requested,
it compares CuTe EFS against same-size canonical EFS before CuTe sampling.
Subsequent ladder points require finite outputs before sampling.

Widening the padding can trigger compilation even with the valid neighbors
held fixed. The runner measures synchronized first-call wall time at the new
width after running the original shape. That call includes dispatch, any cache
loading or compilation, and execution. Compare steady-state performance using
the warmed CUDA-event timings at the same width. Keep the reported cache
configuration with any first-call comparison.

JSONL records profiled operators and the observed backend. Plots label timed
Warp fallback on the requested CuTe route. CuTe qualification requires matching
results and observed CuTe at both 576-atom paddings. A sampled 1,125-atom CuTe
result also requires both checks. An unmet check or unexpected failure returns
a nonzero exit status with results retained in JSONL. OOM above 576 atoms is a
capacity result. Run
[trained checkpoint qualification](release_operations.md#qualify-aimnet2-optimized-inference)
locally for release evidence alongside these workload measurements.

## Interpret memory

The baseline is PyTorch allocated GPU memory after warmups and synchronization.
It includes live model, gradient and optimizer allocations. Peak allocation covers
the sample loop, including restoration allocations outside the timed events.
Incremental allocation is `max(0, peak - baseline)`.

The memory baseline can include AdamW tensors from the last warmup, although
the next restore removes that optimizer state. With zero warmups, the four
architectures differ. AIMNet2 and SevenNet take the baseline after their validation
update. MACE first restores model and optimizer state and keeps its existing
gradient tensors. UMA keeps its initial model and optimizer snapshots on the host.

These numbers exclude reserved GPU memory, host memory and setup peaks. They are
not total device memory consumption. Report peak allocated memory separately from
the incremental value so resident weights remain visible.

## Read qualification and plots

Upstream parity at 576 atoms and the CuTe cross-route comparisons require a
force relative RMS error of `RMS(candidate - reference) / RMS(reference)` of at
most `1e-3`. Other limits depend on the model, route and output. JSONL validation
entries report the measured maximum absolute and RMS errors.

JSONL rows identify the model, mode, route, workload, atom count,
status, samples, memory and runtime/checkpoint provenance. Handled model failures
produce native rows; upstream correctness failures produce native unavailable
rows with the reference failure reason. Argument, manifest or startup failures
may occur before any row is written. Preserve the raw JSONL with plots.

The plotter uses successful valid native rows for inference/training time and
incremental-memory charts. Peak-memory charts are added when usable peak values
exist. Missing or invalid peaks are omitted, never replaced with zero; those rows
can still contribute timing and incremental-memory points. Optional metadata
remains optional. Plot files describe the selected data, not unmeasured
configurations.
