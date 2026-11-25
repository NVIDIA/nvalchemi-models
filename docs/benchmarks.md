# Measure native capacity and execution cost

The capacity runner measures native executions on alpha-quartz structures and
checks their numerical results against one upstream 576-atom reference per
model and mode. It records no upstream timing or memory measurements. Results
apply to the recorded checkpoint, source revision, runtime, input size and
execution route.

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

The upstream model is the numerical reference for native qualification. A failed
reference prevents native qualification for that mode, and its failure reason is
retained in the native unavailable row. Upstream reference outputs and runtime
provenance are used for qualification; no upstream benchmark rows are written.

## Native execution routes

| Model/route | Execution measured |
| --- | --- |
| Native AIMNet2, MACE and SevenNet EFS | Compiled energy forward, derivatives outside the compiled call |
| Native UMA EFS | Compiled forward and requested first derivatives |
| Native training | Compiled forward and first derivatives with graph retention; loss backward forms required parameter derivatives |

Native compilation uses PyTorch's selected backend; failures are recorded instead
of falling back to eager. Keep route labels in native comparisons.

UMA-S-1.2.1 OMAT uses unmerged MoLE for inference and training. UMA-M-1.1 OMAT
uses merged MoLE for inference and has no training measurement because the merge
is frozen. Both use neutral charge and native `spin=0`, corresponding to FairChem
multiplicity one. Merge preparation is outside native timing. UMA native training
admission checks physical outputs, finite force/stress-loss parameter gradients
and a finite optimizer update before sampling.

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

At the 576-atom qualification point, force acceptance uses relative RMS error
`RMS(native - upstream) / RMS(upstream) <= 1e-3`. Maximum absolute error is also
recorded. Energy and stress have their own absolute/RMS tolerances, with an
energy relative allowance; MACE has a separate energy absolute threshold.
Consult the native row's validation result for the exact applied limits.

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
