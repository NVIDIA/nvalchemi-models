# Third-party license inventory

Snapshot generated on 2026-11-12 from the locked environments in this repository, with the `setuptools`, `prettytable`, `wcwidth`, Windows-only `colorama` and Windows/emscripten-only `tzdata` records added on 2026-11-17 and the default install environment added on 2026-11-23:

- the default (no CUDA extra), CUDA 12 and CUDA 13 project environments from `uv.lock`, including core and `dev` dependencies. The default install resolves `torch` and its CUDA wheels from PyPI. The CUDA-specific extras are resolved separately because they select mutually exclusive package versions.
- the four upstream conversion environments from `tools/upstream_envs/aimnet2/uv.lock`, `tools/upstream_envs/mace/uv.lock`, `tools/upstream_envs/sevennet/uv.lock`, and `tools/upstream_envs/uma/uv.lock`. These are used only for checkpoint conversion and are not dependencies of the `nvalchemi-models` package.

The union contains 268 distinct third-party package/version records: 110 runtime/dev records and 158 upstream-only records. The runtime/dev records are the 109 distinct pip-licenses records of the default install, CUDA 12 and CUDA 13 environments, plus the Windows-only `colorama` record. The upstream-only records are the 157 distinct records found only in the conversion environments, plus the Windows/emscripten-only `tzdata` record. Each environment's pip-licenses output has its own count: 69 for the default install, 73 for CUDA 12, 74 for CUDA 13, 42 for AIMNet2, 49 for MACE, 57 for SevenNet and 146 for UMA. The environments share many packages, so these counts overlap and do not add up to the totals. A record with any project environment label (default, CUDA 12 or CUDA 13) is stored in the runtime/dev files, even when it also appears in an upstream environment; all environment labels remain on that record. The upstream files contain records found only in conversion environments. `colorama` 0.4.6 is locked only for Windows (`sys_platform == 'win32'`), so it is not installed in the Linux inventory environments; its record is marked "Windows only" and labelled with the default, CUDA 12, CUDA 13, MACE, SevenNet and UMA environments whose locks include it. `tzdata` 2026.3 is likewise locked only for Windows and emscripten in the MACE and SevenNet environments; its record is marked "Windows/emscripten only". First-party projects in this repository, including `nvalchemi-models` itself, are not listed.

Dependencies retain their own license terms, including vendor terms. License expressions and package metadata come from the installed locked distributions. Bundled license and notice documents are copied into the inventory with their installed paths and SHA-256 hashes. Exact-version determinations for cuequivariance distributions use the prior verified union's exact-wheel evidence; CUDA Toolkit metapackage EULAs link to the official patch-version terms. NVIDIA CUDA wheel licenses and notices are taken from their current installed distribution files. The `nvidia-ml-py` BSD text is included from the exact version's installed package description.

`uv.lock` and the `tools/upstream_envs/*/uv.lock` files are the version pin sources. A separate `version-pins.txt` is omitted so pins are not duplicated or allowed to drift from the locks.

## Attribution layers

- Architecture acknowledgments and scientific citations are in the project
  [README](../README.md#model-origins-and-acknowledgments) and
  [model-family guide](../docs/model_families.md).
- [Upstream source provenance and retained notices](Third_party_attr_source.txt)
  record all four numerical model implementations' upstream source references,
  conservatively retained licenses, and known adaptations or correspondences.
  They are maintained separately from installed dependency inventories.
- The generated runtime/dev and upstream-conversion inventories below record
  the licenses of installed distributions. A dependency record does not establish
  that its source was incorporated into a model implementation.
- Pretrained weights are obtained separately under their upstream terms.
  Converting a checkpoint does not itself change those terms.

## Source provenance and known adaptations

The AIMNet2, MACE, SevenNet and UMA numerical implementations were developed
using upstream source as references. The source inventory conservatively retains
the corresponding notices, including for potentially refactored or adapted code.
NVIDIA's original contributions remain Apache-2.0; retained upstream notices cover
applicable upstream material.

Some adaptations have source comments and scoped SPDX notices.

The shared edge-to-+Y quaternion construction in
`nvalchemi_models/nn/_o3/rotation.py` is adapted from fairchem at commit
`bb0a062a9a08d8b3ad3995aca5b9765e07804990` (tag `fairchem_core-2.22.0`),
files `src/fairchem/core/models/uma/common/quaternion/quaternion_utils.py`
and `wigner_d_hybrid.py`. Its known adaptation is recorded alongside the Meta
MIT notice. The inventory also preserves MACE, SevenNet and e3nn notices and
AIMNetCentral's general Roman Zubatyuk MIT notice. NVIDIA's confirmed AIMNet2
Warp adaptation retains its separate NVIDIA MIT notice.

## Implementation reference map

The references below cover numerical model code. They do not automatically assign
upstream authorship to checkpoint, validation, caching or orchestration code.

| Implementation area | Reference and attribution scope |
| --- | --- |
| `models/aimnet2/` | [AIMNetCentral](https://github.com/isayevlab/aimnetcentral), comparison release `aimnet` 0.2.0: source reference for the numerical implementation; the general Roman Zubatyuk MIT notice is retained in the source inventory. |
| `models/aimnet2/_warp/` | NVIDIA's MIT-licensed scalar/vector convolution implementation in AIMNetCentral 0.2.0: confirmed adapted Warp kernels and Torch/autograd integration, with the separate exact NVIDIA file-specific notice. |
| `models/mace/` | [MACE 0.3.16](https://github.com/ACEsuit/mace/tree/v0.3.16): source reference for the numerical implementation; exact MACE notice retained. Known correspondences include interaction/product blocks, tensor-product path helper, readouts and shared gating code. The upstream path helper credits NequIP. |
| `models/sevennet/` | [SevenNet 0.13.0 at 8d9905c](https://github.com/MDIL-SNU/SevenNet/tree/8d9905cc4f4b7ca93be02b37a263785add53c759): source reference for the numerical implementation; exact SevenNet notice retained. Known ordering and mixed-multiplicity polynomial correspondences have scoped comments. MACE lineage is retained specifically for the ordering class. |
| `models/uma/` | [fairchem 2.22.0](https://github.com/facebookresearch/fairchem/tree/bb0a062a9a08d8b3ad3995aca5b9765e07804990): source reference for the UMA numerical implementation; exact Meta MIT notice retained. The shared quaternion construction has a confirmed adaptation record. |
| `nn/_o3/nonlinear.py` | [e3nn 0.4.4](https://github.com/e3nn/e3nn/tree/0.4.4/e3nn/nn): known scalar-activation and variance-preserving MLP correspondence; [MACE 0.3.16 gate.py](https://github.com/ACEsuit/mace/blob/v0.3.16/mace/modules/gate.py): known normalization-cache and gated-block correspondence. Exact notices and scoped comments are retained. |
| Other shared numerical components | MACE, SevenNet, AIMNetCentral, fairchem and e3nn supply model conventions and references. Scientific data and formulas have separate citations where identified. cuEquivariance calls use an external dependency with its own inventory records. |
| Shared model/checkpoint and conversion infrastructure | Interfaces, serialization, validation and subprocess/cache orchestration are identified separately from numerical model provenance. Upstream imports in conversion workers identify external reference execution. |

## Files

| File | Purpose |
|------|---------|
| `details.json` | Runtime/dev machine-readable records and license evidence |
| `details-upstream.json` | Upstream-only machine-readable records and license evidence |
| `Third_party_attr.txt` | Runtime/dev package attribution, license, and notice text |
| `Third_party_attr_upstream.txt` | Upstream-only package attribution, license, and notice text |
| `Third_party_attr_source.txt` | Manually maintained upstream source provenance and retained license notices |
| `summary.md` | Combined package, version, environment, license, and URL table |
| `license-overrides.json` | Exact-version evidence for packages that need a metadata or source supplement, and for locked packages limited to other platforms |
| `generate_licenses.sh` | Rebuilds the inventory from `uv.lock` and `tools/upstream_envs/*/uv.lock` |

## Regenerating

Run `.licenses/generate_licenses.sh` from any directory. It creates separate temporary environments with `uv sync --locked --extra dev`, `uv sync --locked --extra dev --extra cu12` and `uv sync --locked --extra dev --extra cu13`, and one per upstream family with `uv sync --locked --project tools/upstream_envs/<family> --python 3.12`, then inventories them with `pip-licenses` 4.2.0 using `--with-system`, so locked `setuptools`, `prettytable` and `wcwidth` are not dropped as pip-licenses tooling. Packages locked only for another platform come from `platform_records` in `license-overrides.json`, and the generator stops if a listed version is missing from a labelled lock. The lock files are authoritative; update the dependencies and locks before regenerating.

To use already-created locked environments, set `REUSE_ENV=1`, `DEFAULT_ENV`, `CU12_ENV`, `CU13_ENV`, and `UPSTREAM_ENV_ROOT` (containing `aimnet2`, `mace`, `sevennet`, and `uma` environments):

```bash
REUSE_ENV=1 \
  DEFAULT_ENV=/path/to/default \
  CU12_ENV=/path/to/cu12 \
  CU13_ENV=/path/to/cu13 \
  UPSTREAM_ENV_ROOT="$PWD/.venvs/upstream" \
  .licenses/generate_licenses.sh
```

The generator stops if any package has an unresolved license or lacks license text or a cited source. It does not combine environments into one.

Dependency regeneration does not establish or replace source provenance and
does not update `Third_party_attr_source.txt`. When adapted source is added,
moved or removed, update its in-code attribution, source mapping and retained
notice together. Retain the exact copyright and license text from the relevant
upstream version, even if that project is no longer a conversion dependency.
