# Prepare upstream interpreters

The projects in this directory provide isolated upstream packages for checkpoint
extraction and numerical reference calculations. Native checkpoint loading does
not require these environments. Each project has its own `pyproject.toml` and
`uv.lock`; install it explicitly before running conversion or qualification.

From the Models repository root, prepare MACE and UMA as follows:

```bash
UV_PROJECT_ENVIRONMENT="$PWD/.venvs/upstream/mace" \
  uv sync --locked --project tools/upstream_envs/mace --python 3.12
UV_PROJECT_ENVIRONMENT="$PWD/.venvs/upstream/uma" \
  uv sync --locked --project tools/upstream_envs/uma --python 3.12
```

Use the corresponding `aimnet2` or `sevennet` project for those families. Python
3.12 is supported by all four locked projects. Environments live under
`.venvs/upstream/<family>` and are local state, not tracked project files.

Pass the resulting interpreter to tools through `--upstream-python`. Commands
that accept several families use `FAMILY=PATH`, one argument per family. Tools
never create or update an interpreter automatically.

Continue with [conversion](../../docs/converting_models.md),
[release qualification](../../docs/release_operations.md), or
[capacity measurement](../../docs/benchmarks.md). Dependency isolation does not
make an untrusted upstream checkpoint safe to execute.

## Notice and Disclaimer

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or
interacts with external materials. Those retrieved materials are not
distributed with this software and are governed solely by separate terms,
conditions and licenses. You are solely responsible for finding, reviewing and
complying with all applicable terms, conditions, and licenses, and for
verifying the security, integrity and suitability of any retrieved materials
for your specific use case. This software is provided "AS IS", without warranty
of any kind. The author makes no representations or warranties regarding any
retrieved materials, and assumes no liability for any losses, damages,
liabilities or legal consequences from your use or inability to use this
software or any retrieved materials. Use this software and the retrieved
materials at your own risk.
