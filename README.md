# ALCHEMI Models

ALCHEMI Models provides reimplementations of atomistic models, with support for
checkpoint conversion, differentiable calculations and compiled execution.

Your application supplies atomic structures and neighbor lists. ALCHEMI Models
supplies the numerical model and the derivatives requested from it. The installed
package does not require the upstream model packages to load ALCHEMI Models
checkpoints.

## Model origins and acknowledgments

The current model reimplementations were developed using their upstream source
as references. We acknowledge the scientific work and implementation contributions
listed below.

| Model | Upstream reference implementation | Original model publication |
| --- | --- | --- |
| [AIMNet2](docs/model_families.md#aimnet2-citations) | [Isayev Lab — AIMNetCentral](https://github.com/isayevlab/aimnetcentral) | [Anstine, Zubatyuk, and Isayev: AIMNet2](https://doi.org/10.1039/D4SC08572H) |
| [MACE](docs/model_families.md#mace-citations) | [ACEsuit — MACE](https://github.com/ACEsuit/mace) | [Batatia et al.: Higher Order Equivariant Message Passing Neural Networks](https://arxiv.org/abs/2206.07697) |
| [PET](docs/model_families.md#pet-citations) | [metatrain — PET](https://github.com/metatensor/metatrain/tree/main/src/metatrain/pet) | [Pozdnyakov and Ceriotti: Smooth, Exact Rotational Symmetrization for Deep Learning on Point Clouds](https://arxiv.org/abs/2305.19302) |
| [SevenNet](docs/model_families.md#sevennet-citations) | [MDIL, Seoul National University — SevenNet](https://github.com/MDIL-SNU/SevenNet) | [Park et al.: Scalable Parallel Algorithm for Graph Neural Network Interatomic Potentials](https://doi.org/10.1021/acs.jctc.4c00190) |
| [UMA](docs/model_families.md#uma-citations) | [FAIR Chemistry — fairchem](https://github.com/facebookresearch/fairchem) | [Wood et al.: A Family of Universal Models for Atoms](https://arxiv.org/abs/2506.23971) |

When publishing results, please cite the original architecture and the
publications associated with the particular pretrained model used. The linked
model-family sections identify the relevant variants and references.

Third-party source attributions and license notices are provided in
[.licenses/](.licenses/). Pretrained weights retain their applicable upstream
terms, including after checkpoint conversion.

## Get started

1. [Install from a checkout](docs/installation.md) with one CUDA dependency set.
2. [Convert an upstream checkpoint](docs/converting_models.md), or
   [load an ALCHEMI Models checkpoint](docs/native_checkpoints.md).
3. [Run a model](docs/running_models.md) on a tensor batch with an explicit
   output request.

The examples use converted MACE and UMA checkpoints. Obtain their upstream
weights separately under the applicable terms, then convert them for use here.

## Work with models

| Goal | Guide |
| --- | --- |
| Convert upstream weights | [Checkpoint conversion](docs/converting_models.md) |
| Load or save an ALCHEMI Models checkpoint | [Checkpoint format](docs/native_checkpoints.md) |
| Choose a family and supply charge, spin or task inputs | [Model families](docs/model_families.md) |
| Fit parameters to energies, forces or stress | [Training](docs/training.md) |
| Add another energy term before differentiation | [Compose energies](docs/composing_energies.md) |
| Compile a complete calculation | [Compiled calculations](docs/compiled_calculations.md) |
| Choose live model state or a frozen snapshot | [Prepared execution](docs/prepared_execution.md) |
| Integrate with nvalchemi Toolkit | [Toolkit wrappers](examples/toolkit_wrappers/README.md) |
| Check tensor shapes, units and edge direction | [Units and conventions](docs/runtime_contract.md) |

The [documentation index](docs/index.md) also links to API entry points and
contributor instructions. Support depends on the model, device and requested
derivative route; CPU construction alone does not establish CPU numerical support.

## License

NVIDIA's original contributions are licensed under Apache-2.0; see
[LICENSE](LICENSE). Incorporated third-party source retains its applicable
copyright and license notices; see
[source attributions](.licenses/Third_party_attr_source.txt). The distribution
includes Apache-2.0 and MIT licensed source. Third-party dependency attributions
are listed in [.licenses/](.licenses/), and those dependencies retain their own
license terms.

`nvidia-cutlass-dsl` and the cuEquivariance ops packages installed by the
`cu12` and `cu13` extras (`cuequivariance-ops-torch-cu12` and
`cuequivariance-ops-torch-cu13`) are separate NVIDIA packages. These components
have their own respective proprietary NVIDIA license terms.

This project does not distribute model weights or checkpoints. Checkpoints that
users download from upstream sources remain under their upstream license terms.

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

## Contributions

This project is currently not accepting external contributions.
