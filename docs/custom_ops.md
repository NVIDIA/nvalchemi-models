# Add a differentiable custom operator

A custom kernel needs a tensor contract that PyTorch can trace and differentiate. Register its forward operation, a fake implementation describing its output metadata, and an autograd formula. A force loss differentiates through that formula again to reach model parameters, so the backward calculation must itself preserve the required gradients.

This complete CPU example uses a quadratic energy to make that requirement observable. The Python forward stands in for an external kernel. Its contract is float32 positions `[N,3]` and a scalar float32 `spring` on the same device. Positions are in Angstrom, `spring` is in eV/Angstrom², and the output contains one energy in eV per atom. The formula does not support arbitrary broadcasting.

```python
import torch
from torch import Tensor


@torch.library.custom_op("models_example::quadratic", mutates_args=())
def quadratic(positions: Tensor, spring: Tensor) -> Tensor:
    return 0.5 * spring * positions.square().sum(dim=-1)


@quadratic.register_fake
def quadratic_fake(positions: Tensor, spring: Tensor) -> Tensor:
    return positions.new_empty(positions.shape[:-1])


def setup_context(ctx, inputs, output):
    positions, spring = inputs
    ctx.save_for_backward(positions, spring)


def backward(ctx, grad_energy):
    positions, spring = ctx.saved_tensors
    grad_positions = grad_energy.unsqueeze(-1) * spring * positions
    grad_spring = (0.5 * grad_energy * positions.square().sum(dim=-1)).sum()
    return grad_positions, grad_spring


quadratic.register_autograd(backward, setup_context=setup_context)

positions = torch.tensor(
    [[0.2, 0.1, 0.0], [0.8, -0.1, 0.0], [0.0, 0.5, 0.0]],
    dtype=torch.float32,
    requires_grad=True,
)
spring = torch.nn.Parameter(torch.tensor(1.3))
batch_idx = torch.tensor([0, 0, 1], dtype=torch.int32)

atomic_energy = quadratic(positions, spring)
energy = atomic_energy.new_zeros((2,)).index_add(0, batch_idx, atomic_energy)[:, None]
assert energy.shape == (2, 1)
forces = -torch.autograd.grad(energy.sum(), positions, create_graph=True)[0]
target_forces = torch.tensor(
    [[-0.3, -0.2, 0.0], [-1.0, 0.2, 0.0], [0.0, -0.7, 0.0]],
    dtype=torch.float32,
)
force_loss = (forces - target_forces).square().mean()
force_loss.backward()
expected = 2 * (
    spring.detach() * positions.detach().square() + target_forces * positions.detach()
).mean()
torch.testing.assert_close(spring.grad, expected)

# Check registration behavior separately from the mathematical assertion above.
torch.library.opcheck(quadratic, (positions.detach().requires_grad_(), spring))
compiled_energy = torch.compile(quadratic, backend="aot_eager", fullgraph=True)
torch.testing.assert_close(
    compiled_energy(positions.detach(), spring.detach()),
    quadratic(positions.detach(), spring.detach()),
)
```

The analytic assertion checks the mixed parameter/position derivative used by this force loss. The fake implementation supports tracing without evaluating tensor values. It supplies no numerical derivative. `opcheck` checks operator registrations; it does not establish that the chosen physical formula is correct.

For a real kernel, preserve the same shape, dtype, device, aliasing and mutation behavior in every implementation. Express the backward through differentiable PyTorch operations, or register any kernel used by the backward with its own required differentiation support. Here the force loss reaches `spring` through the `grad_positions` expression. Detaching its connection to `spring` would break that mixed derivative even if an energy-only parameter-gradient check still passed.

Integrate the resulting per-atom energies into a model or a [complete calculation](compiled_calculations.md). Reduce them per system before combining them with `[B,1]` model energies. Declare and test only the derivative routes the implementation supports. This example establishes one mixed derivative; it does not add a Hessian or Hessian-vector-product API to Models, or qualify every compiler/backend combination.

See PyTorch's [operator registration reference](https://docs.pytorch.org/docs/stable/library.html) and [training registration guide](https://docs.pytorch.org/tutorials/advanced/python_custom_ops_registrations.html) for the registration APIs.
