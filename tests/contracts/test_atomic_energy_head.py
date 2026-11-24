# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Observable contracts for shared atomic-energy calibration."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.nn._energy import AtomicEnergyHead


@pytest.mark.parametrize(
    ("layout", "values", "task_index", "expected"),
    (
        ("scalar", 2.0, None, torch.tensor([2.0, 4.0, 6.0], dtype=torch.float64)),
        (
            "atomic_number",
            (2.0, 3.0),
            None,
            torch.tensor([2.0, 6.0, 6.0], dtype=torch.float64),
        ),
        (
            "task",
            (2.0, 3.0),
            torch.tensor(1, dtype=torch.int32),
            torch.tensor([3.0, 6.0, 9.0], dtype=torch.float64),
        ),
        (
            "task_atomic_number",
            ((2.0, 3.0), (4.0, 5.0)),
            torch.tensor(1, dtype=torch.int32),
            torch.tensor([4.0, 10.0, 12.0], dtype=torch.float64),
        ),
    ),
)
def test_scale_layouts_select_the_expected_atomic_calibration(
    layout: str,
    values: object,
    task_index: torch.Tensor | None,
    expected: torch.Tensor,
) -> None:
    head = AtomicEnergyHead(atomic_numbers=(1, 8), num_tasks=2, scale=values, scale_layout=layout)
    atomic_numbers = torch.tensor([1, 8, 1], dtype=torch.int32)
    neural_atomic_energy = torch.tensor([1.0, 2.0, 3.0])
    batch = torch.tensor([0, 1, 1], dtype=torch.int32)

    atomic_energies, total_energy = head.atomic_and_total_energy(
        neural_atomic_energy, atomic_numbers, batch, 2, task_index=task_index
    )

    torch.testing.assert_close(atomic_energies, expected)
    torch.testing.assert_close(total_energy, torch.tensor([expected[0], expected[1:].sum()]))


def test_bias_reference_and_offset_keep_the_documented_precision_lanes() -> None:
    head = AtomicEnergyHead(
        atomic_numbers=(1, 8),
        num_tasks=2,
        scale=((2.0, 3.0), (4.0, 5.0)),
        scale_layout="task_atomic_number",
        bias=((0.5, 1.0), (1.5, 2.0)),
        bias_layout="task_atomic_number",
        reference=((10.0, 20.0), (30.0, 40.0)),
        reference_layout="task_atomic_number",
    ).to(dtype=torch.float64)
    atomic_numbers = torch.tensor([1, 8, 1], dtype=torch.int32)
    neural_atomic_energy = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    offset = torch.tensor([0.25, 0.5, 0.75], dtype=torch.float32)
    batch = torch.tensor([0, 1, 1], dtype=torch.int32)

    atomic_energies, total_energy = head.atomic_and_total_energy(
        neural_atomic_energy,
        atomic_numbers,
        batch,
        2,
        task_index=torch.tensor(1, dtype=torch.int32),
        batch_ptr=torch.tensor([0, 1, 3], dtype=torch.int32),
        atomic_energy_offset=offset,
    )

    assert head.scale.dtype == head.bias.dtype == torch.float32
    assert head.reference is not None and head.reference.dtype == torch.float64
    expected = torch.tensor([35.75, 52.5, 44.25], dtype=torch.float64)
    torch.testing.assert_close(atomic_energies, expected)
    torch.testing.assert_close(total_energy, torch.tensor([35.75, 96.75], dtype=torch.float64))


@pytest.mark.parametrize(
    ("layout", "values", "task_index", "expected"),
    (
        ("scalar", 0.5, None, torch.tensor([2.0, 3.0, 4.0], dtype=torch.float64)),
        (
            "atomic_number",
            (0.5, 1.0),
            None,
            torch.tensor([2.0, 4.0, 4.0], dtype=torch.float64),
        ),
        (
            "task",
            (0.5, 1.0),
            torch.tensor(1, dtype=torch.int32),
            torch.tensor([3.0, 4.0, 5.0], dtype=torch.float64),
        ),
        (
            "task_atomic_number",
            ((0.5, 1.0), (1.5, 2.0)),
            torch.tensor(1, dtype=torch.int32),
            torch.tensor([4.0, 6.0, 6.0], dtype=torch.float64),
        ),
    ),
)
def test_bias_and_reference_support_every_layout(
    layout: str,
    values: object,
    task_index: torch.Tensor | None,
    expected: torch.Tensor,
) -> None:
    head = AtomicEnergyHead(
        atomic_numbers=(1, 8),
        num_tasks=2,
        bias=values,
        bias_layout=layout,
        reference=values,
        reference_layout=layout,
    )
    atomic_energies, _ = head.atomic_and_total_energy(
        torch.tensor([1.0, 2.0, 3.0]),
        torch.tensor([1, 8, 1], dtype=torch.int32),
        torch.zeros(3, dtype=torch.int32),
        1,
        task_index=task_index,
    )

    torch.testing.assert_close(atomic_energies, expected)


def test_float32_offset_fuses_before_the_float64_reduction() -> None:
    head = AtomicEnergyHead(atomic_numbers=(1,))
    atomic_energies, total_energy = head.atomic_and_total_energy(
        torch.tensor([1.0e8], dtype=torch.float32),
        torch.tensor([1], dtype=torch.int32),
        torch.zeros(1, dtype=torch.int32),
        1,
        atomic_energy_offset=torch.tensor([1.0], dtype=torch.float32),
    )

    assert atomic_energies.dtype == total_energy.dtype == torch.float64
    expected = torch.tensor([1.0e8], dtype=torch.float64)
    torch.testing.assert_close(atomic_energies, expected, rtol=0.0, atol=0.0)
    torch.testing.assert_close(total_energy, expected, rtol=0.0, atol=0.0)
    rounded_after_cast = torch.tensor([1.0e8 + 1.0], dtype=torch.float64)
    assert not torch.equal(atomic_energies, rounded_after_cast)


def test_float64_neural_energy_is_not_downcast() -> None:
    head = AtomicEnergyHead(atomic_numbers=(1,))
    value = torch.tensor([1.0 + 2.0**-40], dtype=torch.float64)
    atomic_energies, total_energy = head.atomic_and_total_energy(
        value,
        torch.tensor([1], dtype=torch.int32),
        torch.zeros(1, dtype=torch.int32),
        1,
    )

    torch.testing.assert_close(atomic_energies, value, rtol=0.0, atol=0.0)
    torch.testing.assert_close(total_energy, value, rtol=0.0, atol=0.0)
    assert not torch.equal(atomic_energies, torch.tensor([1.0], dtype=torch.float64))


@pytest.mark.parametrize(
    ("invalid_input", "message"),
    (
        ("energy_shape", "neural_atomic_energy must have shape"),
        ("energy_dtype", "neural_atomic_energy must be floating point"),
        ("atomic_numbers_dtype", "atomic_numbers must have shape"),
        ("offset_dtype", "atomic_energy_offset must match"),
    ),
    ids=("energy_shape", "energy_dtype", "atomic_numbers_dtype", "offset_dtype"),
)
def test_atomic_energy_head_rejects_malformed_inputs(invalid_input: str, message: str) -> None:
    head = AtomicEnergyHead(atomic_numbers=(1,))
    neural_energy = torch.tensor([1.0])
    atomic_numbers = torch.tensor([1], dtype=torch.int32)
    offset = torch.tensor([0.5])
    if invalid_input == "energy_shape":
        neural_energy = neural_energy.reshape(1, 1)
    elif invalid_input == "energy_dtype":
        neural_energy = neural_energy.to(torch.int32)
    elif invalid_input == "atomic_numbers_dtype":
        atomic_numbers = atomic_numbers.to(torch.int64)
    elif invalid_input == "offset_dtype":
        offset = offset.to(torch.float64)

    with pytest.raises(ValueError, match=message):
        head.atomic_and_total_energy(
            neural_energy,
            atomic_numbers,
            torch.zeros(1, dtype=torch.int32),
            1,
            atomic_energy_offset=offset,
        )


def test_atomic_energy_head_rejects_offset_on_a_different_device() -> None:
    head = AtomicEnergyHead(atomic_numbers=(1,))
    with pytest.raises(ValueError, match="atomic_energy_offset must match"):
        head.atomic_and_total_energy(
            torch.tensor([1.0]),
            torch.tensor([1], dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
            1,
            atomic_energy_offset=torch.empty(1, dtype=torch.float32, device="meta"),
        )


@pytest.mark.cuda
def test_atomic_energy_head_cuda_autocast_preserves_float64_energy() -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    head = AtomicEnergyHead(atomic_numbers=(1,)).to(device)
    value = torch.tensor([1.0 + 2.0**-40], dtype=torch.float64, device=device)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        atomic_energies, total_energy = head.atomic_and_total_energy(
            value,
            torch.tensor([1], dtype=torch.int32, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
            1,
        )

    expected = torch.tensor([1.0 + 2.0**-40], dtype=torch.float64, device=device)
    torch.testing.assert_close(atomic_energies, expected, rtol=0.0, atol=0.0)
    torch.testing.assert_close(total_energy, expected, rtol=0.0, atol=0.0)


def test_graph_offset_is_distributed_in_atomic_decomposition_and_added_to_totals() -> None:
    head = AtomicEnergyHead(
        atomic_numbers=(1,),
        num_tasks=2,
        graph_offset=(0.5, 1.25),
        graph_offset_layout="task",
    )
    atomic_energies, total_energy = head.atomic_and_total_energy(
        torch.zeros(4),
        torch.ones(4, dtype=torch.int32),
        torch.tensor([0, 1, 1, 1], dtype=torch.int32),
        2,
        task_index=torch.tensor(1, dtype=torch.int32),
        batch_ptr=torch.tensor([0, 1, 4], dtype=torch.int32),
    )

    expected_atomic = torch.tensor([1.25, 1.25 / 3, 1.25 / 3, 1.25 / 3], dtype=torch.float64)
    torch.testing.assert_close(atomic_energies, expected_atomic)
    torch.testing.assert_close(total_energy, torch.tensor([1.25, 1.25], dtype=torch.float64))
    torch.testing.assert_close(
        torch.stack((atomic_energies[:1].sum(), atomic_energies[1:].sum())), total_energy
    )
    torch.testing.assert_close(
        head.total_energy(
            torch.zeros(4),
            torch.ones(4, dtype=torch.int32),
            torch.tensor([0, 1, 1, 1], dtype=torch.int32),
            2,
            task_index=torch.tensor(1, dtype=torch.int32),
        ),
        total_energy,
    )


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
def test_graph_offset_is_added_after_pooling_calibrated_atomic_energies(
    dtype: torch.dtype,
) -> None:
    head = AtomicEnergyHead(atomic_numbers=(1,), graph_offset=2.5)
    neural_atomic_energy = torch.tensor([1.0e20, -1.0e20], dtype=dtype)
    atomic_numbers = torch.ones(2, dtype=torch.int32)
    batch = torch.zeros(2, dtype=torch.int32)

    _, total_energy = head.atomic_and_total_energy(
        neural_atomic_energy,
        atomic_numbers,
        batch,
        1,
        batch_ptr=torch.tensor([0, 2], dtype=torch.int32),
    )

    torch.testing.assert_close(total_energy, torch.tensor([2.5], dtype=torch.float64))
    torch.testing.assert_close(
        head.total_energy(neural_atomic_energy, atomic_numbers, batch, 1),
        torch.tensor([2.5], dtype=torch.float64),
    )


def test_graph_offset_applies_to_empty_graph_slots() -> None:
    head = AtomicEnergyHead(atomic_numbers=(1,), graph_offset=2.5)

    atomic_energies, total_energy = head.atomic_and_total_energy(
        torch.zeros(1),
        torch.ones(1, dtype=torch.int32),
        torch.ones(1, dtype=torch.int32),
        2,
        batch_ptr=torch.tensor([0, 0, 1], dtype=torch.int32),
    )

    torch.testing.assert_close(atomic_energies, torch.tensor([2.5], dtype=torch.float64))
    torch.testing.assert_close(total_energy, torch.tensor([2.5, 2.5], dtype=torch.float64))
    torch.testing.assert_close(
        head.total_energy(
            torch.zeros(1),
            torch.ones(1, dtype=torch.int32),
            torch.ones(1, dtype=torch.int32),
            2,
        ),
        total_energy,
    )


def test_graph_offset_uses_batch_ptr_for_contiguous_atoms_and_empty_slots() -> None:
    head = AtomicEnergyHead(atomic_numbers=(1,), graph_offset=3.0)
    atomic, totals = head.atomic_and_total_energy(
        torch.zeros(4),
        torch.ones(4, dtype=torch.int32),
        torch.tensor([0, 0, 2, 2], dtype=torch.int32),
        3,
        batch_ptr=torch.tensor([0, 2, 2, 4], dtype=torch.int32),
    )

    torch.testing.assert_close(atomic, torch.tensor([1.5, 1.5, 1.5, 1.5], dtype=torch.float64))
    torch.testing.assert_close(totals, torch.tensor([3.0, 3.0, 3.0], dtype=torch.float64))


@pytest.mark.parametrize("supply_batch_ptr", (True, False))
@pytest.mark.parametrize("supply_num_systems", (True, False))
def test_batch_ptr_and_num_systems_are_optional_and_give_identical_energies(
    supply_batch_ptr: bool, supply_num_systems: bool
) -> None:
    head = AtomicEnergyHead(
        atomic_numbers=(1, 8),
        num_tasks=2,
        scale=((2.0, 3.0), (4.0, 5.0)),
        scale_layout="task_atomic_number",
        graph_offset=(0.5, 1.25),
        graph_offset_layout="task",
    )
    neural = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    atomic_numbers = torch.tensor([1, 8, 1, 1, 8], dtype=torch.int32)
    batch = torch.tensor([0, 0, 2, 2, 2], dtype=torch.int32)
    full_ptr = torch.tensor([0, 2, 2, 5], dtype=torch.int32)
    task_index = torch.tensor(1, dtype=torch.int32)
    optional = {"batch_ptr": full_ptr} if supply_batch_ptr else {}
    num_systems = 3 if supply_num_systems else None

    expected = head.atomic_and_total_energy(
        neural, atomic_numbers, batch, 3, batch_ptr=full_ptr, task_index=task_index
    )
    observed = head.atomic_and_total_energy(
        neural, atomic_numbers, batch, num_systems, task_index=task_index, **optional
    )
    assert torch.equal(observed[0], expected[0])
    assert torch.equal(observed[1], expected[1])
    assert observed[1].shape == (3,)

    assert torch.equal(
        head.total_energy(
            neural, atomic_numbers, batch, num_systems, task_index=task_index, **optional
        ),
        head.total_energy(
            neural, atomic_numbers, batch, 3, batch_ptr=full_ptr, task_index=task_index
        ),
    )


@pytest.mark.compile
@pytest.mark.parametrize("device_name", ("cpu", pytest.param("cuda", marks=pytest.mark.cuda)))
def test_compiled_single_graph_atomic_decomposition_values_and_gradients(device_name: str) -> None:
    device = torch.device(device_name)
    head = AtomicEnergyHead(
        atomic_numbers=(1, 8),
        scale=(1.5, 2.0),
        scale_layout="atomic_number",
        train_scale=True,
        bias=(0.25, -0.5),
        bias_layout="atomic_number",
        reference=(0.125, -0.25),
        reference_layout="atomic_number",
        graph_offset=0.75,
    ).to(device)
    neural_atomic_energy = torch.tensor(
        [1.5, -2.0, 0.25], dtype=torch.float32, device=device, requires_grad=True
    )
    atomic_numbers = torch.tensor([8, 1, 8], dtype=torch.int32, device=device)
    batch = torch.zeros(3, dtype=torch.int32, device=device)
    batch_ptr = torch.tensor([0, 3], dtype=torch.int32, device=device)
    atomic_energy_offset = torch.tensor([0.5, 0.0, -0.25], dtype=torch.float32, device=device)
    compiled = torch.compile(head.atomic_and_total_energy, fullgraph=True)

    observed_atomic, observed_total = compiled(
        neural_atomic_energy,
        atomic_numbers,
        batch,
        1,
        batch_ptr=batch_ptr,
        atomic_energy_offset=atomic_energy_offset,
    )

    atomic_index = atomic_numbers.to(torch.int64)
    neural_dtype_energy = (
        head.scale.index_select(0, atomic_index).to(neural_atomic_energy.dtype)
        * neural_atomic_energy
        + head.bias.index_select(0, atomic_index).to(neural_atomic_energy.dtype)
        + atomic_energy_offset
    )
    calibrated = neural_dtype_energy.to(torch.float64) + head.reference.index_select(
        0, atomic_index
    )
    expected_atomic = calibrated + head.graph_offset / (batch_ptr[1] - batch_ptr[0]).to(
        torch.float64
    )
    expected_total = calibrated.sum().reshape(1) + head.graph_offset.reshape(1)
    torch.testing.assert_close(observed_atomic, expected_atomic)
    torch.testing.assert_close(observed_total, expected_total)

    probe = torch.tensor([0.25, -0.5, 1.25], dtype=torch.float64, device=device)
    observed_loss = (observed_atomic * probe).sum() + 0.375 * observed_total.sum()
    expected_loss = (expected_atomic * probe).sum() + 0.375 * expected_total.sum()
    observed_gradients = torch.autograd.grad(
        observed_loss, (neural_atomic_energy, head.scale, head.bias), retain_graph=True
    )
    expected_gradients = torch.autograd.grad(
        expected_loss, (neural_atomic_energy, head.scale, head.bias)
    )
    for observed_gradient, expected_gradient in zip(
        observed_gradients, expected_gradients, strict=True
    ):
        torch.testing.assert_close(observed_gradient, expected_gradient)


def test_graph_offset_rejects_elementwise_layouts() -> None:
    with pytest.raises(ValueError, match="graph_offset_layout"):
        AtomicEnergyHead(
            atomic_numbers=(1, 8), graph_offset=(0.1, 0.2), graph_offset_layout="atomic_number"
        )


def test_dtype_conversion_preserves_energy_table_values_identity_and_gradients() -> None:
    head = AtomicEnergyHead(
        atomic_numbers=(1, 8),
        scale=1.234567,
        train_scale=True,
        bias=0.345678,
        reference=(0.12345678901234567, 0.9876543210987654),
        reference_layout="atomic_number",
        graph_offset=0.3141592653589793,
    )
    scale = head.scale
    bias = head.bias
    expected_scale = scale.detach().clone()
    expected_bias = bias.detach().clone()
    expected_reference = head.reference.detach().clone()
    expected_graph_offset = head.graph_offset.detach().clone()
    scale.grad = torch.tensor(0.125)
    bias.grad = torch.tensor(-0.25)

    head.half()
    head.float()

    assert head.scale is scale and head.bias is bias
    assert head.scale.dtype == head.bias.dtype == torch.float32
    assert head.reference is not None and head.reference.dtype == torch.float64
    assert head.graph_offset is not None and head.graph_offset.dtype == torch.float64
    torch.testing.assert_close(head.scale, expected_scale, rtol=0, atol=0)
    torch.testing.assert_close(head.bias, expected_bias, rtol=0, atol=0)
    torch.testing.assert_close(head.reference, expected_reference, rtol=0, atol=0)
    torch.testing.assert_close(head.graph_offset, expected_graph_offset, rtol=0, atol=0)
    torch.testing.assert_close(head.scale.grad, torch.tensor(0.125))
    torch.testing.assert_close(head.bias.grad, torch.tensor(-0.25))

    (head.scale.sum() + head.bias.sum()).backward()
    assert head.scale.grad is not None and head.scale.grad.dtype == torch.float32
    assert head.bias.grad is not None and head.bias.grad.dtype == torch.float32

    if torch.cuda.is_available():
        head.cuda()
        assert head.scale is scale and head.bias is bias
        assert head.reference is not None and head.reference.device.type == "cuda"
        assert head.graph_offset is not None and head.graph_offset.device.type == "cuda"
        torch.testing.assert_close(head.reference.cpu(), expected_reference, rtol=0, atol=0)
        torch.testing.assert_close(head.graph_offset.cpu(), expected_graph_offset, rtol=0, atol=0)


def test_total_only_scalar_path_and_missing_task_are_validated() -> None:
    head = AtomicEnergyHead(atomic_numbers=(1,), scale=2.0)
    atomic_numbers = torch.tensor([1, 1], dtype=torch.int32)
    neural_atomic_energy = torch.tensor([1.0, 2.0])
    batch = torch.zeros(2, dtype=torch.int32)

    torch.testing.assert_close(
        head.total_energy(neural_atomic_energy, atomic_numbers, batch, 1),
        torch.tensor([6.0], dtype=torch.float64),
    )
    task_head = AtomicEnergyHead(
        atomic_numbers=(1,), num_tasks=2, scale=(1.0, 2.0), scale_layout="task"
    )
    with pytest.raises(ValueError, match="task_index"):
        task_head.total_energy(neural_atomic_energy, atomic_numbers, batch, 1)
