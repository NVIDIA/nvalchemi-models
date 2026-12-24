"""The charge / spin scratch of the fused embedding: each row of ``fused_embedding_cs32`` starts on a 16-byte boundary (CPU)."""

import pytest

torch = pytest.importorskip("torch")

from nvalchemi_models.models.chi._backends.cute.embedding import fused  # noqa: E402


@pytest.mark.parametrize("samples", [1, 2, 3, 4, 5, 7, 8, 129])
def test_the_spin_row_of_the_scratch_is_16_byte_aligned(samples):
    row = fused._cs_row(samples)
    assert row >= samples and row % 4 == 0 and row - samples < 4
    buf = torch.zeros(2, row, dtype=torch.float32)  # a 16-byte aligned base, like an arena slice
    assert buf[0, :samples].data_ptr() % 16 == 0 and buf[1, :samples].data_ptr() % 16 == 0


def test_the_layout_reserves_the_padded_rows():
    f = {
        "rows": 128,
        "d": 64,
        "samples": 1,
        "precision_is_high_precision": False,
        "want_saved": True,
    }
    assert fused.fwd_layout(f)["fused_embedding_cs32"] == 2 * 4 * 4
