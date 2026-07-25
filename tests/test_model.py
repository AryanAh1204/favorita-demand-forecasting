"""Unit tests for the DemandRNN model."""

from __future__ import annotations

import pytest
import torch

from src.model import DemandRNN


def _model(rnn_type: str = "lstm") -> DemandRNN:
    return DemandRNN(
        num_features=3,
        vocab_sizes={"a": 5, "b": 7},
        cat_features=["a", "b"],
        embedding_dim=4,
        hidden_size=16,
        num_layers=2,
        dropout=0.1,
        rnn_type=rnn_type,
    )


@pytest.mark.parametrize("rnn_type", ["lstm", "gru"])
def test_forward_shape_and_backward(rnn_type: str) -> None:
    model = _model(rnn_type)
    x_num = torch.randn(8, 10, 3)
    x_cat = torch.randint(0, 6, (8, 2))

    out = model(x_num, x_cat)
    assert out.shape == (8,)

    out.mean().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_unknown_category_index_is_valid() -> None:
    model = _model()
    x_num = torch.randn(2, 10, 3)
    x_cat = torch.zeros(2, 2, dtype=torch.long)  # index 0 = unknown bucket
    assert model(x_num, x_cat).shape == (2,)


def test_invalid_rnn_type_rejected() -> None:
    with pytest.raises(ValueError, match="rnn_type"):
        _model("transformer")
