"""Demand forecasting network: recurrent encoder + categorical embeddings.

The numeric feature sequence (lags, rolling stats, calendar, oil,
transactions, flags) runs through an LSTM (or GRU — config `model.rnn_type`);
the last hidden state is concatenated with embeddings of the series' static
categoricals (store, item, family, store type, cluster) and mapped to a
single log1p-sales prediction by a small MLP head.

Embedding index 0 is reserved for values unseen during training, so the
model degrades gracefully on unknown stores/items at inference time.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

_RNN_TYPES = {"lstm": nn.LSTM, "gru": nn.GRU}


class DemandRNN(nn.Module):
    """LSTM/GRU over numeric windows plus static categorical embeddings."""

    def __init__(
        self,
        num_features: int,
        vocab_sizes: dict[str, int],
        cat_features: list[str],
        embedding_dim: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        rnn_type: str = "lstm",
    ) -> None:
        super().__init__()
        if rnn_type not in _RNN_TYPES:
            raise ValueError(f"rnn_type must be one of {sorted(_RNN_TYPES)}, got {rnn_type!r}")
        self.cat_features = list(cat_features)
        # +1: index 0 is the unknown-value bucket
        self.embeddings = nn.ModuleList(
            [nn.Embedding(vocab_sizes[c] + 1, embedding_dim) for c in self.cat_features]
        )
        self.rnn = _RNN_TYPES[rnn_type](
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        head_in = hidden_size + embedding_dim * len(self.cat_features)
        self.head = nn.Sequential(
            nn.Linear(head_in, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        """x_num: [B, L, F] float, x_cat: [B, C] long -> [B] log1p prediction."""
        out, _ = self.rnn(x_num)
        last = out[:, -1]
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        return self.head(torch.cat([last, *embs], dim=1)).squeeze(-1)


def build_model(config: dict[str, Any], artifacts: dict[str, Any]) -> DemandRNN:
    """Construct a DemandRNN from config hyperparameters + data artifacts."""
    mcfg = config["model"]
    return DemandRNN(
        num_features=len(artifacts["num_features"]),
        vocab_sizes=artifacts["vocab_sizes"],
        cat_features=artifacts["cat_features"],
        embedding_dim=int(mcfg["embedding_dim"]),
        hidden_size=int(mcfg["hidden_size"]),
        num_layers=int(mcfg["num_layers"]),
        dropout=float(mcfg["dropout"]),
        rnn_type=str(mcfg.get("rnn_type", "lstm")),
    )
