"""MLP probe: multi-layer perceptron over concatenated hidden states."""

from __future__ import annotations

import torch.nn as nn
from torch import Tensor


class MLPProbe(nn.Module):
    """Feed-forward probe with configurable depth and width."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
        **kwargs,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_features = input_dim
        for _ in range(num_layers):
            layers.extend([
                nn.Linear(in_features, hidden_dim),
                nn.GELU(),
                nn.Dropout(0.1),
            ])
            in_features = hidden_dim
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        """Args:
            x: (batch, input_dim) — concatenated mean-pooled hidden states.
        Returns:
            (batch, 1) logits.
        """
        return self.net(x)
