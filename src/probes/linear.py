"""Linear probe: single linear layer over concatenated layer hidden states."""

from __future__ import annotations

import torch.nn as nn
from torch import Tensor


class LinearProbe(nn.Module):
    """Logistic-regression-style probe. Concatenates mean-pooled hidden states
    from all captured layers and applies a single linear projection."""

    def __init__(self, input_dim: int, **kwargs) -> None:
        super().__init__()
        self.head = nn.Linear(input_dim, 1)

    def forward(self, x: Tensor) -> Tensor:
        """Args:
            x: (batch, input_dim) — concatenated mean-pooled hidden states.
        Returns:
            (batch, 1) logits.
        """
        return self.head(x)
