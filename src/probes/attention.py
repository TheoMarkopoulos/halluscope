"""Attention probe: learned attention over layer representations."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class AttentionProbe(nn.Module):
    """Learns a scalar attention weight per captured layer, then uses the
    weighted sum of layer hidden states for classification."""

    def __init__(self, input_dim: int, num_layers_captured: int = 1, **kwargs) -> None:
        super().__init__()
        self.num_layers_captured = num_layers_captured
        per_layer_dim = input_dim // num_layers_captured

        # Attention scoring: each layer's vector -> scalar score
        self.attn_score = nn.Sequential(
            nn.Linear(per_layer_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        self.head = nn.Linear(per_layer_dim, 1)

    def forward(self, x: Tensor) -> Tensor:
        """Args:
            x: (batch, input_dim) — concatenated mean-pooled hidden states.
        Returns:
            (batch, 1) logits.
        """
        batch_size = x.shape[0]
        per_layer_dim = x.shape[1] // self.num_layers_captured
        x = x.view(batch_size, self.num_layers_captured, per_layer_dim)

        scores = self.attn_score(x).squeeze(-1)  # (batch, num_layers)
        weights = F.softmax(scores, dim=-1).unsqueeze(-1)  # (batch, num_layers, 1)

        pooled = (x * weights).sum(dim=1)  # (batch, per_layer_dim)
        return self.head(pooled)
