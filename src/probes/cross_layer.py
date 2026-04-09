"""CrossLayerTransformer: multi-head self-attention across layer representations."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class CrossLayerTransformer(nn.Module):
    """Treats each captured layer's mean-pooled hidden state as a token in a
    sequence and applies transformer encoder layers to model inter-layer
    dynamics for hallucination detection.

    Input shape: (batch, num_layers, hidden_dim_per_layer)
    """

    def __init__(
        self,
        input_dim: int,
        num_layers_captured: int,
        num_heads: int = 4,
        hidden_dim: int = 256,
        num_transformer_layers: int = 2,
        **kwargs,
    ) -> None:
        super().__init__()
        self.num_layers_captured = num_layers_captured

        # Project each layer's hidden state to the transformer's hidden_dim
        self.input_proj = nn.Linear(input_dim // num_layers_captured, hidden_dim)

        # Learnable positional embeddings for layer positions
        self.pos_embedding = nn.Parameter(torch.randn(1, num_layers_captured, hidden_dim) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_transformer_layers)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: Tensor) -> Tensor:
        """Args:
            x: (batch, input_dim) — concatenated mean-pooled hidden states.
               Reshaped internally to (batch, num_layers, per_layer_dim).
        Returns:
            (batch, 1) logits.
        """
        batch_size = x.shape[0]
        per_layer_dim = x.shape[1] // self.num_layers_captured
        x = x.view(batch_size, self.num_layers_captured, per_layer_dim)

        x = self.input_proj(x)  # (batch, num_layers, hidden_dim)
        x = x + self.pos_embedding

        x = self.encoder(x)  # (batch, num_layers, hidden_dim)

        # Mean-pool across layer tokens
        x = x.mean(dim=1)  # (batch, hidden_dim)
        return self.head(x)
