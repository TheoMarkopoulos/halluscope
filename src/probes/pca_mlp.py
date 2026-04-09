"""PCA+MLP probe: PCA dimensionality reduction followed by an MLP classifier."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class PCAMLPProbe(nn.Module):
    """Applies a learned linear projection (acting as a differentiable PCA-like
    bottleneck) to reduce the concatenated hidden states, then classifies
    with a small MLP.

    The projection is initialized via truncated SVD at training time if
    fit_pca() is called; otherwise trains end-to-end from random init.
    """

    def __init__(
        self,
        input_dim: int,
        n_components: int = 64,
        hidden_dim: int = 128,
        **kwargs,
    ) -> None:
        super().__init__()
        self.n_components = n_components
        self.projection = nn.Linear(input_dim, n_components, bias=False)
        self.classifier = nn.Sequential(
            nn.Linear(n_components, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
        )

    @torch.no_grad()
    def fit_pca(self, data: Tensor) -> None:
        """Initialize the projection layer from the top-k singular vectors of data.

        Args:
            data: (N, input_dim) — training feature matrix (a subset is fine).
        """
        centered = data - data.mean(dim=0, keepdim=True)
        u, s, vh = torch.linalg.svd(centered, full_matrices=False)
        # vh rows are the right singular vectors; take top n_components
        self.projection.weight.copy_(vh[: self.n_components])

    def forward(self, x: Tensor) -> Tensor:
        """Args:
            x: (batch, input_dim) — concatenated mean-pooled hidden states.
        Returns:
            (batch, 1) logits.
        """
        z = self.projection(x)  # (batch, n_components)
        return self.classifier(z)
