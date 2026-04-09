"""Probe architectures for hallucination detection from hidden states."""

from src.probes.attention import AttentionProbe
from src.probes.cross_layer import CrossLayerTransformer
from src.probes.linear import LinearProbe
from src.probes.mlp import MLPProbe
from src.probes.pca_mlp import PCAMLPProbe

PROBE_REGISTRY: dict[str, type] = {
    "linear": LinearProbe,
    "mlp": MLPProbe,
    "cross_layer": CrossLayerTransformer,
    "attention": AttentionProbe,
    "pca_mlp": PCAMLPProbe,
}

__all__ = [
    "LinearProbe",
    "MLPProbe",
    "CrossLayerTransformer",
    "AttentionProbe",
    "PCAMLPProbe",
    "PROBE_REGISTRY",
]
