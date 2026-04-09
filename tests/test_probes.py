"""Tests for probe architectures — forward pass on random tensors."""

from __future__ import annotations

import pytest
import torch

from src.probes import PROBE_REGISTRY
from src.probes.linear import LinearProbe
from src.probes.mlp import MLPProbe
from src.probes.cross_layer import CrossLayerTransformer
from src.probes.attention import AttentionProbe
from src.probes.pca_mlp import PCAMLPProbe
from src.probes.train import build_probe


# Simulate 8 captured layers with 512-dim hidden states each
NUM_LAYERS = 8
PER_LAYER_DIM = 512
INPUT_DIM = NUM_LAYERS * PER_LAYER_DIM
BATCH_SIZE = 4


@pytest.fixture
def random_input():
    return torch.randn(BATCH_SIZE, INPUT_DIM)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

class TestRegistry:
    def test_all_architectures_registered(self):
        expected = {"linear", "mlp", "cross_layer", "attention", "pca_mlp"}
        assert set(PROBE_REGISTRY.keys()) == expected

    def test_build_probe_all_architectures(self):
        config = {
            "cross_layer": {"num_heads": 4, "hidden_dim": 256, "num_transformer_layers": 2},
            "mlp": {"hidden_dim": 256, "num_layers": 2},
        }
        for arch in PROBE_REGISTRY:
            model = build_probe(arch, INPUT_DIM, NUM_LAYERS, config)
            assert isinstance(model, torch.nn.Module)


# ---------------------------------------------------------------------------
# Individual probe forward passes
# ---------------------------------------------------------------------------

class TestLinearProbe:
    def test_output_shape(self, random_input):
        model = LinearProbe(input_dim=INPUT_DIM)
        out = model(random_input)
        assert out.shape == (BATCH_SIZE, 1)

    def test_single_sample(self):
        model = LinearProbe(input_dim=INPUT_DIM)
        out = model(torch.randn(1, INPUT_DIM))
        assert out.shape == (1, 1)

    def test_parameter_count(self):
        model = LinearProbe(input_dim=INPUT_DIM)
        total = sum(p.numel() for p in model.parameters())
        assert total == INPUT_DIM + 1  # weight + bias


class TestMLPProbe:
    def test_output_shape(self, random_input):
        model = MLPProbe(input_dim=INPUT_DIM, hidden_dim=256, num_layers=2)
        out = model(random_input)
        assert out.shape == (BATCH_SIZE, 1)

    def test_single_layer(self, random_input):
        model = MLPProbe(input_dim=INPUT_DIM, hidden_dim=128, num_layers=1)
        out = model(random_input)
        assert out.shape == (BATCH_SIZE, 1)

    def test_deeper_network(self, random_input):
        model = MLPProbe(input_dim=INPUT_DIM, hidden_dim=64, num_layers=4)
        out = model(random_input)
        assert out.shape == (BATCH_SIZE, 1)


class TestCrossLayerTransformer:
    def test_output_shape(self, random_input):
        model = CrossLayerTransformer(
            input_dim=INPUT_DIM,
            num_layers_captured=NUM_LAYERS,
            num_heads=4,
            hidden_dim=256,
            num_transformer_layers=2,
        )
        out = model(random_input)
        assert out.shape == (BATCH_SIZE, 1)

    def test_different_head_counts(self, random_input):
        for heads in [1, 2, 4, 8]:
            model = CrossLayerTransformer(
                input_dim=INPUT_DIM,
                num_layers_captured=NUM_LAYERS,
                num_heads=heads,
                hidden_dim=256,
            )
            out = model(random_input)
            assert out.shape == (BATCH_SIZE, 1)

    def test_positional_embedding_shape(self):
        model = CrossLayerTransformer(
            input_dim=INPUT_DIM,
            num_layers_captured=NUM_LAYERS,
            num_heads=4,
            hidden_dim=128,
        )
        assert model.pos_embedding.shape == (1, NUM_LAYERS, 128)


class TestAttentionProbe:
    def test_output_shape(self, random_input):
        model = AttentionProbe(input_dim=INPUT_DIM, num_layers_captured=NUM_LAYERS)
        out = model(random_input)
        assert out.shape == (BATCH_SIZE, 1)

    def test_attention_weights_sum_to_one(self, random_input):
        model = AttentionProbe(input_dim=INPUT_DIM, num_layers_captured=NUM_LAYERS)
        model.eval()
        x = random_input
        batch = x.shape[0]
        per_layer_dim = x.shape[1] // NUM_LAYERS
        reshaped = x.view(batch, NUM_LAYERS, per_layer_dim)
        scores = model.attn_score(reshaped).squeeze(-1)
        weights = torch.softmax(scores, dim=-1)
        sums = weights.sum(dim=-1)
        assert torch.allclose(sums, torch.ones(batch), atol=1e-5)


class TestPCAMLPProbe:
    def test_output_shape(self, random_input):
        model = PCAMLPProbe(input_dim=INPUT_DIM, n_components=64, hidden_dim=128)
        out = model(random_input)
        assert out.shape == (BATCH_SIZE, 1)

    def test_fit_pca_changes_projection(self):
        model = PCAMLPProbe(input_dim=INPUT_DIM, n_components=32)
        w_before = model.projection.weight.clone()
        data = torch.randn(100, INPUT_DIM)
        model.fit_pca(data)
        w_after = model.projection.weight
        assert not torch.allclose(w_before, w_after)

    def test_projection_shape(self):
        model = PCAMLPProbe(input_dim=INPUT_DIM, n_components=64)
        assert model.projection.weight.shape == (64, INPUT_DIM)


# ---------------------------------------------------------------------------
# Gradient flow
# ---------------------------------------------------------------------------

class TestGradientFlow:
    @pytest.mark.parametrize("arch", list(PROBE_REGISTRY.keys()))
    def test_gradients_reach_all_params(self, arch, random_input):
        config = {
            "cross_layer": {"num_heads": 4, "hidden_dim": 256, "num_transformer_layers": 2},
            "mlp": {"hidden_dim": 256, "num_layers": 2},
        }
        model = build_probe(arch, INPUT_DIM, NUM_LAYERS, config)
        out = model(random_input)
        loss = out.sum()
        loss.backward()
        for name, param in model.named_parameters():
            assert param.grad is not None, f"No gradient for {name} in {arch}"
