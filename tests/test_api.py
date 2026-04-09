"""Tests for the FastAPI /analyze endpoint with a mock probe."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import torch
from fastapi.testclient import TestClient

from src.api.server import (
    AnalyzeResponse,
    SentenceScore,
    _prob_to_label,
    _split_sentences,
    app,
    _state,
)


# ---------------------------------------------------------------------------
# Unit tests for helper functions
# ---------------------------------------------------------------------------

class TestSplitSentences:
    def test_single_sentence(self):
        assert _split_sentences("Hello world.") == ["Hello world."]

    def test_multiple_sentences(self):
        result = _split_sentences("First. Second! Third?")
        assert result == ["First.", "Second!", "Third?"]

    def test_sentence_with_abbreviation_style(self):
        result = _split_sentences("Dr. Smith went home. He was tired.")
        # Splits on ". " so "Dr." followed by space triggers a split
        assert len(result) >= 2

    def test_empty_string(self):
        assert _split_sentences("") == []

    def test_no_punctuation(self):
        assert _split_sentences("No ending punctuation") == ["No ending punctuation"]


class TestProbToLabel:
    def test_grounded(self):
        assert _prob_to_label(0.0) == "grounded"
        assert _prob_to_label(0.39) == "grounded"

    def test_uncertain(self):
        assert _prob_to_label(0.4) == "uncertain"
        assert _prob_to_label(0.69) == "uncertain"

    def test_hallucinated(self):
        assert _prob_to_label(0.7) == "hallucinated"
        assert _prob_to_label(1.0) == "hallucinated"


# ---------------------------------------------------------------------------
# Integration tests with mock probe (no real LLM)
# ---------------------------------------------------------------------------

INPUT_DIM = 8 * 512  # 8 layers * 512 hidden dim
NUM_LAYERS = 8


def _make_mock_probe(return_logit: float = 0.0) -> torch.nn.Module:
    """Create a simple probe that returns a fixed logit."""
    probe = MagicMock(spec=torch.nn.Module)
    probe.eval = MagicMock(return_value=probe)
    probe.return_value = torch.tensor([[return_logit]])
    probe.__call__ = MagicMock(return_value=torch.tensor([[return_logit]]))
    return probe


@pytest.fixture
def mock_app_state():
    """Patch _state with mock model, tokenizer, capture, and probe."""
    original_probe = _state.probe
    original_model = _state.model
    original_tokenizer = _state.tokenizer
    original_capture = _state.capture
    original_num_layers = _state.num_layers_captured

    # Set up mock probe (logit=0 -> sigmoid=0.5)
    _state.probe = _make_mock_probe(return_logit=0.0)
    _state.num_layers_captured = NUM_LAYERS
    _state.device = torch.device("cpu")

    # Mock tokenizer
    mock_tokenizer = MagicMock()
    mock_tokenizer.pad_token_id = 0
    mock_tokenizer.eos_token = "</s>"
    mock_tokenizer.apply_chat_template.return_value = "User: test"
    mock_tokenizer.__call__ = MagicMock(
        return_value={"input_ids": torch.randint(0, 100, (1, 10))}
    )
    mock_tokenizer.encode.return_value = list(range(5))
    mock_tokenizer.decode.return_value = "The answer is 42. This is certain."
    _state.tokenizer = mock_tokenizer

    # Mock model
    mock_model = MagicMock()
    mock_model.generate.return_value = torch.randint(0, 100, (1, 20))
    # Forward pass returns None (we only need hooks to capture states)
    mock_model.__call__ = MagicMock(return_value=None)
    _state.model = mock_model

    # Mock capture: return fake hidden states for each layer
    mock_capture = MagicMock()
    layer_states = {
        i: torch.randn(1, 20, 512)
        for i in range(0, NUM_LAYERS * 4, 4)
    }
    mock_capture.collect.return_value = layer_states
    mock_capture.captured_layer_indices = list(range(0, NUM_LAYERS * 4, 4))
    _state.capture = mock_capture

    yield

    _state.probe = original_probe
    _state.model = original_model
    _state.tokenizer = original_tokenizer
    _state.capture = original_capture
    _state.num_layers_captured = original_num_layers


@pytest.fixture
def client():
    """TestClient that skips the lifespan (we mock state directly)."""
    # Override lifespan to be a no-op
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def noop_lifespan(app):
        yield

    app.router.lifespan_context = noop_lifespan
    return TestClient(app)


class TestHealthEndpoint:
    def test_health_no_probe(self, client):
        _state.probe = None
        _state.model = None
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["probe_loaded"] is False

    def test_health_with_probe(self, client, mock_app_state):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["probe_loaded"] is True


class TestAnalyzeEndpoint:
    def test_returns_503_without_probe(self, client):
        _state.probe = None
        resp = client.post("/analyze", json={"question": "What is AI?"})
        assert resp.status_code == 503

    def test_successful_analysis(self, client, mock_app_state):
        resp = client.post(
            "/analyze",
            json={"question": "What is the meaning of life?", "max_new_tokens": 64},
        )
        assert resp.status_code == 200
        data = resp.json()

        assert "question" in data
        assert "response_text" in data
        assert "sentences" in data
        assert "overall_hallucination_prob" in data
        assert "latency_ms" in data
        assert isinstance(data["sentences"], list)
        assert len(data["sentences"]) > 0

        for s in data["sentences"]:
            assert "text" in s
            assert "hallucination_prob" in s
            assert "label" in s
            assert s["label"] in ("grounded", "uncertain", "hallucinated")
            assert 0 <= s["hallucination_prob"] <= 1

    def test_response_matches_schema(self, client, mock_app_state):
        resp = client.post("/analyze", json={"question": "Test?"})
        data = resp.json()
        # Validate it parses as AnalyzeResponse
        parsed = AnalyzeResponse(**data)
        assert parsed.question == "Test?"

    def test_empty_question_rejected(self, client, mock_app_state):
        resp = client.post("/analyze", json={"question": ""})
        assert resp.status_code == 422

    def test_max_tokens_bounds(self, client, mock_app_state):
        resp = client.post("/analyze", json={"question": "Hi", "max_new_tokens": 0})
        assert resp.status_code == 422

        resp = client.post("/analyze", json={"question": "Hi", "max_new_tokens": 9999})
        assert resp.status_code == 422

    def test_latency_is_positive(self, client, mock_app_state):
        resp = client.post("/analyze", json={"question": "Quick test"})
        assert resp.json()["latency_ms"] > 0
