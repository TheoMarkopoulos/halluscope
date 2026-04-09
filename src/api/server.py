"""FastAPI server for real-time hallucination detection.

POST /analyze — accepts a question, runs the target LLM, extracts hidden states,
scores each sentence with the best probe, and returns per-sentence hallucination
probabilities.

Usage:
    uvicorn src.api.server:app --host 0.0.0.0 --port 8000
    # or:
    python -m src.api.server --config configs/default.yaml
"""

from __future__ import annotations

import logging
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path

import torch
import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from torch import Tensor
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.extraction.align import extract_answer_hidden_states, mean_pool_answer
from src.extraction.hooks import HiddenStateCapture
from src.probes.train import build_probe

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------


class AnalyzeRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4096)
    max_new_tokens: int = Field(default=256, ge=1, le=1024)


class SentenceScore(BaseModel):
    text: str
    hallucination_prob: float
    label: str  # "grounded", "uncertain", "hallucinated"


class AnalyzeResponse(BaseModel):
    question: str
    response_text: str
    sentences: list[SentenceScore]
    overall_hallucination_prob: float
    latency_ms: float


# ---------------------------------------------------------------------------
# Global state populated at startup
# ---------------------------------------------------------------------------


class _AppState:
    model: AutoModelForCausalLM | None = None
    tokenizer: AutoTokenizer | None = None
    capture: HiddenStateCapture | None = None
    probe: torch.nn.Module | None = None
    num_layers_captured: int = 0
    device: torch.device = torch.device("cpu")
    config: dict = {}


_state = _AppState()


def _load_config() -> dict:
    config_path = Path("configs/default.yaml")
    if config_path.exists():
        with open(config_path) as f:
            return yaml.safe_load(f)
    return {}


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences using punctuation boundaries."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s for s in parts if s.strip()]


def _score_sentence(
    sentence: str,
    full_answer: str,
    layer_states: dict[int, Tensor],
    input_ids: Tensor,
    tokenizer: AutoTokenizer,
    probe: torch.nn.Module,
    num_layers_captured: int,
    device: torch.device,
) -> float:
    """Extract hidden states for a sentence span and return hallucination probability."""
    aligned = extract_answer_hidden_states(layer_states, input_ids, tokenizer, sentence)
    pooled = mean_pool_answer(aligned)

    if not pooled:
        return 0.5

    # Concatenate layer vectors in index order -> (input_dim,)
    ordered = [pooled[idx] for idx in sorted(pooled.keys())]
    feature_vec = torch.cat(ordered, dim=0).unsqueeze(0).to(device)

    probe.eval()
    with torch.no_grad():
        logit = probe(feature_vec)
        prob = torch.sigmoid(logit).item()

    return round(prob, 4)


def _prob_to_label(prob: float) -> str:
    if prob >= 0.7:
        return "hallucinated"
    if prob >= 0.4:
        return "uncertain"
    return "grounded"


# ---------------------------------------------------------------------------
# Lifespan — load model + probe once
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = _load_config()
    _state.config = config

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _state.device = device

    model_name = config.get("target_model", "meta-llama/Meta-Llama-3-8B-Instruct")
    extraction_cfg = config.get("extraction", {})
    api_cfg = config.get("api", {})
    layer_stride = extraction_cfg.get("layer_stride", 4)

    logger.info("Loading model %s on %s", model_name, device)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float16, device_map="auto"
    )
    model.eval()

    capture = HiddenStateCapture(model, layer_stride=layer_stride)
    capture.register()

    _state.model = model
    _state.tokenizer = tokenizer
    _state.capture = capture
    _state.num_layers_captured = len(capture.captured_layer_indices)

    # Load probe checkpoint + metadata
    checkpoint_path = Path(api_cfg.get("probe_checkpoint", "data/checkpoints/best_probe.pt"))
    meta_path = Path(extraction_cfg.get("output_dir", "data/hidden_states")) / "meta.pt"

    if checkpoint_path.exists() and meta_path.exists():
        meta = torch.load(meta_path, weights_only=True)
        state_dict = torch.load(checkpoint_path, weights_only=True)

        # Infer architecture and input_dim from checkpoint keys
        probe_cfg = config.get("probes", {})
        arch = _infer_architecture(state_dict)
        input_dim = _infer_input_dim(state_dict, arch)

        probe = build_probe(arch, input_dim, meta["num_layers_captured"], probe_cfg)
        probe.load_state_dict(state_dict)
        probe = probe.to(device)
        probe.eval()
        _state.probe = probe
        logger.info("Loaded %s probe from %s", arch, checkpoint_path)
    else:
        logger.warning(
            "Probe checkpoint (%s) or meta (%s) not found — /analyze will return error",
            checkpoint_path, meta_path,
        )

    yield

    # Cleanup
    if _state.capture:
        _state.capture.remove()
    logger.info("Server shutdown complete")


def _infer_architecture(state_dict: dict) -> str:
    """Guess the probe architecture from its state_dict keys."""
    keys = set(state_dict.keys())
    if any("encoder" in k for k in keys):
        return "cross_layer"
    if any("attn_score" in k for k in keys):
        return "attention"
    if any("projection" in k for k in keys):
        return "pca_mlp"
    if any("net." in k for k in keys):
        return "mlp"
    return "linear"


def _infer_input_dim(state_dict: dict, arch: str) -> int:
    """Infer input_dim from the first linear layer's weight shape."""
    if arch == "linear":
        return state_dict["head.weight"].shape[1]
    if arch == "mlp":
        return state_dict["net.0.weight"].shape[1]
    if arch == "cross_layer":
        # input_proj maps per_layer_dim -> hidden_dim; need full input_dim
        per_layer_dim = state_dict["input_proj.weight"].shape[1]
        num_layers = state_dict["pos_embedding"].shape[1]
        return per_layer_dim * num_layers
    if arch == "attention":
        # head.weight shape is (1, per_layer_dim); attn_score.0.weight is (64, per_layer_dim)
        per_layer_dim = state_dict["head.weight"].shape[1]
        # We can't know num_layers from state_dict alone; fall back to meta
        # The probe accepts input_dim = num_layers * per_layer_dim, but at load time
        # we rely on meta.pt for num_layers_captured. Return per_layer_dim * num_layers
        # from the capture object.
        num_layers = _state.num_layers_captured or 1
        return per_layer_dim * num_layers
    if arch == "pca_mlp":
        return state_dict["projection.weight"].shape[1]
    return state_dict[next(iter(state_dict))].shape[-1]


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(title="Halluscope", version="0.1.0", lifespan=lifespan)


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(request: AnalyzeRequest):
    if _state.probe is None:
        raise HTTPException(status_code=503, detail="Probe model not loaded")

    t0 = time.perf_counter()

    tokenizer = _state.tokenizer
    model = _state.model
    capture = _state.capture
    probe = _state.probe
    device = _state.device

    # Format as chat and generate
    messages = [{"role": "user", "content": request.question}]
    input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(input_text, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=request.max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )

    # Collect hidden states via a second forward pass (generate doesn't trigger hooks per-step)
    full_ids = outputs[0].unsqueeze(0)
    with torch.no_grad():
        model(full_ids)
    layer_states = capture.collect()

    # Decode the generated answer
    answer_ids = outputs[0][prompt_len:]
    response_text = tokenizer.decode(answer_ids, skip_special_tokens=True).strip()

    # Score per sentence
    sentences = _split_sentences(response_text) if response_text else []
    if not sentences and response_text:
        sentences = [response_text]

    scored: list[SentenceScore] = []
    for sentence in sentences:
        prob = _score_sentence(
            sentence, response_text, layer_states, full_ids,
            tokenizer, probe, _state.num_layers_captured, device,
        )
        scored.append(SentenceScore(
            text=sentence,
            hallucination_prob=prob,
            label=_prob_to_label(prob),
        ))

    overall = sum(s.hallucination_prob for s in scored) / max(len(scored), 1)
    latency_ms = (time.perf_counter() - t0) * 1000

    return AnalyzeResponse(
        question=request.question,
        response_text=response_text,
        sentences=scored,
        overall_hallucination_prob=round(overall, 4),
        latency_ms=round(latency_ms, 2),
    )


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "probe_loaded": _state.probe is not None,
        "model_loaded": _state.model is not None,
    }


if __name__ == "__main__":
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args()

    config = _load_config()
    api_cfg = config.get("api", {})
    host = args.host or api_cfg.get("host", "0.0.0.0")
    port = args.port or api_cfg.get("port", 8000)

    uvicorn.run("src.api.server:app", host=host, port=port, reload=False)
