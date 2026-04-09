<div align="center">

# 🔬 HalluScope

**Detect hallucinations inside the model at generation time.**
**No external retrieval. No gold answers. <1ms overhead per token.**

[![CI](https://github.com/theomarkopo/halluscope/actions/workflows/ci.yml/badge.svg)](https://github.com/theomarkopo/halluscope/actions)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2604.06277-b31b1b.svg)](https://arxiv.org/abs/2604.06277)

</div>

---

## What is HalluScope?

HalluScope trains lightweight **probing classifiers** on a transformer's hidden states to detect hallucinated content during generation — before the response reaches your users. It requires no external knowledge base, no retrieval pipeline, and no gold-standard answers at inference time.

Based on: [Weakly Supervised Distillation of Hallucination Signals into LLM Internal Representations](https://arxiv.org/abs/2604.06277)

## Architecture

```mermaid
graph TD
    A[User Question] --> B[Target LLM<br/>Llama 3 8B]
    B --> C[Response Text]
    B --> D[Hidden States<br/>via PyTorch Hooks]

    subgraph Training Pipeline
        E[SQuAD v2 Dataset] --> F[Generate Responses]
        F --> G[Weak Supervision Trio]
        G --> G1[Substring Match]
        G --> G2[Embedding Similarity]
        G --> G3[LLM-as-Judge]
        G1 & G2 & G3 --> H[Majority Vote Labels]
        H --> I[Train Probes on<br/>Hidden States]
    end

    subgraph Inference
        D --> J[Trained Probe]
        J --> K[Per-Sentence<br/>Hallucination Score]
        C --> L[Highlighted Response]
        K --> L
    end

    style J fill:#ff6b6b,stroke:#c0392b,color:#fff
    style L fill:#2ecc71,stroke:#27ae60,color:#fff
```

## Probe Architectures

| Probe | Description | Latency |
|-------|-------------|---------|
| **Linear** | Logistic regression on mean-pooled hidden states | ~0.1ms |
| **ProbeMLP** | 2-layer MLP per transformer layer | ~0.3ms |
| **CrossLayerTransformer** ⭐ | Multi-head attention across layers | ~0.5ms |
| **Attention** | Single-layer attention probe | ~0.3ms |
| **PCA + MLP** | PCA dimensionality reduction → MLP | ~0.4ms |

## Quick Start

```bash
# Clone and install
git clone https://github.com/theomarkopo/halluscope.git
cd halluscope
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Set up credentials
huggingface-cli login
wandb login
export ANTHROPIC_API_KEY="sk-ant-..."

# Generate labeled data (debug mode: 100 samples)
python scripts/generate_data.py --config configs/default.yaml --debug
python scripts/label_data.py --config configs/default.yaml --debug

# Extract hidden states
python scripts/extract_states.py --config configs/default.yaml --debug

# Train all probes
python scripts/train_probes.py --config configs/default.yaml

# Launch the demo
streamlit run src/api/demo.py
```

## API Usage

```bash
# Start the server
uvicorn src.api.server:app --host 0.0.0.0 --port 8000
```

```python
import requests

resp = requests.post("http://localhost:8000/analyze", json={
    "question": "What year was the Eiffel Tower completed?"
})
data = resp.json()

# Returns:
# {
#   "question": "What year was the Eiffel Tower completed?",
#   "response_text": "The Eiffel Tower was completed in 1889...",
#   "sentences": [
#     {"text": "The Eiffel Tower was completed in 1889.", "hallucination_prob": 0.03, "label": "grounded"},
#     {"text": "It was designed by Gustave Eiffel.", "hallucination_prob": 0.07, "label": "grounded"},
#   ],
#   "overall_hallucination_prob": 0.05,
#   "latency_ms": 342.1
# }
```

## Benchmark Results

<!-- Claude Code will fill this in after training -->

| Probe | AUC | F1 | Precision | Recall | Latency (ms) |
|-------|-----|-----|-----------|--------|---------------|
| Linear | — | — | — | — | — |
| ProbeMLP | — | — | — | — | — |
| **CrossLayerTransformer** | — | — | — | — | — |
| Attention | — | — | — | — | — |
| PCA + MLP | — | — | — | — | — |

## Project Structure

```
halluscope/
├── src/
│   ├── labeling/          # Weak supervision pipeline
│   │   ├── substring.py   # Substring match labeler
│   │   ├── embedding.py   # Sentence embedding similarity
│   │   ├── judge.py       # LLM-as-judge (Claude Sonnet)
│   │   └── combine.py     # Majority vote combiner
│   ├── extraction/        # Hidden state extraction
│   │   ├── hooks.py       # PyTorch forward hooks
│   │   └── align.py       # Align states to sentence boundaries
│   ├── probes/            # Probe architectures + training
│   │   ├── linear.py
│   │   ├── mlp.py
│   │   ├── cross_layer.py # CrossLayerTransformer ⭐
│   │   ├── attention.py
│   │   ├── pca_mlp.py
│   │   └── train.py       # Unified training loop
│   └── api/               # Serving
│       ├── server.py      # FastAPI endpoint
│       └── demo.py        # Streamlit demo
├── scripts/               # Entry-point scripts
├── configs/               # Hyperparameters
└── tests/                 # Unit tests
```

## Tech Stack

**Core:** Python 3.12 · PyTorch 2.x · HuggingFace Transformers
**Labeling:** sentence-transformers · Anthropic SDK
**Serving:** FastAPI · Streamlit
**Training:** Weights & Biases · scikit-learn
**Infra:** Modal (optional serverless GPU)

## How It Works

1. **Weak Supervision** — Label LLM outputs as grounded/hallucinated using three complementary signals (substring matching, embedding similarity, LLM-as-judge), combined by majority vote. No human annotation needed.

2. **Hidden State Extraction** — Capture the target model's internal representations at every Nth layer during inference using PyTorch forward hooks, aligned to sentence boundaries.

3. **Probe Training** — Train lightweight classifiers on the extracted hidden states. The CrossLayerTransformer attends across layers to find where hallucination signals live in the network.

4. **Inference** — At generation time, run the probe on hidden states in parallel with token generation. Flag hallucinated sentences before the response reaches the user.

## Testing

```bash
# Run all tests
pytest

# Run a specific test module
pytest tests/test_probes.py -v

# Run with coverage
pytest --cov=src --cov-report=term-missing
```

## Contributing

1. Fork the repo and create a feature branch from `main`
2. Install dev dependencies: `pip install -e ".[dev]"`
3. Make changes — keep files under 500 lines
4. Run `ruff check .` and `pytest` before committing
5. Open a PR against `main`

## Citation

```bibtex
@article{halluscope2025,
  title={Weakly Supervised Distillation of Hallucination Signals into LLM Internal Representations},
  year={2025},
  eprint={2604.06277},
  archivePrefix={arXiv}
}
```

## License

MIT — see [LICENSE](LICENSE).
