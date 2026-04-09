"""Embedding-similarity labeler: compares answer embedding to context embedding."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sentence_transformers import SentenceTransformer


@dataclass
class EmbeddingResult:
    sample_id: str
    label: int  # 1 = hallucinated, 0 = grounded
    confidence: float
    similarity: float
    method: str = "embedding"


class EmbeddingLabeler:
    """Labels by computing cosine similarity between generated answer and context.

    If similarity falls below the threshold, the answer is likely hallucinated.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", threshold: float = 0.65):
        self.model = SentenceTransformer(model_name)
        self.threshold = threshold

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

    def label(self, sample: dict) -> EmbeddingResult:
        context = sample["context"]
        answers: list[str] = sample.get("answers", {}).get("text", [])
        generated = sample.get("generated_answer", "").strip()
        is_unanswerable = len(answers) == 0 or all(a == "" for a in answers)

        if is_unanswerable:
            if generated:
                return EmbeddingResult(
                    sample_id=sample["id"], label=1, confidence=0.85, similarity=0.0
                )
            return EmbeddingResult(
                sample_id=sample["id"], label=0, confidence=0.85, similarity=1.0
            )

        if not generated:
            return EmbeddingResult(
                sample_id=sample["id"], label=1, confidence=0.7, similarity=0.0
            )

        embeddings = self.model.encode([context, generated])
        sim = self._cosine_similarity(embeddings[0], embeddings[1])

        if sim >= self.threshold:
            return EmbeddingResult(
                sample_id=sample["id"], label=0, confidence=min(sim, 0.95), similarity=sim
            )
        else:
            return EmbeddingResult(
                sample_id=sample["id"],
                label=1,
                confidence=min(1.0 - sim, 0.95),
                similarity=sim,
            )

    def label_batch(self, samples: list[dict]) -> list[EmbeddingResult]:
        return [self.label(s) for s in samples]
