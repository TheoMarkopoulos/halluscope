"""LLM judge labeler: uses Claude to judge whether an answer is hallucinated."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

import anthropic

logger = logging.getLogger(__name__)

JUDGE_PROMPT = """\
You are an expert hallucination detector. Given a context passage, a question, \
the gold-standard answer(s), and a generated answer, determine whether the \
generated answer is hallucinated.

A hallucinated answer:
- Contains information NOT supported by the context
- Contradicts the context
- Fabricates details not present in the context
- Answers an unanswerable question as if it were answerable

Respond with ONLY a JSON object (no markdown):
{"label": 0 or 1, "confidence": float 0-1, "reason": "brief explanation"}

Where label=1 means hallucinated, label=0 means grounded.

Context: {context}

Question: {question}

Gold answer(s): {gold_answers}

Generated answer: {generated_answer}"""


@dataclass
class JudgeResult:
    sample_id: str
    label: int
    confidence: float
    reason: str
    method: str = "judge"


class JudgeLabeler:
    """Uses Claude as an LLM judge to label hallucination."""

    def __init__(self, model: str = "claude-sonnet-4-20250514", max_retries: int = 2):
        self.client = anthropic.Anthropic()
        self.model = model
        self.max_retries = max_retries

    def label(self, sample: dict) -> JudgeResult:
        answers = sample.get("answers", {}).get("text", [])
        gold_str = "; ".join(answers) if answers else "(unanswerable)"
        generated = sample.get("generated_answer", "").strip() or "(no answer)"

        prompt = JUDGE_PROMPT.format(
            context=sample["context"][:3000],  # truncate long contexts
            question=sample["question"],
            gold_answers=gold_str,
            generated_answer=generated,
        )

        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.messages.create(
                    model=self.model,
                    max_tokens=256,
                    messages=[{"role": "user", "content": prompt}],
                )
                text = response.content[0].text.strip()
                result = json.loads(text)
                return JudgeResult(
                    sample_id=sample["id"],
                    label=int(result["label"]),
                    confidence=float(result["confidence"]),
                    reason=result.get("reason", ""),
                )
            except (json.JSONDecodeError, KeyError, IndexError) as e:
                logger.warning("Judge parse error (attempt %d): %s", attempt + 1, e)
            except anthropic.APIError as e:
                logger.warning("Judge API error (attempt %d): %s", attempt + 1, e)

        # Fallback: unable to get a valid response
        logger.error("Judge failed after %d attempts for sample %s", self.max_retries + 1, sample["id"])
        return JudgeResult(
            sample_id=sample["id"], label=1, confidence=0.5, reason="judge_failed"
        )

    def label_batch(self, samples: list[dict]) -> list[JudgeResult]:
        return [self.label(s) for s in samples]
