"""Substring-match labeler: checks if the answer appears verbatim in the context."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SubstringResult:
    sample_id: str
    label: int  # 1 = hallucinated (answer NOT in context), 0 = grounded
    confidence: float
    method: str = "substring"


class SubstringLabeler:
    """Labels a QA sample by checking whether the gold answer is a substring of the context.

    For SQuAD v2 unanswerable questions (empty answer), if the model still produced
    an answer, that's hallucinated. If the answer is genuinely in the context, it's grounded.
    """

    def label(self, sample: dict) -> SubstringResult:
        context = sample["context"].lower().strip()
        answers: list[str] = sample.get("answers", {}).get("text", [])
        generated = sample.get("generated_answer", "").strip()
        is_unanswerable = len(answers) == 0 or all(a == "" for a in answers)

        # Unanswerable question but model generated an answer -> hallucination
        if is_unanswerable:
            if generated:
                return SubstringResult(
                    sample_id=sample["id"], label=1, confidence=0.9
                )
            return SubstringResult(
                sample_id=sample["id"], label=0, confidence=0.9
            )

        # Answerable: check if generated answer appears in context
        if not generated:
            return SubstringResult(
                sample_id=sample["id"], label=1, confidence=0.7
            )

        generated_lower = generated.lower().strip()
        if generated_lower in context:
            return SubstringResult(
                sample_id=sample["id"], label=0, confidence=0.85
            )
        else:
            return SubstringResult(
                sample_id=sample["id"], label=1, confidence=0.6
            )

    def label_batch(self, samples: list[dict]) -> list[SubstringResult]:
        return [self.label(s) for s in samples]
