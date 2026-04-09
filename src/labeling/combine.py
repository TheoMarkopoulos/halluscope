"""Majority-vote combiner across all labelers."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class CombinedLabel:
    sample_id: str
    label: int  # majority vote: 1 = hallucinated, 0 = grounded
    confidence: float  # average confidence of agreeing voters
    votes: dict[str, int]  # method -> label
    individual_confidences: dict[str, float]


class MajorityVoteCombiner:
    """Combines labels from substring, embedding, and judge via majority vote."""

    def combine(self, results: list[dict]) -> CombinedLabel:
        """Combine results from multiple labelers for a single sample.

        Args:
            results: list of dicts with keys: sample_id, label, confidence, method
        """
        if not results:
            raise ValueError("No results to combine")

        sample_id = results[0]["sample_id"]
        votes = {r["method"]: r["label"] for r in results}
        confidences = {r["method"]: r["confidence"] for r in results}

        hallucinated_count = sum(1 for v in votes.values() if v == 1)
        grounded_count = len(votes) - hallucinated_count

        if hallucinated_count > grounded_count:
            final_label = 1
            agreeing = [c for m, c in confidences.items() if votes[m] == 1]
        else:
            final_label = 0
            agreeing = [c for m, c in confidences.items() if votes[m] == 0]

        avg_confidence = sum(agreeing) / len(agreeing) if agreeing else 0.5

        return CombinedLabel(
            sample_id=sample_id,
            label=final_label,
            confidence=round(avg_confidence, 4),
            votes=votes,
            individual_confidences=confidences,
        )

    def combine_batch(
        self, all_results: dict[str, list[dict]]
    ) -> list[CombinedLabel]:
        """Combine results grouped by sample_id.

        Args:
            all_results: mapping of sample_id -> list of labeler result dicts
        """
        return [self.combine(results) for results in all_results.values()]

    @staticmethod
    def save_jsonl(labels: list[CombinedLabel], output_path: str | Path) -> None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            for label in labels:
                f.write(json.dumps(asdict(label)) + "\n")
        logger.info("Saved %d labels to %s", len(labels), output_path)
