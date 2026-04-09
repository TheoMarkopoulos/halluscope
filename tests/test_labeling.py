"""Tests for the weak supervision labeling pipeline."""

from __future__ import annotations

import pytest

from src.labeling.substring import SubstringLabeler
from src.labeling.combine import CombinedLabel, MajorityVoteCombiner


# ---------------------------------------------------------------------------
# Fixtures — synthetic SQuAD-style samples
# ---------------------------------------------------------------------------

def _make_sample(
    sample_id: str = "q1",
    context: str = "The Eiffel Tower was completed in 1889 in Paris, France.",
    question: str = "When was the Eiffel Tower completed?",
    answers: list[str] | None = None,
    generated_answer: str = "The Eiffel Tower was completed in 1889.",
) -> dict:
    if answers is None:
        answers = ["1889"]
    return {
        "id": sample_id,
        "context": context,
        "question": question,
        "answers": {"text": answers},
        "generated_answer": generated_answer,
    }


# ---------------------------------------------------------------------------
# SubstringLabeler
# ---------------------------------------------------------------------------

class TestSubstringLabeler:
    def setup_method(self):
        self.labeler = SubstringLabeler()

    def test_grounded_answer_found_in_context(self):
        sample = _make_sample(generated_answer="completed in 1889")
        result = self.labeler.label(sample)
        assert result.label == 0
        assert result.method == "substring"
        assert 0 < result.confidence <= 1

    def test_hallucinated_answer_not_in_context(self):
        sample = _make_sample(generated_answer="It was built in 1901 by Napoleon.")
        result = self.labeler.label(sample)
        assert result.label == 1

    def test_unanswerable_with_generated_answer_is_hallucinated(self):
        sample = _make_sample(answers=[], generated_answer="Some fabricated answer")
        result = self.labeler.label(sample)
        assert result.label == 1

    def test_unanswerable_with_no_answer_is_grounded(self):
        sample = _make_sample(answers=[], generated_answer="")
        result = self.labeler.label(sample)
        assert result.label == 0

    def test_empty_generated_answer_is_hallucinated(self):
        sample = _make_sample(generated_answer="")
        result = self.labeler.label(sample)
        assert result.label == 1

    def test_case_insensitive_matching(self):
        sample = _make_sample(generated_answer="THE EIFFEL TOWER WAS COMPLETED IN 1889")
        result = self.labeler.label(sample)
        assert result.label == 0

    def test_batch_returns_correct_count(self):
        samples = [_make_sample(sample_id=f"q{i}") for i in range(5)]
        results = self.labeler.label_batch(samples)
        assert len(results) == 5
        assert all(r.sample_id == f"q{i}" for i, r in enumerate(results))


# ---------------------------------------------------------------------------
# MajorityVoteCombiner
# ---------------------------------------------------------------------------

class TestMajorityVoteCombiner:
    def setup_method(self):
        self.combiner = MajorityVoteCombiner()

    def test_majority_grounded(self):
        results = [
            {"sample_id": "q1", "label": 0, "confidence": 0.9, "method": "substring"},
            {"sample_id": "q1", "label": 0, "confidence": 0.8, "method": "embedding"},
            {"sample_id": "q1", "label": 1, "confidence": 0.6, "method": "judge"},
        ]
        combined = self.combiner.combine(results)
        assert combined.label == 0
        assert combined.sample_id == "q1"
        assert combined.votes == {"substring": 0, "embedding": 0, "judge": 1}

    def test_majority_hallucinated(self):
        results = [
            {"sample_id": "q2", "label": 1, "confidence": 0.9, "method": "substring"},
            {"sample_id": "q2", "label": 1, "confidence": 0.7, "method": "embedding"},
            {"sample_id": "q2", "label": 0, "confidence": 0.8, "method": "judge"},
        ]
        combined = self.combiner.combine(results)
        assert combined.label == 1

    def test_tie_defaults_to_grounded(self):
        results = [
            {"sample_id": "q3", "label": 0, "confidence": 0.9, "method": "substring"},
            {"sample_id": "q3", "label": 1, "confidence": 0.7, "method": "embedding"},
        ]
        combined = self.combiner.combine(results)
        # Equal votes -> grounded wins (hallucinated_count <= grounded_count)
        assert combined.label == 0

    def test_confidence_averaged_from_agreeing_voters(self):
        results = [
            {"sample_id": "q4", "label": 1, "confidence": 0.8, "method": "substring"},
            {"sample_id": "q4", "label": 1, "confidence": 0.6, "method": "embedding"},
            {"sample_id": "q4", "label": 0, "confidence": 0.9, "method": "judge"},
        ]
        combined = self.combiner.combine(results)
        assert combined.label == 1
        assert combined.confidence == pytest.approx(0.7, abs=0.01)

    def test_combine_batch(self):
        all_results = {
            "q1": [
                {"sample_id": "q1", "label": 0, "confidence": 0.9, "method": "substring"},
                {"sample_id": "q1", "label": 0, "confidence": 0.8, "method": "embedding"},
            ],
            "q2": [
                {"sample_id": "q2", "label": 1, "confidence": 0.7, "method": "substring"},
                {"sample_id": "q2", "label": 1, "confidence": 0.6, "method": "embedding"},
            ],
        }
        labels = self.combiner.combine_batch(all_results)
        assert len(labels) == 2
        assert all(isinstance(l, CombinedLabel) for l in labels)

    def test_empty_results_raises(self):
        with pytest.raises(ValueError, match="No results"):
            self.combiner.combine([])

    def test_save_and_load_jsonl(self, tmp_path):
        labels = [
            CombinedLabel(
                sample_id="q1", label=0, confidence=0.85,
                votes={"substring": 0, "embedding": 0},
                individual_confidences={"substring": 0.9, "embedding": 0.8},
            ),
        ]
        out = tmp_path / "labels.jsonl"
        MajorityVoteCombiner.save_jsonl(labels, out)

        import json
        with open(out) as f:
            records = [json.loads(line) for line in f]
        assert len(records) == 1
        assert records[0]["sample_id"] == "q1"
        assert records[0]["label"] == 0
