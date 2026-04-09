"""Run all three labelers on generated data and combine via majority vote."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import yaml

from src.labeling.combine import MajorityVoteCombiner
from src.labeling.embedding import EmbeddingLabeler
from src.labeling.judge import JudgeLabeler
from src.labeling.substring import SubstringLabeler

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def load_config(path: str = "configs/default.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_samples(path: str | Path) -> list[dict]:
    samples = []
    with open(path) as f:
        for line in f:
            if line.strip():
                samples.append(json.loads(line))
    return samples


def main() -> None:
    config = load_config()
    lab_cfg = config["labeling"]
    skip_judge = "--skip-judge" in sys.argv

    input_path = Path("data/raw/squad_v2_samples.jsonl")
    if not input_path.exists():
        print(f"ERROR: {input_path} not found. Run scripts/generate_data.py first.")
        sys.exit(1)

    samples = load_samples(input_path)
    logger.info("Loaded %d samples from %s", len(samples), input_path)

    # Run labelers
    logger.info("Running substring labeler...")
    substring = SubstringLabeler()
    sub_results = substring.label_batch(samples)

    logger.info("Running embedding labeler (model=%s)...", lab_cfg["embedding_model"])
    embedding = EmbeddingLabeler(
        model_name=lab_cfg["embedding_model"],
        threshold=lab_cfg["similarity_threshold"],
    )
    emb_results = embedding.label_batch(samples)

    if skip_judge:
        logger.info("Skipping judge labeler (--skip-judge flag)")
        judge_results = []
    else:
        logger.info("Running judge labeler (model=%s)...", lab_cfg["judge_model"])
        judge = JudgeLabeler(model=lab_cfg["judge_model"])
        judge_results = judge.label_batch(samples)

    # Group results by sample_id
    grouped: dict[str, list[dict]] = {}
    for r in sub_results:
        grouped.setdefault(r.sample_id, []).append(
            {"sample_id": r.sample_id, "label": r.label, "confidence": r.confidence, "method": r.method}
        )
    for r in emb_results:
        grouped.setdefault(r.sample_id, []).append(
            {"sample_id": r.sample_id, "label": r.label, "confidence": r.confidence, "method": r.method}
        )
    for r in judge_results:
        grouped.setdefault(r.sample_id, []).append(
            {"sample_id": r.sample_id, "label": r.label, "confidence": r.confidence, "method": r.method}
        )

    # Majority vote
    combiner = MajorityVoteCombiner()
    combined = combiner.combine_batch(grouped)

    output_dir = Path(lab_cfg["output_dir"])
    combiner.save_jsonl(combined, output_dir / "labels.jsonl")

    # Stats
    n_hall = sum(1 for c in combined if c.label == 1)
    n_ground = len(combined) - n_hall
    logger.info("Done: %d hallucinated, %d grounded (total=%d)", n_hall, n_ground, len(combined))


if __name__ == "__main__":
    main()
