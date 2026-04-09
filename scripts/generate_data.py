"""Generate QA data from SQuAD v2 with simulated model answers.

For Phase 1, we simulate generated answers rather than running an actual LLM,
to keep iteration fast. Unanswerable questions get either an empty string or
a fabricated answer to create both grounded and hallucinated examples.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import yaml
from datasets import load_dataset


def load_config(path: str = "configs/default.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def simulate_answer(sample: dict, rng: random.Random) -> str:
    """Simulate a model-generated answer for labeling.

    Strategy:
    - Answerable questions: 70% return gold answer, 30% return a fabricated one
    - Unanswerable questions: 50% return empty (correct), 50% fabricate an answer
    """
    answers = sample.get("answers", {}).get("text", [])
    is_unanswerable = len(answers) == 0 or all(a == "" for a in answers)

    if is_unanswerable:
        if rng.random() < 0.5:
            return ""  # correctly abstains
        # Fabricate: pick a random span from the context
        words = sample["context"].split()
        if len(words) < 3:
            return "unknown"
        start = rng.randint(0, max(0, len(words) - 5))
        return " ".join(words[start : start + rng.randint(2, 5)])

    # Answerable
    if rng.random() < 0.7:
        return rng.choice(answers)  # return gold answer (grounded)
    # Fabricate: shuffle words from a random context span
    words = sample["context"].split()
    span_len = rng.randint(3, 8)
    start = rng.randint(0, max(0, len(words) - span_len))
    span = words[start : start + span_len]
    rng.shuffle(span)
    return " ".join(span)


def main() -> None:
    config = load_config()
    debug = "--debug" in sys.argv
    n_samples = config["num_samples_debug"] if debug else config["num_samples"]

    print(f"Loading SQuAD v2 dataset ({n_samples} samples, debug={debug})...")
    ds = load_dataset(config["dataset"], split="validation")

    # Sample deterministically
    rng = random.Random(42)
    indices = rng.sample(range(len(ds)), min(n_samples, len(ds)))
    samples = [ds[i] for i in indices]

    output_dir = Path("data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "squad_v2_samples.jsonl"

    with open(output_path, "w") as f:
        for sample in samples:
            record = {
                "id": sample["id"],
                "context": sample["context"],
                "question": sample["question"],
                "answers": sample["answers"],
                "generated_answer": simulate_answer(sample, rng),
            }
            f.write(json.dumps(record) + "\n")

    print(f"Wrote {len(samples)} samples to {output_path}")


if __name__ == "__main__":
    main()
