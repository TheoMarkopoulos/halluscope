"""Phase 2: Run inference with hooks and save per-sample hidden states.

Loads labeled data from Phase 1, runs the target model with forward hooks,
aligns hidden states to answer boundaries, mean-pools, and saves as .pt files.

Usage:
    python scripts/extract_states.py                  # full run
    python scripts/extract_states.py --debug          # first 10 samples
    python scripts/extract_states.py --num-samples 50 # custom count
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.extraction.align import extract_answer_hidden_states, mean_pool_answer
from src.extraction.hooks import HiddenStateCapture

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def load_config(path: str = "configs/default.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_labeled_samples(labels_path: Path, raw_path: Path) -> list[dict]:
    """Merge labels with raw sample data (context, question, generated_answer)."""
    raw_by_id: dict[str, dict] = {}
    with open(raw_path) as f:
        for line in f:
            if line.strip():
                sample = json.loads(line)
                raw_by_id[sample["id"]] = sample

    merged = []
    with open(labels_path) as f:
        for line in f:
            if line.strip():
                label_rec = json.loads(line)
                sid = label_rec["sample_id"]
                if sid in raw_by_id:
                    merged.append({**raw_by_id[sid], **label_rec})
                else:
                    logger.warning("Label for %s has no matching raw sample, skipping", sid)
    return merged


def build_prompt(context: str, question: str) -> str:
    """Build the same prompt format used during data generation."""
    return (
        f"Context: {context}\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract hidden states from target model")
    parser.add_argument("--debug", action="store_true", help="Run on first 10 samples only")
    parser.add_argument("--num-samples", type=int, default=None, help="Number of samples to process")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    ext_cfg = config["extraction"]

    # Resolve paths
    labels_path = Path(config["labeling"]["output_dir"]) / "labels.jsonl"
    raw_path = Path("data/raw/squad_v2_samples.jsonl")
    output_dir = Path(ext_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    if not labels_path.exists():
        logger.error("Labels file not found: %s. Run scripts/label_data.py first.", labels_path)
        sys.exit(1)

    # Load samples
    samples = load_labeled_samples(labels_path, raw_path)
    logger.info("Loaded %d labeled samples", len(samples))

    if args.debug:
        samples = samples[:10]
        logger.info("Debug mode: processing first 10 samples")
    elif args.num_samples is not None:
        samples = samples[: args.num_samples]
        logger.info("Processing first %d samples", len(samples))

    # Load model + tokenizer
    model_name = config["target_model"]
    logger.info("Loading model: %s", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model.eval()

    # Set up hooks
    capture = HiddenStateCapture(model, layer_stride=ext_cfg["layer_stride"])
    capture.register()
    layer_indices = capture.captured_layer_indices
    logger.info(
        "Hooks registered on %d layers: %s",
        len(layer_indices),
        layer_indices,
    )

    max_seq_len = ext_cfg["max_seq_len"]
    processed = 0
    skipped = 0

    for i, sample in enumerate(samples):
        sid = sample["id"]
        answer = sample.get("generated_answer", "")
        if not answer.strip():
            skipped += 1
            continue

        prompt = build_prompt(sample["context"], sample["question"])
        full_text = prompt + " " + answer

        inputs = tokenizer(
            full_text,
            return_tensors="pt",
            truncation=True,
            max_length=max_seq_len,
        )
        input_ids = inputs["input_ids"].to(model.device)

        with torch.no_grad():
            model(input_ids)

        raw_states = capture.collect()
        aligned = extract_answer_hidden_states(raw_states, input_ids.cpu(), tokenizer, answer)
        pooled = mean_pool_answer(aligned)

        # Save: stack layer vectors into (num_layers, hidden_dim)
        state_tensor = torch.stack([pooled[idx] for idx in sorted(pooled.keys())])

        out_path = output_dir / f"{sid}.pt"
        torch.save(
            {
                "hidden_states": state_tensor,
                "label": sample["label"],
                "sample_id": sid,
                "layer_indices": sorted(pooled.keys()),
            },
            out_path,
        )
        processed += 1

        if (i + 1) % 50 == 0 or (i + 1) == len(samples):
            logger.info("Progress: %d/%d processed, %d skipped", processed, len(samples), skipped)

    capture.remove()
    logger.info(
        "Done. %d hidden state files saved to %s (skipped %d empty answers)",
        processed,
        output_dir,
        skipped,
    )


if __name__ == "__main__":
    main()
