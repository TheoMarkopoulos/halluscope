#!/usr/bin/env python3
"""Train all probe architectures with k-fold CV and log results to W&B.

Usage:
    python scripts/train_probes.py --config configs/default.yaml
    python scripts/train_probes.py --config configs/default.yaml --arch cross_layer
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
import yaml

import wandb

from src.probes.train import load_dataset, train_probe

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train hallucination detection probes")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--arch", type=str, default=None, help="Train a single architecture only")
    parser.add_argument("--device", type=str, default=None, help="Force device (cpu/cuda)")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    probe_cfg = config["probes"]
    wandb_cfg = config.get("wandb", {})
    extraction_cfg = config.get("extraction", {})
    labeling_cfg = config.get("labeling", {})

    device = torch.device(args.device) if args.device else None

    # Load data
    hidden_states_dir = extraction_cfg.get("output_dir", "data/hidden_states")
    labels_path = Path(labeling_cfg.get("output_dir", "data/labels")) / "combined_labels.jsonl"

    logger.info("Loading features from %s", hidden_states_dir)
    logger.info("Loading labels from %s", labels_path)
    features, labels, num_layers_captured = load_dataset(hidden_states_dir, labels_path)
    logger.info(
        "Loaded %d samples, input_dim=%d, num_layers=%d",
        features.shape[0], features.shape[1], num_layers_captured,
    )

    # Determine architectures to train
    architectures: list[str] = (
        [args.arch] if args.arch else probe_cfg.get("architectures", ["linear"])
    )

    wandb.init(
        project=wandb_cfg.get("project", "halluscope"),
        tags=wandb_cfg.get("tags", []),
        config={
            "probes": probe_cfg,
            "architectures": architectures,
            "num_samples": features.shape[0],
            "input_dim": features.shape[1],
            "num_layers_captured": num_layers_captured,
        },
    )

    checkpoint_dir = Path("data/checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    best_overall_auc = -1.0
    best_overall_arch = ""

    for arch in architectures:
        logger.info("Training probe: %s", arch)
        result = train_probe(
            arch=arch,
            features=features,
            labels=labels,
            num_layers_captured=num_layers_captured,
            config=probe_cfg,
            device=device,
        )

        logger.info(
            "  %s — mean AUC=%.4f, mean F1=%.4f, best fold=%d",
            arch, result.mean_auc, result.mean_f1, result.best_fold,
        )
        for fr in result.fold_results:
            logger.info(
                "    fold %d: AUC=%.4f F1=%.4f P=%.4f R=%.4f latency=%.3fms",
                fr.fold, fr.auc, fr.f1, fr.precision, fr.recall, fr.probe_latency_ms,
            )

        # Save per-architecture checkpoint
        torch.save(result.best_state_dict, checkpoint_dir / f"{arch}_best.pt")

        if result.mean_auc > best_overall_auc:
            best_overall_auc = result.mean_auc
            best_overall_arch = arch

    # Save overall best as the default probe checkpoint
    if best_overall_arch:
        best_path = checkpoint_dir / f"{best_overall_arch}_best.pt"
        default_path = checkpoint_dir / "best_probe.pt"
        torch.save(torch.load(best_path, weights_only=True), default_path)

        wandb.log({
            "best_architecture": best_overall_arch,
            "best_mean_auc": best_overall_auc,
        })
        wandb.summary["best_architecture"] = best_overall_arch
        wandb.summary["best_mean_auc"] = best_overall_auc
        logger.info("Best overall: %s (AUC=%.4f)", best_overall_arch, best_overall_auc)

    wandb.finish()


if __name__ == "__main__":
    main()
