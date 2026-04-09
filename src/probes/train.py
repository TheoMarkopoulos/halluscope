"""Unified training loop with k-fold cross-validation and W&B logging."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset

import wandb

from src.probes import PROBE_REGISTRY

logger = logging.getLogger(__name__)


@dataclass
class FoldResult:
    fold: int
    auc: float
    f1: float
    precision: float
    recall: float
    probe_latency_ms: float


@dataclass
class TrainResult:
    architecture: str
    fold_results: list[FoldResult]
    mean_auc: float
    mean_f1: float
    best_fold: int
    best_state_dict: dict


def build_probe(
    arch: str,
    input_dim: int,
    num_layers_captured: int,
    config: dict,
) -> nn.Module:
    """Instantiate a probe by architecture name with config-driven hyperparams."""
    cls = PROBE_REGISTRY[arch]

    kwargs: dict = {"input_dim": input_dim, "num_layers_captured": num_layers_captured}

    if arch == "cross_layer":
        cross_cfg = config.get("cross_layer", {})
        kwargs["num_heads"] = cross_cfg.get("num_heads", 4)
        kwargs["hidden_dim"] = cross_cfg.get("hidden_dim", 256)
        kwargs["num_transformer_layers"] = cross_cfg.get("num_transformer_layers", 2)
    elif arch == "mlp":
        mlp_cfg = config.get("mlp", {})
        kwargs["hidden_dim"] = mlp_cfg.get("hidden_dim", 256)
        kwargs["num_layers"] = mlp_cfg.get("num_layers", 2)

    return cls(**kwargs)


def _evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run inference, return (labels, probabilities, latency_ms_per_sample)."""
    model.eval()
    all_labels: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    total_time = 0.0
    total_samples = 0

    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            t0 = time.perf_counter()
            logits = model(x_batch)
            total_time += time.perf_counter() - t0
            total_samples += x_batch.shape[0]
            probs = torch.sigmoid(logits).squeeze(-1).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(y_batch.cpu().numpy())

    labels = np.concatenate(all_labels)
    probs = np.concatenate(all_probs)
    latency_ms = (total_time / max(total_samples, 1)) * 1000
    return labels, probs, latency_ms


def train_probe(
    arch: str,
    features: torch.Tensor,
    labels: torch.Tensor,
    num_layers_captured: int,
    config: dict,
    device: torch.device | None = None,
) -> TrainResult:
    """Train a single probe architecture with stratified k-fold CV.

    Args:
        arch: key in PROBE_REGISTRY.
        features: (N, input_dim) tensor of concatenated mean-pooled hidden states.
        labels: (N,) binary tensor.
        num_layers_captured: number of captured layers (for cross-layer/attention probes).
        config: probes section of the YAML config.
        device: torch device; auto-detected if None.

    Returns:
        TrainResult with per-fold metrics and best model state dict.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_cfg = config.get("training", {})
    epochs = train_cfg.get("epochs", 20)
    lr = train_cfg.get("lr", 1e-3)
    batch_size = train_cfg.get("batch_size", 64)
    num_folds = train_cfg.get("num_folds", 5)
    patience = train_cfg.get("patience", 5)

    input_dim = features.shape[1]
    skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=42)
    fold_results: list[FoldResult] = []
    best_auc = -1.0
    best_fold = 0
    best_state: dict = {}

    np_labels = labels.numpy()

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(features.numpy(), np_labels)):
        logger.info("  Fold %d/%d", fold_idx + 1, num_folds)

        x_train = features[train_idx]
        y_train = labels[train_idx]
        x_val = features[val_idx]
        y_val = labels[val_idx]

        # Initialize PCA projection if applicable
        model = build_probe(arch, input_dim, num_layers_captured, config)
        if arch == "pca_mlp":
            model.fit_pca(x_train)
        model = model.to(device)

        train_ds = TensorDataset(x_train, y_train.float())
        val_ds = TensorDataset(x_val, y_val.float())
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        criterion = nn.BCEWithLogitsLoss()

        best_val_auc_fold = -1.0
        wait = 0
        fold_best_state: dict = {}

        for epoch in range(epochs):
            model.train()
            for x_batch, y_batch in train_loader:
                x_batch, y_batch = x_batch.to(device), y_batch.to(device)
                logits = model(x_batch).squeeze(-1)
                loss = criterion(logits, y_batch)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            # Validation
            val_labels, val_probs, _ = _evaluate(model, val_loader, device)
            try:
                val_auc = roc_auc_score(val_labels, val_probs)
            except ValueError:
                val_auc = 0.5

            wandb.log({
                f"{arch}/fold_{fold_idx}/train_loss": loss.item(),
                f"{arch}/fold_{fold_idx}/val_auc": val_auc,
                "epoch": epoch,
            })

            if val_auc > best_val_auc_fold:
                best_val_auc_fold = val_auc
                fold_best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    logger.info("    Early stopping at epoch %d", epoch + 1)
                    break

        # Final evaluation with best checkpoint
        model.load_state_dict(fold_best_state)
        model = model.to(device)
        val_labels, val_probs, latency_ms = _evaluate(model, val_loader, device)
        preds = (val_probs >= 0.5).astype(int)

        try:
            auc = roc_auc_score(val_labels, val_probs)
        except ValueError:
            auc = 0.5

        f1 = f1_score(val_labels, preds, zero_division=0)
        prec = precision_score(val_labels, preds, zero_division=0)
        rec = recall_score(val_labels, preds, zero_division=0)

        fold_result = FoldResult(
            fold=fold_idx, auc=auc, f1=f1, precision=prec, recall=rec,
            probe_latency_ms=round(latency_ms, 4),
        )
        fold_results.append(fold_result)

        wandb.log({
            f"{arch}/fold_{fold_idx}/auc": auc,
            f"{arch}/fold_{fold_idx}/f1": f1,
            f"{arch}/fold_{fold_idx}/precision": prec,
            f"{arch}/fold_{fold_idx}/recall": rec,
            f"{arch}/fold_{fold_idx}/latency_ms": latency_ms,
        })

        if auc > best_auc:
            best_auc = auc
            best_fold = fold_idx
            best_state = fold_best_state

    mean_auc = float(np.mean([r.auc for r in fold_results]))
    mean_f1 = float(np.mean([r.f1 for r in fold_results]))

    wandb.log({
        f"{arch}/mean_auc": mean_auc,
        f"{arch}/mean_f1": mean_f1,
    })

    return TrainResult(
        architecture=arch,
        fold_results=fold_results,
        mean_auc=mean_auc,
        mean_f1=mean_f1,
        best_fold=best_fold,
        best_state_dict=best_state,
    )


def load_dataset(
    hidden_states_dir: str | Path,
    labels_path: str | Path,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Load pre-extracted hidden states and labels.

    Expects:
        hidden_states_dir/features.pt — (N, num_layers * hidden_dim) tensor
        hidden_states_dir/meta.pt — dict with 'num_layers_captured', 'layer_indices'
        labels_path — JSONL file from MajorityVoteCombiner

    Returns:
        (features, labels, num_layers_captured)
    """
    import json

    hs_dir = Path(hidden_states_dir)
    features = torch.load(hs_dir / "features.pt", weights_only=True)

    meta = torch.load(hs_dir / "meta.pt", weights_only=True)
    num_layers_captured: int = meta["num_layers_captured"]

    labels_list: list[int] = []
    with open(labels_path) as f:
        for line in f:
            record = json.loads(line)
            labels_list.append(record["label"])

    labels = torch.tensor(labels_list, dtype=torch.long)

    if features.shape[0] != labels.shape[0]:
        raise ValueError(
            f"Feature/label count mismatch: {features.shape[0]} vs {labels.shape[0]}"
        )

    return features, labels, num_layers_captured
