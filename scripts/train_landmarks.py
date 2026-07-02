from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch import nn

from src.data import get_data_loaders
from src.helpers import compute_mean_and_std, get_data_location, setup_env
from src.model import MyModel
from src.optimization import get_loss, get_optimizer
from src.predictor import Predictor
from src.retrieval import retrieve_similar_images
from src.train import train_one_epoch, valid_one_epoch
from src.transfer import get_model_transfer_learning


CHECKPOINTS = ROOT / "checkpoints"
ARTIFACTS = ROOT / "artifacts"
METRICS_DIR = ARTIFACTS / "metrics"
RETRIEVAL_DIR = ARTIFACTS / "retrieval"


@dataclass
class EpochMetrics:
    epoch: int
    learning_rate: float
    train_loss: float
    valid_loss: float


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate_model(test_loader, model: nn.Module, loss_fn: nn.Module) -> dict[str, float]:
    model = model.eval()
    if torch.cuda.is_available():
        model = model.cuda()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in test_loader:
            if torch.cuda.is_available():
                data, target = data.cuda(), target.cuda()

            logits = model(data)
            batch_loss = loss_fn(logits, target)
            total_loss += batch_loss.item() * data.size(0)
            predictions = logits.argmax(dim=1)
            correct += (predictions == target).sum().item()
            total += data.size(0)

    return {
        "loss": total_loss / total,
        "accuracy": correct / total,
        "correct": correct,
        "total": total,
    }


def train_experiment(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    data_loaders,
    epochs: int,
    checkpoint_path: Path,
    start_epoch: int = 1,
    history: list[EpochMetrics] | None = None,
    best_valid: float | None = None,
) -> list[EpochMetrics]:
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )
    metrics = [] if history is None else history
    if checkpoint_path.exists() and best_valid is None:
        checkpoint_path.unlink()

    for epoch in range(start_epoch, start_epoch + epochs):
        train_loss = train_one_epoch(data_loaders["train"], model, optimizer, loss_fn)
        valid_loss = valid_one_epoch(data_loaders["valid"], model, loss_fn)
        metrics.append(
            EpochMetrics(
                epoch=epoch,
                learning_rate=optimizer.param_groups[0]["lr"],
                train_loss=train_loss,
                valid_loss=valid_loss,
            )
        )

        if best_valid is None or best_valid == float("inf") or (best_valid - valid_loss) / best_valid > 0.01:
            torch.save(model.state_dict(), checkpoint_path)
            best_valid = valid_loss
        elif best_valid is None:
            best_valid = valid_loss

        scheduler.step(valid_loss)

    return metrics


def export_predictor(model: nn.Module, export_path: Path, class_names: list[str]) -> None:
    mean, std = compute_mean_and_std()
    predictor = Predictor(model.cpu(), class_names, mean, std).cpu()
    scripted_predictor = torch.jit.script(predictor)
    export_path.parent.mkdir(parents=True, exist_ok=True)
    scripted_predictor.save(str(export_path))


def run_scratch() -> dict:
    data_loaders = get_data_loaders(batch_size=64, valid_size=0.2, num_workers=0)
    model = MyModel(num_classes=50, dropout=0.35)
    loss_fn = get_loss()
    optimizer = get_optimizer(
        model,
        optimizer="adam",
        learning_rate=7e-4,
        weight_decay=0.005,
    )

    checkpoint_path = CHECKPOINTS / "best_val_loss.pt"
    history = train_experiment(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        data_loaders=data_loaders,
        epochs=20,
        checkpoint_path=checkpoint_path,
    )

    best_model = MyModel(num_classes=50, dropout=0.35)
    best_model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    test_metrics = evaluate_model(data_loaders["test"], best_model, loss_fn)
    export_predictor(best_model, CHECKPOINTS / "original_exported.pt", data_loaders["train"].dataset.classes)

    return {
        "name": "scratch",
        "params": {
            "batch_size": 64,
            "dropout": 0.35,
            "learning_rate": 7e-4,
            "weight_decay": 0.005,
            "epochs": 20,
        },
        "history": [asdict(item) for item in history],
        "test": test_metrics,
    }


def run_transfer() -> dict:
    data_loaders = get_data_loaders(batch_size=64, valid_size=0.2, num_workers=0)
    model = get_model_transfer_learning("resnet18", n_classes=50)
    loss_fn = get_loss()

    checkpoint_path = CHECKPOINTS / "model_transfer.pt"

    history: list[EpochMetrics] = []
    optimizer = get_optimizer(
        model,
        optimizer="adam",
        learning_rate=3e-4,
        weight_decay=0.01,
    )
    history = train_experiment(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        data_loaders=data_loaders,
        epochs=10,
        checkpoint_path=checkpoint_path,
        history=history,
    )
    best_valid = min(item.valid_loss for item in history)

    for name, param in model.named_parameters():
        if name.startswith("layer4") or name.startswith("fc"):
            param.requires_grad = True

    optimizer = torch.optim.Adam(
        (param for param in model.parameters() if param.requires_grad),
        lr=1e-4,
        weight_decay=0.001,
    )
    history = train_experiment(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        data_loaders=data_loaders,
        epochs=5,
        checkpoint_path=checkpoint_path,
        start_epoch=len(history) + 1,
        history=history,
        best_valid=best_valid,
    )

    best_model = get_model_transfer_learning("resnet18", n_classes=50)
    best_model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    test_metrics = evaluate_model(data_loaders["test"], best_model, loss_fn)
    export_predictor(best_model, CHECKPOINTS / "transfer_exported.pt", data_loaders["train"].dataset.classes)

    return {
        "name": "transfer",
        "params": {
            "batch_size": 64,
            "head_learning_rate": 3e-4,
            "head_weight_decay": 0.01,
            "finetune_learning_rate": 1e-4,
            "finetune_weight_decay": 0.001,
            "epochs_head": 10,
            "epochs_finetune": 5,
        },
        "history": [asdict(item) for item in history],
        "test": test_metrics,
    }


def run_retrieval_demo(sample_image: Path) -> list[dict[str, str | float]]:
    mean, std = compute_mean_and_std()
    model = get_model_transfer_learning("resnet18", n_classes=50)
    model.load_state_dict(torch.load(CHECKPOINTS / "model_transfer.pt", map_location="cpu"))
    data_root = Path(get_data_location())
    return retrieve_similar_images(
        model=model,
        query_image_path=sample_image,
        dataset_root=data_root,
        mean=mean,
        std=std,
        top_k=5,
        cache_path=CHECKPOINTS / "retrieval_index.pt",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["scratch", "transfer", "all"],
        default="all",
    )
    args = parser.parse_args()

    ROOT.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    RETRIEVAL_DIR.mkdir(parents=True, exist_ok=True)

    set_seed()
    setup_env()

    results = {}
    if args.mode in {"scratch", "all"}:
        results["scratch"] = run_scratch()
    if args.mode in {"transfer", "all"}:
        results["transfer"] = run_transfer()

    for name, payload in results.items():
        output_path = METRICS_DIR / f"{name}.json"
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
