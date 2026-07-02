from __future__ import annotations

from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms


def build_inference_transform(mean: torch.Tensor, std: torch.Tensor) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean.tolist(), std.tolist()),
        ]
    )


def _get_feature_backbone(model: nn.Module) -> nn.Module:
    if hasattr(model, "extract_features"):
        return model

    if hasattr(model, "fc"):
        layers = list(model.children())[:-1]
        return nn.Sequential(*layers, nn.Flatten())

    raise ValueError("Model does not expose a supported penultimate feature interface")


def _encode_batch(model: nn.Module, batch: torch.Tensor) -> torch.Tensor:
    backbone = _get_feature_backbone(model)
    if hasattr(model, "extract_features"):
        features = backbone.extract_features(batch)  # type: ignore[attr-defined]
    else:
        features = backbone(batch)
    return F.normalize(features, dim=1)


def _list_dataset_images(dataset_root: Path) -> list[Path]:
    return sorted(
        path
        for path in dataset_root.rglob("*")
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )


def build_feature_index(
    model: nn.Module,
    dataset_root: str | Path,
    mean: torch.Tensor,
    std: torch.Tensor,
    batch_size: int = 32,
    cache_path: str | Path | None = None,
) -> tuple[list[str], torch.Tensor]:
    dataset_root = Path(dataset_root)
    cache = Path(cache_path) if cache_path else None
    if cache and cache.exists():
        payload = torch.load(cache, map_location="cpu")
        return payload["paths"], payload["features"]

    transform = build_inference_transform(mean, std)
    image_paths = _list_dataset_images(dataset_root)
    model = model.eval().cpu()

    features = []
    for start in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[start : start + batch_size]
        batch = torch.stack([transform(Image.open(path).convert("RGB")) for path in batch_paths])
        with torch.no_grad():
            features.append(_encode_batch(model, batch))

    feature_tensor = torch.cat(features, dim=0)

    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"paths": [str(path) for path in image_paths], "features": feature_tensor}, cache)

    return [str(path) for path in image_paths], feature_tensor


def retrieve_similar_images(
    model: nn.Module,
    query_image_path: str | Path,
    dataset_root: str | Path,
    mean: torch.Tensor,
    std: torch.Tensor,
    top_k: int = 5,
    cache_path: str | Path | None = None,
) -> list[dict[str, str | float]]:
    query_image_path = Path(query_image_path)
    dataset_root = Path(dataset_root)
    transform = build_inference_transform(mean, std)

    paths, feature_index = build_feature_index(
        model=model,
        dataset_root=dataset_root,
        mean=mean,
        std=std,
        cache_path=cache_path,
    )

    query = transform(Image.open(query_image_path).convert("RGB")).unsqueeze(0)
    model = model.eval().cpu()
    with torch.no_grad():
        query_features = _encode_batch(model, query)

    similarities = torch.matmul(query_features, feature_index.T).squeeze(0)
    top_scores, top_indices = torch.topk(similarities, k=min(top_k, similarities.numel()))

    matches = []
    for score, index in zip(top_scores.tolist(), top_indices.tolist()):
        match_path = Path(paths[index])
        matches.append(
            {
                "path": str(match_path),
                "label": match_path.parent.name,
                "score": float(score),
            }
        )

    return matches
