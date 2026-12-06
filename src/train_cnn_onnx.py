"""Train a high-accuracy MobileNetV2 Mask Classifier on real face-mask images
and export it to ONNX for zero-dependency OpenCV DNN inference.

Designed to run inside the trainer venv (with PyTorch & torchvision) against
the real-world dataset from chandrikadeb7/Face-Mask-Detection.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class FaceMaskDataset(Dataset):
    """Dataset of (image_path, label) pairs where 0=NO MASK, 1=MASK."""

    def __init__(self, samples: list[tuple[Path, int]], transform: transforms.Compose) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        with Image.open(path) as img:
            if img.mode in ("P", "LA"):
                img = img.convert("RGBA")
            rgb = img.convert("RGB")
            tensor = self.transform(rgb)
        return tensor, label


class NormalizedMobileNetV2(nn.Module):
    """Self-contained MobileNetV2 taking 0..255 float32 RGB and returning softmax probs."""

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, x_rgb_255: torch.Tensor) -> torch.Tensor:
        x = (x_rgb_255 / 255.0 - self.mean) / self.std
        logits = self.backbone(x)
        return torch.softmax(logits, dim=1)


def collect_samples(dataset_dir: Path) -> tuple[list[tuple[Path, int]], dict[str, int]]:
    """Collect real image paths for without_mask (0) and with_mask (1)."""
    without_dir = dataset_dir / "without_mask"
    with_dir = dataset_dir / "with_mask"

    samples: list[tuple[Path, int]] = []
    counts = {"without_mask": 0, "with_mask": 0}

    for path in sorted(without_dir.iterdir()):
        if path.suffix.lower() in VALID_EXTS:
            samples.append((path, 0))
            counts["without_mask"] += 1

    for path in sorted(with_dir.iterdir()):
        if path.suffix.lower() in VALID_EXTS:
            samples.append((path, 1))
            counts["with_mask"] += 1

    return samples, counts


def build_backbone() -> nn.Module:
    """Create MobileNetV2 with fine-tunable upper layers and 2-class head."""
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    for idx, layer in enumerate(model.features):
        requires_grad = idx >= 14
        for p in layer.parameters():
            p.requires_grad = requires_grad

    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(model.last_channel, 128),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.3),
        nn.Linear(128, 2),
    )
    return model


def train_and_export(
    dataset_dir: Path,
    onnx_path: Path,
    metadata_path: Path,
    epochs: int = 3,
    batch_size: int = 64,
    lr: float = 3e-4,
) -> None:
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Using training device: {device}")

    samples, counts = collect_samples(dataset_dir)
    labels = [lbl for _, lbl in samples]
    train_samples, val_samples = train_test_split(
        samples, test_size=0.15, stratify=labels, random_state=42
    )
    print(f"Dataset loaded: {counts} | Train: {len(train_samples)} | Val: {len(val_samples)}")

    # Train directly on [0..255] tensor scale (normalization is baked into NormalizedMobileNetV2)
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.68, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.25, hue=0.04),
            transforms.PILToTensor(),
            transforms.ConvertImageDtype(torch.float32),
            transforms.Lambda(lambda t: t * 255.0),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.PILToTensor(),
            transforms.ConvertImageDtype(torch.float32),
            transforms.Lambda(lambda t: t * 255.0),
        ]
    )

    train_loader = DataLoader(
        FaceMaskDataset(train_samples, train_tf),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        FaceMaskDataset(val_samples, val_tf),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    backbone = build_backbone()
    net = NormalizedMobileNetV2(backbone).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        [p for p in net.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0
    best_state = None

    for epoch in range(1, epochs + 1):
        net.train()
        running_loss = 0.0
        for imgs, targets in train_loader:
            imgs = imgs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad()
            # Compute logits directly via backbone on normalized tensor for CrossEntropyLoss
            normed = (imgs / 255.0 - net.mean) / net.std
            logits = net.backbone(normed)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * imgs.size(0)

        scheduler.step()

        net.eval()
        val_preds: list[int] = []
        val_targets: list[int] = []
        with torch.no_grad():
            for imgs, targets in val_loader:
                probs = net(imgs.to(device))
                preds = torch.argmax(probs, dim=1).cpu().tolist()
                val_preds.extend(preds)
                val_targets.extend(targets.tolist())

        val_acc = accuracy_score(val_targets, val_preds)
        train_loss = running_loss / len(train_samples)
        print(f"Epoch {epoch}/{epochs} | train_loss={train_loss:.4f} | val_acc={val_acc:.4f}", flush=True)

        if val_acc >= best_acc:
            best_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    assert best_state is not None
    net_cpu = NormalizedMobileNetV2(build_backbone()).cpu()
    net_cpu.load_state_dict(best_state)
    net_cpu.eval()

    # Final validation evaluation with best checkpoint
    val_preds = []
    val_targets = []
    with torch.no_grad():
        for imgs, targets in val_loader:
            probs = net_cpu(imgs)
            val_preds.extend(torch.argmax(probs, dim=1).tolist())
            val_targets.extend(targets.tolist())

    cm = confusion_matrix(val_targets, val_preds, labels=[0, 1])
    acc = float(accuracy_score(val_targets, val_preds))
    prec = float(precision_score(val_targets, val_preds))
    rec = float(recall_score(val_targets, val_preds))
    f1 = float(f1_score(val_targets, val_preds))

    print("\nBest Validation Classification Report:")
    print(classification_report(val_targets, val_preds, target_names=["NO MASK", "MASK"]))
    print("Confusion matrix:\n", cm)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros((1, 3, 224, 224), dtype=torch.float32)
    torch.onnx.export(
        net_cpu,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["probs"],
        opset_version=13,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"Exported ONNX model to {onnx_path} ({onnx_path.stat().st_size / 1e6:.2f} MB)")

    metadata = {
        "model_name": "MobileNetV2 Face Mask Classifier (ONNX)",
        "architecture": "MobileNetV2 (ImageNet pretrained, fine-tuned on real dataset) + OpenCV YuNet & Caffe SSD Face Detectors",
        "reference_dataset": "chandrikadeb7/Face-Mask-Detection",
        "input_roi_size": [224, 224],
        "class_labels": {"0": "NO MASK", "1": "MASK"},
        "dataset": {
            "with_mask_samples": counts["with_mask"],
            "without_mask_samples": counts["without_mask"],
            "total_samples": len(samples),
            "train_samples": len(train_samples),
            "val_samples": len(val_samples),
        },
        "metrics": {
            "val_accuracy": round(acc, 4),
            "val_precision": round(prec, 4),
            "val_recall": round(rec, 4),
            "val_f1": round(f1, 4),
            "confusion_matrix": cm.tolist(),
        },
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("/tmp/chandrika_mask/dataset"))
    parser.add_argument("--onnx", type=Path, default=Path("models/mask_detector.onnx"))
    parser.add_argument("--metadata", type=Path, default=Path("models/model_metadata.json"))
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()
    train_and_export(args.dataset, args.onnx, args.metadata, epochs=args.epochs)
