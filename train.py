"""Train MobileNetV3-Small classifier on the local dataset/ directory."""

import copy
import json
import os
from collections import Counter
from pathlib import Path

os.environ.setdefault("TORCH_HOME", str(Path(__file__).resolve().parent / ".cache" / "torch"))
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import datasets, transforms

from core import IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE, build_model

DATASET_DIR = Path("dataset")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "model.pt"
METRICS_PATH = MODEL_DIR / "metrics.json"


class SubsetWithTransform(Dataset):
    """Wrap an ImageFolder subset with an explicit transform pipeline."""

    def __init__(
        self,
        samples: list[tuple[str, int]],
        loader,
        transform: transforms.Compose,
    ) -> None:
        self.samples = samples
        self.loader = loader
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, target = self.samples[idx]
        image = self.loader(path)
        return self.transform(image), target


def build_transforms(img_size: int = IMG_SIZE):
    """Return train and validation transform pipelines."""
    train_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.RandomRotation(degrees=25),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
            transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_tf, val_tf


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, list[int], list[int]]:
    """Compute validation accuracy and collect ground-truth/predicted labels."""
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []

    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device)
            logits = model(images)
            preds = logits.argmax(dim=1).cpu().tolist()
            y_pred.extend(preds)
            y_true.extend(targets.tolist())

    correct = sum(int(t == p) for t, p in zip(y_true, y_pred))
    acc = correct / max(len(y_true), 1)
    return acc, y_true, y_pred


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)

    if not DATASET_DIR.exists():
        raise FileNotFoundError(f"Dataset directory not found: {DATASET_DIR.resolve()}")

    base_dataset = datasets.ImageFolder(root=str(DATASET_DIR))
    class_names = base_dataset.classes
    targets = [label for _, label in base_dataset.samples]
    indices = list(range(len(base_dataset.samples)))

    train_idx, val_idx = train_test_split(
        indices,
        test_size=0.2,
        stratify=targets,
        random_state=42,
    )

    train_samples = [base_dataset.samples[i] for i in train_idx]
    val_samples = [base_dataset.samples[i] for i in val_idx]

    train_tf, val_tf = build_transforms(IMG_SIZE)
    train_ds = SubsetWithTransform(train_samples, base_dataset.loader, train_tf)
    val_ds = SubsetWithTransform(val_samples, base_dataset.loader, val_tf)

    train_targets = [label for _, label in train_samples]
    train_counts = Counter(train_targets)
    sample_weights = [1.0 / train_counts[label] for label in train_targets]
    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True,
    )

    train_loader = DataLoader(train_ds, batch_size=32, sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | Classes ({len(class_names)}): {class_names}")
    print(f"Train samples: {len(train_ds)} | Val samples: {len(val_ds)}")

    model = build_model(num_classes=len(class_names), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    epochs = 15
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_y_true: list[int] = []
    best_y_pred: list[int] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)

        scheduler.step()
        train_loss = running_loss / max(len(train_ds), 1)
        val_acc, y_true, y_pred = evaluate(model, val_loader, device)

        marker = ""
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())
            best_y_true = y_true
            best_y_pred = y_pred
            marker = " *"

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train_loss={train_loss:.4f} | val_acc={val_acc:.4f}{marker}"
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "class_names": class_names,
            "img_size": IMG_SIZE,
            "val_acc": float(best_acc),
            "epochs": epochs,
        },
        MODEL_PATH,
    )

    total_counts = Counter(targets)
    class_counts = {name: int(total_counts[idx]) for idx, name in enumerate(class_names)}
    report = classification_report(
        best_y_true,
        best_y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(
        best_y_true,
        best_y_pred,
        labels=list(range(len(class_names))),
    ).tolist()

    metrics_payload = {
        "val_acc": float(best_acc),
        "epochs": epochs,
        "img_size": IMG_SIZE,
        "train_size": len(train_ds),
        "val_size": len(val_ds),
        "class_names": class_names,
        "class_counts": class_counts,
        "classification_report": report,
        "confusion_matrix": cm,
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"Saved best model (val_acc={best_acc:.4f}) to {MODEL_PATH}")
    print(f"Saved metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()
