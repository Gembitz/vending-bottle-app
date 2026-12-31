"""Shared model architecture, preprocessing, inference, and label helpers."""

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_MODEL_PATH = Path("models/model.pt")

_MEAN_ARR = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
_STD_ARR = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)


def get_eval_transform(img_size: int = IMG_SIZE) -> transforms.Compose:
    """Return deterministic evaluation transform preserving the full frame."""
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_model(num_classes: int, pretrained: bool = False) -> nn.Module:
    """Create MobileNetV3-Small with a custom classification head."""
    weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.mobilenet_v3_small(weights=weights)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)
    return model


def load_model(
    path: str | Path = DEFAULT_MODEL_PATH,
    device: str | torch.device | None = None,
) -> tuple[nn.Module, list[str], dict[str, Any]]:
    """Load trained checkpoint from disk and return (model, class_names, meta)."""
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found at {ckpt_path}")

    target_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    checkpoint = torch.load(ckpt_path, map_location=target_device, weights_only=False)
    class_names: list[str] = list(checkpoint["class_names"])
    img_size = int(checkpoint.get("img_size", IMG_SIZE))

    model = build_model(num_classes=len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(target_device)
    model.eval()

    meta = {
        "img_size": img_size,
        "val_acc": float(checkpoint.get("val_acc", 0.0)),
        "epochs": int(checkpoint.get("epochs", 0)),
        "device": str(target_device),
    }
    return model, class_names, meta


def _predict_tensor(
    model: nn.Module,
    tensor: torch.Tensor,
    class_names: list[str],
) -> list[tuple[str, float]]:
    """Run forward pass on a normalized (1, C, H, W) tensor and sort results."""
    device = next(model.parameters()).device
    tensor = tensor.to(device)
    with torch.inference_mode():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()

    ranked = sorted(zip(class_names, probs), key=lambda item: item[1], reverse=True)
    return [(name, float(prob)) for name, prob in ranked]


def predict(
    model: nn.Module,
    pil_img: Image.Image,
    class_names: list[str],
    img_size: int = IMG_SIZE,
) -> list[tuple[str, float]]:
    """Run inference on a PIL image and return sorted (class_name, probability) pairs."""
    rgb_img = pil_img.convert("RGB")
    tensor = get_eval_transform(img_size)(rgb_img).unsqueeze(0)
    return _predict_tensor(model, tensor, class_names)


def predict_bgr(
    model: nn.Module,
    bgr_img: np.ndarray,
    class_names: list[str],
    img_size: int = IMG_SIZE,
) -> list[tuple[str, float]]:
    """Fast inference directly from an OpenCV BGR array without PIL roundtrip."""
    resized = cv2.resize(bgr_img, (img_size, img_size), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    normalized = (rgb - _MEAN_ARR) / _STD_ARR
    chw = np.transpose(normalized, (2, 0, 1))
    tensor = torch.from_numpy(np.ascontiguousarray(chw)).unsqueeze(0)
    return _predict_tensor(model, tensor, class_names)


def describe(class_name: str) -> tuple[str, str]:
    """Map dataset folder class name to Indonesian display (group, detail)."""
    if class_name == "Can":
        return "Kaleng", "Kemasan logam / aluminium"
    if class_name == "Reject":
        return "Kosong", "tidak ada objek"
    if class_name.startswith("Bottle_"):
        volume = class_name.split("_", 1)[1].replace("cl", " cl")
        return "Botol", volume
    return class_name, ""
