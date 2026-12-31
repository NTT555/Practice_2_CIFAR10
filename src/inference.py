"""M06 · Dự đoán một ảnh mới bằng checkpoint đã chọn."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
from PIL import Image, ImageOps

from config import CLASS_NAMES

if TYPE_CHECKING:
    from torch.nn import Module
    from torchvision.transforms import Compose


def read_rgb(image_path: Path) -> Image.Image:
    """Giữ hướng ảnh như khi xem trên điện thoại."""
    with Image.open(image_path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def predict_topk(model: Module, batch: torch.Tensor, device: str, k: int = 3) -> list[tuple[str, float]]:
    """Xếp hạng k lớp của một ảnh đã qua eval_transform, giữ điểm trên cả 10 lớp."""
    if batch.ndim != 4 or batch.shape[:2] != (1, 3):
        raise ValueError("Cần một ảnh RGB có kích thước [1, 3, H, W].")
    if not 1 <= k <= len(CLASS_NAMES):
        raise ValueError(f"k phải nằm trong khoảng 1–{len(CLASS_NAMES)}.")
    model.eval()
    with torch.inference_mode():
        probabilities = model(batch.to(device)).softmax(dim=1)[0]
        indices = probabilities.argsort(descending=True, stable=True)[:k]
        scores = probabilities[indices].tolist()
    return [(CLASS_NAMES[i], score) for i, score in zip(indices.tolist(), scores)]


def predict_image(
    model: Module, image_path: Path, transform: Compose, device: str
) -> tuple[str, float]:
    """Trả tên lớp và xác suất softmax cao nhất từ 0 đến 1."""
    batch = transform(read_rgb(image_path)).unsqueeze(0)
    return predict_topk(model, batch, device, k=1)[0]
