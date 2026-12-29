"""M06 · Dự đoán một ảnh mới bằng checkpoint đã chọn."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
from PIL import Image

from config import CLASS_NAMES

if TYPE_CHECKING:
    from torch.nn import Module
    from torchvision.transforms import Compose


def predict_image(
    model: Module, image_path: Path, transform: Compose, device: str
) -> tuple[str, float]:
    """Trả (tên lớp theo CLASS_NAMES, xác suất softmax cao nhất từ 0 đến 1).

    Đọc ảnh RGB, dùng eval_transform của M02 và thêm chiều batch.
    Chạy model ở chế độ eval và tắt gradient.
    """
    with Image.open(image_path) as image:
        batch = transform(image.convert("RGB")).unsqueeze(0).to(device)

    model.eval()
    with torch.inference_mode():
        probabilities = model(batch).softmax(dim=1)
        confidence, index = probabilities.max(dim=1)
    return CLASS_NAMES[index.item()], confidence.item()
