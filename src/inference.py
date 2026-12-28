"""M06 · Dự đoán một ảnh mới bằng checkpoint đã chọn."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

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
    ...
