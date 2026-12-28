"""M05 · Đánh giá một lần trên tập test sau khi đã chọn checkpoint."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from torch.nn import Module
    from torch.utils.data import DataLoader


class EvaluationResult(TypedDict):
    """Các chỉ số phân loại từ 0 đến 1. Ba danh sách theo cùng thứ tự ảnh."""

    loss: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    y_true: list[int]
    y_pred: list[int]
    indices: list[int]


def evaluate_model(
    model: Module, test_loader: DataLoader, device: str
) -> EvaluationResult:
    """Trả loss trung bình mỗi ảnh, accuracy, precision/recall/F1 macro và dự đoán.

    Dùng eval và tắt gradient. indices là vị trí trong test gốc theo thứ tự
    của test_loader (không shuffle). Dùng lại y_true và y_pred cho báo cáo từng lớp.
    """
    ...
