"""M05 · Trả Figure để Notebook 05 hiển thị hoặc lưu vào config.FIGURE_DIR."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from torchvision.datasets import CIFAR10


def plot_confusion_matrix(y_true: list[int], y_pred: list[int]) -> Figure:
    """Vẽ ma trận đếm theo CLASS_NAMES, hàng là nhãn thật, cột là dự đoán."""
    ...


def plot_misclassified(
    dataset: CIFAR10, indices: list[int], y_true: list[int], y_pred: list[int]
) -> Figure:
    """Nhận test gốc chưa transform và ba danh sách từ evaluate_model.

    Với mỗi i dự đoán sai được chọn, hiển thị ảnh dataset[indices[i]]
    cùng tên lớp thật và lớp dự đoán tương ứng.
    """
    ...
