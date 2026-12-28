"""M01 · Tải CIFAR-10 và chia train/validation."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torchvision.datasets import CIFAR10


def load_dataset() -> tuple[CIFAR10, CIFAR10]:
    """Tải vào config.DATA_DIR và trả (train_gốc, test_gốc) chưa áp dụng transform.

    Giữ nguyên thứ tự 50.000 và 10.000 mẫu. Đối chiếu classes với config.CLASS_NAMES.
    """
    ...


def split_dataset(dataset: CIFAR10) -> tuple[list[int], list[int]]:
    """Nhận train_gốc. Trả (train_idx, val_idx) theo chỉ số của tập gốc.

    Chia phân tầng theo dataset.targets với config.VAL_RATIO và config.SEED.
    Hai danh sách phải rời nhau và bao phủ toàn bộ train_gốc.
    """
    ...
