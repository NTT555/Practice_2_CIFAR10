"""M01 · Tải CIFAR-10 và chia train/validation."""

from __future__ import annotations

from sklearn.model_selection import train_test_split
from torchvision.datasets import CIFAR10

import config as cfg

def load_dataset() -> tuple[CIFAR10, CIFAR10]:
    """Tải vào config.DATA_DIR và trả (train_gốc, test_gốc) chưa áp dụng transform.

    Giữ nguyên thứ tự 50.000 và 10.000 mẫu. Đối chiếu classes với config.CLASS_NAMES.
    """
     # Keep raw images unchanged for downstream preprocessing.
    train_dataset = CIFAR10(
        root=cfg.DATA_DIR,
        train=True,
        download=True,
        transform=None,
    )

    test_dataset = CIFAR10(
        root=cfg.DATA_DIR,
        train=False,
        download=True,
        transform=None,
    )

    # Prevent label mismatches across shared modules.
    if (
        tuple(train_dataset.classes) != cfg.CLASS_NAMES
        or tuple(test_dataset.classes) != cfg.CLASS_NAMES
    ):
        raise ValueError("CIFAR-10 class order does not match config.CLASS_NAMES.")

    return train_dataset, test_dataset


def split_dataset(dataset: CIFAR10) -> tuple[list[int], list[int]]:
    """Nhận train_gốc. Trả (train_idx, val_idx) theo chỉ số của tập gốc.

    Chia phân tầng theo dataset.targets với config.VAL_RATIO và config.SEED.
    Hai danh sách phải rời nhau và bao phủ toàn bộ train_gốc.
    """
    indices = list(range(len(dataset)))

    # Preserve class proportions and reproduce the split across experiments.
    train_idx, val_idx = train_test_split(
        indices,
        test_size=cfg.VAL_RATIO,
        random_state=cfg.SEED,
        shuffle=True,
        stratify=dataset.targets,
    )

    return train_idx, val_idx
