"""M02 · Chuẩn hóa ảnh và tạo DataLoader."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch.utils.data import DataLoader
    from torchvision.transforms import Compose


def get_transforms() -> tuple[Compose, Compose]:
    """Trả (train_transform, eval_transform) nhận ảnh PIL RGB.

    Đầu ra float32 [3, IMAGE_SIZE, IMAGE_SIZE], chuẩn hóa theo IMAGE_MEAN và
    IMAGE_STD. Chỉ train dùng augmentation ngẫu nhiên. Val, test và demo dùng eval.
    """
    ...


def get_dataloaders(batch_size: int) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Trả (train_loader, val_loader, test_loader) từ load_dataset và split_dataset.

    Dùng NUM_WORKERS. Tách transform của hai tập con để tránh ghi đè lẫn nhau.
    Mỗi batch gồm ảnh float32 [B, 3, H, W] và nhãn int64 [B]. Chỉ shuffle train.
    Val và test giữ đủ mẫu, đúng thứ tự để M05 tra lại ảnh theo chỉ số.
    """
    ...
