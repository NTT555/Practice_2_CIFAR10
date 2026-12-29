"""M02 · Chuẩn hóa ảnh và tạo DataLoader."""

from __future__ import annotations

from copy import copy

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.transforms import Compose

import config as cfg
from src.dataset import load_dataset, split_dataset


def get_transforms() -> tuple[Compose, Compose]:
    """Trả (train_transform, eval_transform) nhận ảnh PIL RGB.

    Đầu ra float32 [3, IMAGE_SIZE, IMAGE_SIZE], chuẩn hóa theo IMAGE_MEAN và
    IMAGE_STD. Chỉ train dùng augmentation ngẫu nhiên. Val, test và demo dùng eval.
    """
    # A fixed square size also lets non-square demo images match the model input.
    resize = transforms.Resize((cfg.IMAGE_SIZE, cfg.IMAGE_SIZE))

    # The pretrained backbone expects the input statistics it was trained with.
    to_normalized_tensor = [
        transforms.ToTensor(),
        transforms.Normalize(cfg.IMAGE_MEAN, cfg.IMAGE_STD),
    ]

    train_transform = Compose([
        resize,
        # One eighth equals the common 4-pixel shift on 32x32 CIFAR-10 images.
        # Reflection avoids black borders that never appear in validation images.
        transforms.RandomCrop(
            cfg.IMAGE_SIZE,
            padding=cfg.IMAGE_SIZE // 8,
            padding_mode="reflect",
        ),
        # Horizontal flips keep all 10 labels valid, unlike vertical flips.
        transforms.RandomHorizontalFlip(),
        *to_normalized_tensor,
    ])
    eval_transform = Compose([resize, *to_normalized_tensor])

    return train_transform, eval_transform


def get_dataloaders(batch_size: int) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Trả (train_loader, val_loader, test_loader) từ load_dataset và split_dataset.

    Dùng NUM_WORKERS. Tách transform của hai tập con để tránh ghi đè lẫn nhau.
    Mỗi batch gồm ảnh float32 [B, 3, H, W] và nhãn int64 [B]. Chỉ shuffle train.
    Val và test giữ đủ mẫu, đúng thứ tự để M05 tra lại ảnh theo chỉ số.
    """
    train_transform, eval_transform = get_transforms()
    train_dataset, test_dataset = load_dataset()
    train_idx, val_idx = split_dataset(train_dataset)

    # Subsets of one dataset share its transform, so validation needs its own
    # copy. A shallow copy avoids duplicating the image array in memory.
    val_dataset = copy(train_dataset)
    train_dataset.transform = train_transform
    val_dataset.transform = eval_transform
    test_dataset.transform = eval_transform

    # A dedicated generator keeps the sample order identical across experiments,
    # regardless of random numbers consumed while building the model.
    generator = torch.Generator().manual_seed(cfg.SEED)

    # Pinned memory only speeds up transfers to a GPU.
    loader_options = {
        "batch_size": batch_size,
        "num_workers": cfg.NUM_WORKERS,
        "pin_memory": cfg.DEVICE == "cuda",
    }

    train_loader = DataLoader(
        Subset(train_dataset, train_idx),
        shuffle=True,
        generator=generator,
        **loader_options,
    )
    val_loader = DataLoader(
        Subset(val_dataset, val_idx), shuffle=False, **loader_options
    )
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_options)

    return train_loader, val_loader, test_loader
