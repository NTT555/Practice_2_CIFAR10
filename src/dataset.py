"""Dữ liệu CIFAR-10 và phép biến đổi dùng chung cho huấn luyện, kiểm thử và dự đoán."""

from copy import copy
from pathlib import Path

import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
PREPROCESS = dict(size=224, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))

IMAGE_SIZE = PREPROCESS["size"]
resize = transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))
normalize = transforms.Normalize(PREPROCESS["mean"], PREPROCESS["std"])
train_transform = transforms.Compose([
    resize,
    transforms.RandomCrop(IMAGE_SIZE, padding=IMAGE_SIZE // 8, padding_mode="reflect"),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    normalize,
])
eval_transform = transforms.Compose([resize, transforms.ToTensor(), normalize])


def load_data(data=ROOT / "data/raw"):
    """Chia phân tầng tập train gốc theo tỷ lệ 90/10 và giữ nguyên tập test.

    Trả về train, validation và test. Mỗi mẫu gồm ảnh float32 [3, 224, 224]
    và chỉ số lớp từ 0 đến 9.
    """
    train = datasets.CIFAR10(data, train=True, transform=train_transform, download=True)
    test = datasets.CIFAR10(data, train=False, transform=eval_transform, download=True)
    if tuple(train.classes) != CLASSES or tuple(test.classes) != CLASSES:
        raise ValueError("Thứ tự nhãn không khớp CIFAR-10.")

    # Tách transform để tắt augmentation trên validation mà không cần sao chép ảnh.
    val = copy(train)
    val.transform = eval_transform
    train_ids, val_ids = train_test_split(
        range(len(train)), test_size=0.1, random_state=SEED, stratify=train.targets
    )
    return Subset(train, train_ids), Subset(val, val_ids), test


def get_dataloaders(train, val, batch_size):
    """Tạo hai DataLoader cho ảnh [B, 3, H, W] hoặc đặc trưng [B, D] và nhãn long [B]."""
    # Generator riêng giúp thứ tự ảnh không phụ thuộc vào việc khởi tạo model.
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train, batch_size, shuffle=True, generator=generator)
    return train_loader, DataLoader(val, batch_size)


def sample_loader(split, n, batch_size=32):
    """Lấy mẫu phân tầng và dùng cùng transform cố định cho các backbone."""
    dataset = copy(split.dataset)
    dataset.transform = eval_transform
    labels = [dataset.targets[i] for i in split.indices]
    ids, _ = train_test_split(split.indices, train_size=n, random_state=SEED, stratify=labels)
    return DataLoader(Subset(dataset, ids), batch_size)
