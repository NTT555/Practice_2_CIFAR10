"""ResNet18 và các chiến lược fine-tuning trên CIFAR-10."""

import torch
from torch import nn
from torch.utils.data import TensorDataset
from torchvision import models

from .dataset import CLASSES, IMAGE_SIZE, PREPROCESS

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def build_model(strategy="fc", pretrained=True, device=DEVICE):
    """Tạo ResNet18 nhận ảnh RGB float32 [B, 3, H, W] và trả logits [B, 10].

    Chiến lược fc chỉ cho phép cập nhật lớp cuối. Với layer4 hoặc layer3,
    có thể cập nhật từ stage tương ứng đến cuối mạng.
    """
    if strategy not in ("fc", "layer4", "layer3"):
        raise ValueError(f"Chiến lược không hợp lệ: {strategy}")
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    # Đóng băng trước khi thay fc để lớp mới vẫn nhận gradient.
    model.requires_grad_(False)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    if strategy in ("layer4", "layer3"):
        model.layer4.requires_grad_(True)
    if strategy == "layer3":
        model.layer3.requires_grad_(True)
    return model.to(device)


def count_parameters(model):
    """Trả tổng số tham số, số được phép cập nhật và số bị đóng băng."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable, total - trainable


def save_model(model, path, metadata):
    """Lưu trọng số ResNet18 cùng thứ tự nhãn, tiền xử lý và cấu hình huấn luyện."""
    meta = dict(metadata, model="resnet18", classes=CLASSES, preprocess=PREPROCESS)
    # Giữ checkpoint trước nếu quá trình ghi file mới bị gián đoạn.
    temp = path.with_suffix(".tmp")
    torch.save({"model_state_dict": model.state_dict(), "metadata": meta}, temp)
    temp.replace(path)


def load_model(path, expected_run=None, device=DEVICE):
    """Nạp checkpoint ResNet18 và trả mô hình ở chế độ đánh giá."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    meta = checkpoint["metadata"]
    if expected_run and meta.get("experiment_id") != expected_run:
        raise ValueError("Checkpoint không thuộc lượt đã chọn.")
    # EXP05 gốc có image_size nhưng thiếu classes và preprocess.
    if meta.get("image_size", IMAGE_SIZE) != IMAGE_SIZE:
        raise ValueError("Kích thước ảnh không khớp checkpoint.")
    if tuple(meta.get("classes", CLASSES)) != CLASSES or meta.get("preprocess", PREPROCESS) != PREPROCESS:
        raise ValueError("Nhãn hoặc tiền xử lý không khớp checkpoint.")
    model = build_model(meta["strategy"], pretrained=False, device=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval()


@torch.no_grad()
def extract_features(backbone, loader):
    """Trích đặc trưng từ ảnh [B, 3, H, W], trả đặc trưng [N, D] và nhãn [N] trên CPU."""
    backbone.eval()
    device = next(backbone.parameters()).device
    vectors, labels = [], []
    for images, targets in loader:
        vectors.append(backbone(images.to(device)).cpu())
        labels.append(targets)
    return TensorDataset(torch.cat(vectors), torch.cat(labels))
