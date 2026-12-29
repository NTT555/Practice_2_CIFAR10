"""M03 · ResNet18 và ba phạm vi huấn luyện."""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch import nn
from torchvision import models

from config import Strategy, NUM_CLASSES

if TYPE_CHECKING:
    from torch.nn import Module


def build_model(strategy: Strategy, pretrained: bool = True) -> Module:
    """Trả ResNet18 trên CPU với fc mới cho NUM_CLASSES và logits [B, NUM_CLASSES].

    "fc" chỉ học fc. "layer4" học layer4 và fc. "layer3" học layer3, layer4 và fc.
    Dùng trọng số ImageNet khi pretrained=True. Khi False, dựng cùng kiến trúc
    mà không tải trọng số để M06 có thể nạp checkpoint.
    """
    if strategy not in ("fc", "layer4", "layer3"):
        raise ValueError(f"Invalid strategy: {strategy}")

    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)

    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)

    # Preserve pretrained features.
    for param in model.parameters():
        param.requires_grad = False

    # Train the new classifier.
    for param in model.fc.parameters():
        param.requires_grad = True

    # Adapt deeper features to CIFAR-10.
    if strategy in ("layer4", "layer3"):
        for param in model.layer4.parameters():
            param.requires_grad = True

    if strategy == "layer3":
        for param in model.layer3.parameters():
            param.requires_grad = True

    return model


def count_parameters(model: Module) -> tuple[int, int, int]:
    """Trả (total, trainable, frozen) theo số phần tử của các tham số."""
    total = sum(p.numel() for p in model.parameters())

    trainable = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    frozen = total - trainable

    return total, trainable, frozen