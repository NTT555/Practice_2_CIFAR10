"""M03 · ResNet18 và ba phạm vi huấn luyện."""

from __future__ import annotations

from typing import TYPE_CHECKING

from config import Strategy

if TYPE_CHECKING:
    from torch.nn import Module


def build_model(strategy: Strategy, pretrained: bool = True) -> Module:
    """Trả ResNet18 trên CPU với fc mới cho NUM_CLASSES và logits [B, NUM_CLASSES].

    "fc" chỉ học fc. "layer4" học layer4 và fc. "layer3" học layer3, layer4 và fc.
    Dùng trọng số ImageNet khi pretrained=True. Khi False, dựng cùng kiến trúc
    mà không tải trọng số để M06 có thể nạp checkpoint.
    """
    ...


def count_parameters(model: Module) -> tuple[int, int, int]:
    """Trả (total, trainable, frozen) theo số phần tử của các tham số."""
    ...
