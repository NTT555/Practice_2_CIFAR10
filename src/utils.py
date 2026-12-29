"""M06 · Tái lập kết quả, ghi TensorBoard và trao đổi checkpoint."""

from __future__ import annotations

import random
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

import config as cfg
from config import CheckpointMetadata, ExperimentID

if TYPE_CHECKING:
    from torch.nn import Module
    from torch.utils.tensorboard import SummaryWriter


def set_seed(seed: int) -> None:
    """Đặt seed cho random, NumPy và PyTorch (CPU và CUDA nếu có)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_writer(experiment_id: ExperimentID) -> SummaryWriter:
    """Tạo writer tại config.LOG_DIR / experiment_id. Bên gọi chịu trách nhiệm đóng."""
    from torch.utils.tensorboard import SummaryWriter

    return SummaryWriter(log_dir=str(cfg.LOG_DIR / experiment_id))


def save_checkpoint(model: Module, path: Path, metadata: CheckpointMetadata) -> None:
    """Tạo thư mục cha nếu cần và lưu hai khóa model_state_dict và metadata.

    model_state_dict lấy từ model.state_dict(). metadata là dict theo config.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "metadata": metadata}, path)


def load_checkpoint(path: Path, device: str) -> tuple[Module, CheckpointMetadata]:
    """Trả (model, metadata) từ tệp do save_checkpoint ghi.

    Nạp với map_location=device và weights_only=True. Dùng build_model với
    strategy trong metadata và pretrained=False, nạp state_dict, chuyển model
    sang device và bật eval trước khi trả về.
    """
    from src.model import build_model

    checkpoint = torch.load(path, map_location=device, weights_only=True)
    metadata = checkpoint["metadata"]
    model = build_model(strategy=metadata["strategy"], pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, metadata
