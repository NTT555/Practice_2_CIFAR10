"""M06 · Tái lập kết quả, ghi TensorBoard và trao đổi checkpoint."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from config import CheckpointMetadata, ExperimentID

if TYPE_CHECKING:
    from torch.nn import Module
    from torch.utils.tensorboard import SummaryWriter


def set_seed(seed: int) -> None:
    """Đặt seed cho random, NumPy và PyTorch (CPU và CUDA nếu có)."""
    ...


def create_writer(experiment_id: ExperimentID) -> SummaryWriter:
    """Tạo writer tại config.LOG_DIR / experiment_id. Bên gọi chịu trách nhiệm đóng."""
    ...


def save_checkpoint(model: Module, path: Path, metadata: CheckpointMetadata) -> None:
    """Tạo thư mục cha nếu cần và lưu hai khóa model_state_dict và metadata.

    model_state_dict lấy từ model.state_dict(). metadata là dict theo config.
    """
    ...


def load_checkpoint(path: Path, device: str) -> tuple[Module, CheckpointMetadata]:
    """Trả (model, metadata) từ tệp do save_checkpoint ghi.

    Nạp với map_location=device và weights_only=True. Dùng build_model với
    strategy trong metadata và pretrained=False, nạp state_dict, chuyển model
    sang device và bật eval trước khi trả về.
    """
    ...
