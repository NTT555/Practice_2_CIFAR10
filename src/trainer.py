"""M04 · Huấn luyện và chọn epoch tốt nhất trên validation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from config import Experiment, ExperimentResult

if TYPE_CHECKING:
    from torch.nn import Module
    from torch.optim import Optimizer
    from torch.utils.data import DataLoader


def train_one_epoch(
    model: Module, loader: DataLoader, criterion: Module, optimizer: Optimizer, device: str
) -> tuple[float, float]:
    """Cập nhật model một epoch. Trả (loss trung bình mỗi ảnh, accuracy từ 0 đến 1).

    Dùng chế độ train cho phần học và giữ BatchNorm ở phần đóng băng trong chế độ eval.
    """
    ...


def validate(
    model: Module, loader: DataLoader, criterion: Module, device: str
) -> tuple[float, float]:
    """Trả (loss trung bình mỗi ảnh, accuracy từ 0 đến 1) ở chế độ eval, tắt gradient."""
    ...


def fit(
    model: Module, train_loader: DataLoader, val_loader: DataLoader, experiment: Experiment
) -> ExperimentResult:
    """Chạy một thí nghiệm trên config.DEVICE và trả một dòng cho RESULTS_CSV.

    Dùng CrossEntropyLoss và cùng loại optimizer cho mọi lần chạy. Ghi loss,
    accuracy của train/val và learning rate theo epoch qua create_writer rồi đóng writer.
    Gọi save_checkpoint với CheckpointMetadata tại MODEL_DIR / "<experiment_id>.pth"
    khi val_accuracy tăng hoặc bằng nhau và val_loss giảm. Trả chỉ số tại epoch
    được chọn và tổng thời gian chạy. Không đánh giá test ở đây.
    """
    ...
