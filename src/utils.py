"""M06 · Tái lập kết quả, ghi TensorBoard và trao đổi checkpoint."""

from __future__ import annotations

import csv
import math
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


def read_run_history(result: cfg.ExperimentResult) -> list[dict[str, float]]:
    """Kiểm tra từng scalar TensorBoard với epochs.csv và dòng tổng kết của M04."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from src.trainer import selection_key

    run = result["experiment_id"]
    folder = cfg.LOG_DIR / run
    with (folder / "epochs.csv").open(encoding="utf-8-sig", newline="") as stream:
        history = [{key: float(value) for key, value in row.items()}
                   for row in csv.DictReader(stream)]
    steps = list(range(1, result["epochs"] + 1))
    if [row["epoch"] for row in history] != steps:
        raise ValueError(f"{run} thiếu epoch hoặc sai thứ tự.")

    tags = {
        "train_loss": "Loss/train", "val_loss": "Loss/val",
        "train_accuracy": "Accuracy/train", "val_accuracy": "Accuracy/val",
        "learning_rate": "Learning_rate",
    }
    events = EventAccumulator(str(folder)).Reload()
    for key, tag in tags.items():
        if tag not in events.Tags()["scalars"]:
            raise ValueError(f"{run} thiếu {tag} trong TensorBoard.")
        series = events.Scalars(tag)
        # TensorBoard stores scalar values as float32.
        if [event.step for event in series] != steps or any(
            not math.isclose(event.value, row[key], rel_tol=1e-6)
            for event, row in zip(series, history)
        ):
            raise ValueError(f"{run} có {tag} không khớp epochs.csv.")

    best = max(history, key=selection_key)
    if best["epoch"] != result["best_epoch"] or any(best[key] != result[key] for key in tags):
        raise ValueError(f"{run} không khớp experiment_results.csv.")
    return history
