"""M04 · Huấn luyện và chọn epoch tốt nhất trên validation."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import torch
from torch import nn

import config as cfg
from config import CheckpointMetadata, Experiment, ExperimentResult
from src.utils import create_writer, save_checkpoint

if TYPE_CHECKING:
    from torch.nn import Module
    from torch.optim import Optimizer
    from torch.utils.data import DataLoader


def make_optimizer(model: Module, learning_rate: float) -> Optimizer:
    # Use the same optimizer and decay across all five comparisons.
    params = (p for p in model.parameters() if p.requires_grad)
    return torch.optim.AdamW(params, lr=learning_rate, weight_decay=0.01)


def _run_epoch(model, loader, criterion, device, optimizer=None):
    """Dùng chung cách tính chỉ số cho hai tập. Chỉ train có optimizer."""
    training = optimizer is not None
    if training:
        model.train()
        # requires_grad alone does not freeze BatchNorm running statistics.
        for layer in model.modules():
            if isinstance(layer, nn.BatchNorm2d) and not any(
                p.requires_grad for p in layer.parameters()
            ):
                layer.eval()
    else:
        model.eval()

    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, labels)
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError("Loss NaN hoặc vô hạn. Kiểm tra dữ liệu và LR.")

            if training:
                loss.backward()
                optimizer.step()

            # CrossEntropyLoss returns a mean. Weight by the actual batch size.
            n = labels.size(0)
            total_loss += value * n
            correct += (logits.detach().argmax(dim=1) == labels).sum().item()
            count += n

    if count == 0:
        raise ValueError("DataLoader rỗng.")
    return total_loss / count, correct / count


def train_one_epoch(
    model: Module, loader: DataLoader, criterion: Module, optimizer: Optimizer, device: str
) -> tuple[float, float]:
    """Cập nhật trọng số, trả loss trung bình mỗi ảnh và accuracy từ 0 đến 1."""
    return _run_epoch(model, loader, criterion, device, optimizer)


def validate(
    model: Module, loader: DataLoader, criterion: Module, device: str
) -> tuple[float, float]:
    """Đo loss và accuracy ở chế độ eval, tắt gradient."""
    return _run_epoch(model, loader, criterion, device)


def selection_key(row):
    """max() ưu tiên accuracy cao, sau đó ưu tiên loss thấp."""
    return row["val_accuracy"], -row["val_loss"]


def atomic_checkpoint(model: Module, path: Path, metadata: CheckpointMetadata):
    # Keep the last good checkpoint if writing the new file is interrupted.
    temporary = path.with_name(path.stem + ".tmp.pth")
    save_checkpoint(model, temporary, metadata)
    temporary.replace(path)


def fit(
    model: Module, train_loader: DataLoader, val_loader: DataLoader, experiment: Experiment
) -> ExperimentResult:
    """Chạy một thí nghiệm. Mọi chỉ số trả về thuộc cùng một epoch tốt nhất."""
    run = experiment["experiment_id"]
    if experiment["epochs"] < 1:
        raise ValueError("Số epoch phải lớn hơn 0.")
    start = perf_counter()
    model.to(cfg.DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = make_optimizer(model, experiment["learning_rate"])
    path = cfg.MODEL_DIR / f"{run}.pth"
    log_dir = cfg.LOG_DIR / run
    log_dir.mkdir(parents=True, exist_ok=True)
    best = None
    writer = create_writer(run)
    try:
        with (log_dir / "epochs.csv").open("w", newline="", encoding="utf-8") as log:
            history = csv.writer(log)
            history.writerow(["epoch", "train_loss", "train_accuracy", "val_loss",
                              "val_accuracy", "learning_rate"])
            for epoch in range(1, experiment["epochs"] + 1):
                train_loss, train_acc = train_one_epoch(
                    model, train_loader, criterion, optimizer, cfg.DEVICE
                )
                val_loss, val_acc = validate(model, val_loader, criterion, cfg.DEVICE)
                lr = optimizer.param_groups[0]["lr"]
                for tag, value in [
                    ("Loss/train", train_loss), ("Loss/val", val_loss),
                    ("Accuracy/train", train_acc), ("Accuracy/val", val_acc),
                    ("Learning_rate", lr),
                ]:
                    writer.add_scalar(tag, value, epoch)
                writer.flush()
                history.writerow([epoch, train_loss, train_acc, val_loss, val_acc, lr])
                log.flush()

                current = CheckpointMetadata(
                    **experiment, best_epoch=epoch, train_loss=train_loss,
                    train_accuracy=train_acc, val_loss=val_loss, val_accuracy=val_acc,
                )
                improved = best is None or selection_key(current) > selection_key(best)
                if improved:
                    atomic_checkpoint(model, path, current)
                    best = current
                print(
                    f"{run} | epoch {epoch:02d}/{experiment['epochs']} | "
                    f"train loss {train_loss:.4f} acc {train_acc:.2%} | "
                    f"val loss {val_loss:.4f} acc {val_acc:.2%} | lr {lr:g}"
                    + (" | saved" if improved else ""), flush=True,
                )
    finally:
        writer.close()

    return ExperimentResult(
        **best, training_time_s=round(perf_counter() - start, 3),
        checkpoint_path=path.relative_to(cfg.ROOT_DIR).as_posix(),
    )
