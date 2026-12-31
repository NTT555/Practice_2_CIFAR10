"""M04 · Chạy thử một batch với --smoke. Chạy đủ EXP01–05 khi không có cờ."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, time_ns

import torch
from torch import nn

import config as cfg
from config import CheckpointMetadata, Experiment, ExperimentResult
from src.model import build_model
from src.preprocessing import get_dataloaders
from src.trainer import fit, make_optimizer, selection_key, train_one_epoch, validate
from src.utils import load_checkpoint, save_checkpoint, set_seed

COLUMNS = tuple(ExperimentResult.__annotations__)


def experiment_for(index: int, rows: list[ExperimentResult]) -> Experiment:
    """Tạo cấu hình kế tiếp chỉ từ các lượt validation đã hoàn tất."""
    strategy = ("fc", "layer4", "layer3")[index - 1] if index <= 3 else None
    lr, batch = cfg.LR1, cfg.B1
    if index in (4, 5):
        baseline = max(rows[:3], key=selection_key)
        strategy = baseline["strategy"]
        if index == 4:
            lr = cfg.LR2
        else:
            lr = max([baseline, rows[3]], key=selection_key)["learning_rate"]
            batch = cfg.B2
    return Experiment(
        experiment_id=f"EXP{index:02d}", strategy=strategy, learning_rate=lr,
        batch_size=batch, image_size=cfg.IMAGE_SIZE, epochs=cfg.EPOCHS, seed=cfg.SEED,
    )


def write_results(rows: list[ExperimentResult]):
    """Chỉ công bố dòng CSV sau khi lượt đó đã chạy đủ số epoch."""
    cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    temp = cfg.RESULTS_CSV.with_suffix(".tmp.csv")
    with temp.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(cfg.RESULTS_CSV)


def read_results() -> list[ExperimentResult]:
    """Đọc lại đúng kiểu dữ liệu và kiểm tra thứ tự, cấu hình đã chạy."""
    rows = []
    if not cfg.RESULTS_CSV.exists():
        return rows
    with cfg.RESULTS_CSV.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError("CSV không đúng tiêu đề của nhóm. Kiểm tra trước khi chạy.")
        for i, row in enumerate(reader, 1):
            if i > 5:
                raise ValueError("CSV có nhiều hơn 5 lượt.")
            for name in ("batch_size", "image_size", "epochs", "seed", "best_epoch"):
                row[name] = int(row[name])
            for name in ("learning_rate", "train_loss", "train_accuracy", "val_loss",
                         "val_accuracy", "training_time_s"):
                row[name] = float(row[name])
                if not math.isfinite(row[name]):
                    raise ValueError(f"CSV có giá trị không hợp lệ ở {name}.")
            expected = experiment_for(i, rows)
            if any(row[k] != v for k, v in expected.items()):
                raise ValueError(f"EXP{i:02d} khác cấu hình hiện tại. Hãy kiểm tra CSV.")
            if not (1 <= row["best_epoch"] <= row["epochs"]
                    and 0 <= row["train_accuracy"] <= 1 and 0 <= row["val_accuracy"] <= 1):
                raise ValueError(f"EXP{i:02d} có epoch hoặc accuracy sai.")
            rows.append(row)
    return rows


def verify_checkpoint(path: Path, row: ExperimentResult):
    """Dùng đúng hàm nạp của M06 để xác nhận checkpoint khớp CSV."""
    if not path.is_file():
        raise FileNotFoundError(f"Thiếu {path}. Kiểm tra bản lưu trước khi chạy tiếp.")
    model, meta = load_checkpoint(path, "cpu")
    if model.training or any(meta[k] != row[k] for k in CheckpointMetadata.__annotations__):
        raise ValueError(f"Checkpoint không khớp CSV tại {path}.")


def run_experiment(exp: Experiment) -> ExperimentResult:
    run = exp["experiment_id"]
    # Keep an interrupted attempt outside the active TensorBoard log tree.
    folder = cfg.LOG_DIR / run
    if folder.exists() and any(folder.iterdir()):
        archive = cfg.MODEL_DIR / "interrupted" / f"{run}-{time_ns()}"
        archive.parent.mkdir(parents=True, exist_ok=True)
        folder.rename(archive)
        print(f"{run} dở dang, chạy lại từ epoch 1. Log cũ ở {archive}.", flush=True)
    set_seed(exp["seed"])
    train_loader, val_loader, _ = get_dataloaders(exp["batch_size"])
    model = build_model(exp["strategy"]).to(cfg.DEVICE)
    print(f"{run} | {exp['strategy']} | lr={exp['learning_rate']:g} | "
          f"batch={exp['batch_size']} | {cfg.DEVICE}", flush=True)
    return fit(model, train_loader, val_loader, exp)


def main() -> list[ExperimentResult]:
    """Chạy tiếp từ thí nghiệm chưa có trong CSV. Giữ nguyên tập test cho M05."""
    rows = read_results()
    for row in rows:
        run = row["experiment_id"]
        if row["checkpoint_path"] not in (f"outputs/models/{run}.pth", "outputs/models/best.pth"):
            raise ValueError(f"Đường dẫn checkpoint không hợp lệ trong dòng {run}.")
        verify_checkpoint(cfg.ROOT_DIR / row["checkpoint_path"], row)
        print(f"{run} đã xong, checkpoint khớp CSV. Bỏ qua.", flush=True)
    for i in range(len(rows) + 1, 6):
        row = run_experiment(experiment_for(i, rows))
        verify_checkpoint(cfg.ROOT_DIR / row["checkpoint_path"], row)
        rows.append(row)
        write_results(rows)

    winner = max(rows, key=selection_key)
    source = cfg.ROOT_DIR / winner["checkpoint_path"]
    if source != cfg.BEST_MODEL_PATH:
        temp = cfg.BEST_MODEL_PATH.with_suffix(".tmp.pth")
        shutil.copyfile(source, temp)
        verify_checkpoint(temp, winner)
        temp.replace(cfg.BEST_MODEL_PATH)
        winner["checkpoint_path"] = cfg.BEST_MODEL_PATH.relative_to(cfg.ROOT_DIR).as_posix()
        write_results(rows)
    print(f"Chọn {winner['experiment_id']} | epoch {winner['best_epoch']} | "
          f"val accuracy {winner['val_accuracy']:.2%} | {winner['checkpoint_path']}")
    return rows


def smoke_test():
    """Thử một batch cho mỗi cỡ, tách biệt với các thí nghiệm chính."""
    set_seed(cfg.SEED)
    train_loader, val_loader, _ = get_dataloaders(max(cfg.B1, cfg.B2))
    images, targets = next(iter(train_loader))
    val_images, val_targets = next(iter(val_loader))
    assert len(train_loader.dataset) == 45000 and len(val_loader.dataset) == 5000
    assert images.shape == (max(cfg.B1, cfg.B2), 3, cfg.IMAGE_SIZE, cfg.IMAGE_SIZE)
    assert images.dtype == torch.float32 and targets.dtype == torch.int64
    assert targets.shape == (len(images),) and 0 <= targets.min() and targets.max() < cfg.NUM_CLASSES
    checks = []
    for strategy, batch, lr in [("fc", cfg.B1, cfg.LR1), ("layer3", cfg.B2, cfg.LR2)]:
        set_seed(cfg.SEED)
        model = build_model(strategy).to(cfg.DEVICE)
        criterion = nn.CrossEntropyLoss()
        optimizer = make_optimizer(model, lr)
        before_fc = model.fc.weight.detach().clone()
        before_bn = model.bn1.running_mean.clone()
        before_conv = model.conv1.weight.detach().clone()
        start = perf_counter()
        loss, acc = train_one_epoch(
            model, [(images[:batch], targets[:batch])], criterion, optimizer, cfg.DEVICE
        )
        elapsed = perf_counter() - start
        assert not torch.equal(before_fc, model.fc.weight)
        assert torch.equal(before_conv, model.conv1.weight)
        assert torch.equal(before_bn, model.bn1.running_mean)
        vl, va = validate(model, [(val_images[:batch], val_targets[:batch])],
                          criterion, cfg.DEVICE)
        meta = CheckpointMetadata(
            experiment_id="EXP01" if strategy == "fc" else "EXP03", strategy=strategy,
            learning_rate=lr, batch_size=batch, image_size=cfg.IMAGE_SIZE, epochs=1,
            seed=cfg.SEED, best_epoch=1, train_loss=loss, train_accuracy=acc,
            val_loss=vl, val_accuracy=va,
        )
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "probe.pth"
            save_checkpoint(model, path, meta)
            restored, info = load_checkpoint(path, cfg.DEVICE)
            assert info == meta and not restored.training
            with torch.inference_mode():
                x = val_images[:batch].to(cfg.DEVICE)
                logits = model(x)
                assert logits.shape == (batch, cfg.NUM_CLASSES) and torch.isfinite(logits).all()
                torch.testing.assert_close(restored(x), logits, rtol=1e-4, atol=1e-5)
        checks.append(dict(strategy=strategy, batch=batch, lr=lr, train_loss=loss,
                           train_accuracy=acc, val_loss=vl, val_accuracy=va,
                           logits=list(logits.shape), step_s=round(elapsed, 3), device=cfg.DEVICE))
        print(f"PASS {strategy} | batch {batch} | logits {list(logits.shape)} | "
              f"loss {loss:.4f} | {elapsed:.3f}s | checkpoint OK", flush=True)
    cfg.LOG_DIR.mkdir(parents=True, exist_ok=True)
    (cfg.LOG_DIR / "smoke.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Chạy thử, không ghi CSV chính.")
    args = parser.parse_args()
    # A local cache avoids thousands of remote reads when the repo is on Drive.
    if os.environ.get("M04_DATA_DIR"):
        cfg.DATA_DIR = Path(os.environ["M04_DATA_DIR"])
    if "M04_NUM_WORKERS" in os.environ:
        cfg.NUM_WORKERS = int(os.environ["M04_NUM_WORKERS"])
    if args.smoke:
        smoke_test()
    else:
        main()
