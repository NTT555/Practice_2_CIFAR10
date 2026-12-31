"""So sánh 5 cấu hình ResNet18 và đánh giá cấu hình tốt nhất trên CIFAR-10."""

from datetime import datetime

import pandas as pd
import torch

from src.dataset import ROOT, SEED, get_dataloaders, load_data
from src.evaluation import evaluate
from src.model import build_model, load_model
from src.trainer import fit, score

EPOCHS = 10
LR1, LR2 = 1e-3, 1e-4
B1, B2 = 32, 64


def main():
    """Chọn theo validation trong 5 lượt rồi đánh giá đúng một lần trên test."""
    train, val, test = load_data()
    output = ROOT / "outputs/runs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    output.mkdir(parents=True)
    print("Kết quả:", output)
    results, history = [], []
    winner = None

    def run(strategy, lr, batch_size):
        """Ghi lịch sử của một lượt và cập nhật cấu hình tốt nhất theo validation."""
        nonlocal winner
        experiment = dict(experiment_id=f"EXP{len(results) + 1:02d}", strategy=strategy,
                          learning_rate=lr, epochs=EPOCHS)
        # Đặt lại seed để lớp fc khởi đầu với cùng trọng số ở cả 5 lượt.
        torch.manual_seed(SEED)
        train_loader, val_loader = get_dataloaders(train, val, batch_size)
        model = build_model(strategy)
        rows, winner = fit(model, train_loader, val_loader, experiment, output, winner)
        results.append(max(rows, key=score))
        history.extend(rows)

    for strategy in ("fc", "layer4", "layer3"):
        run(strategy, LR1, B1)
    run(winner["strategy"], LR2, B1)
    run(winner["strategy"], winner["learning_rate"], B2)

    pd.DataFrame(history).to_csv(output / "epoch_history.csv", index=False)
    pd.DataFrame(results).rename(columns={"epoch": "best_epoch"}).to_csv(
        output / "experiment_results.csv", index=False)

    model = load_model(output / "best.pth", winner["experiment_id"])
    loss, acc, _ = evaluate(model, test, B2)
    result = dict(experiment_id=winner["experiment_id"], test_loss=loss, test_accuracy=acc)
    pd.DataFrame([result]).to_csv(output / "test_results.csv", index=False)
    print(f"{winner['experiment_id']} | test loss {loss:.4f} | test accuracy {acc:.2%}")


if __name__ == "__main__":
    main()
