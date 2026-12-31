"""Huấn luyện ResNet18 và chọn checkpoint theo validation."""

from importlib.metadata import version

import torch
from torch import nn

from .dataset import CLASSES, IMAGE_SIZE, SEED
from .model import save_model


def check_batch(inputs, labels, logits):
    """Kiểm tra batch ảnh [B, 3, H, W] hoặc đặc trưng [B, D] trước khi tính loss."""
    n = len(inputs)
    if inputs.dtype != torch.float32 or not torch.isfinite(inputs).all():
        raise ValueError("Đầu vào phải là tensor float32 hữu hạn.")
    if inputs.ndim == 4:
        if inputs.shape[1:] != (3, IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError("Ảnh RGB sai kích thước đầu vào.")
        if inputs.min() < -3 or inputs.max() > 3:
            raise ValueError("Giá trị ảnh nằm ngoài miền chuẩn hóa ImageNet.")
    elif inputs.ndim != 2 or inputs.shape[1] == 0:
        raise ValueError("Đặc trưng phải có dạng [B, D] với D > 0.")
    if labels.shape != (n,) or labels.dtype != torch.long or labels.min() < 0 or labels.max() >= len(CLASSES):
        raise ValueError("Nhãn phải là số nguyên từ 0 đến 9, mỗi ảnh một nhãn.")
    if logits.shape != (n, len(CLASSES)) or not torch.isfinite(logits).all():
        raise ValueError("Logits phải hữu hạn và có đủ 10 lớp.")
    if not inputs.device == labels.device == logits.device:
        raise ValueError("Đầu vào, nhãn và logits phải cùng thiết bị.")


def run_epoch(model, loader, optimizer=None, *, predictions=None):
    """Trả loss trung bình và accuracy 0–1 cho một lượt qua loader.

    Chỉ cập nhật model khi có optimizer. Nếu có predictions, thêm nhãn dự đoán
    vào danh sách theo thứ tự của loader.
    """
    device = next(model.parameters()).device
    training = optimizer is not None
    model.train(training)
    if training:
        # Tắt gradient chưa đủ để giữ nguyên thống kê của BatchNorm.
        for layer in model.modules():
            if isinstance(layer, nn.BatchNorm2d) and not layer.weight.requires_grad:
                layer.eval()

    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            if training:
                optimizer.zero_grad()
            logits = model(inputs)
            if count == 0:
                check_batch(inputs, labels, logits)
            # Cross-entropy nhận trực tiếp logits [B, 10] và nhãn [B], không cần softmax.
            loss = nn.functional.cross_entropy(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Loss không hữu hạn.")
            if training:
                loss.backward()
                if count == 0:
                    grads = [p.grad for p in model.parameters() if p.requires_grad]
                    if not grads or any(g is None or not torch.isfinite(g).all() for g in grads):
                        raise FloatingPointError("Thiếu gradient hoặc gradient không hữu hạn.")
                optimizer.step()

            predicted = logits.argmax(dim=1)
            if predictions is not None:
                predictions.extend(predicted.tolist())
            # Tính trung bình theo số mẫu vì batch cuối có thể nhỏ hơn.
            total_loss += loss.item() * len(labels)
            correct += (predicted == labels).sum().item()
            count += len(labels)

    if not count:
        raise ValueError("DataLoader rỗng.")
    return total_loss / count, correct / count


def score(row):
    """Ưu tiên accuracy cao trên validation, nếu bằng nhau chọn loss thấp hơn."""
    return row["val_accuracy"], -row["val_loss"]


def fit(model, train_loader, val_loader, experiment, output, winner=None):
    """Cập nhật model tại chỗ, trả lịch sử từng epoch và kết quả tốt nhất qua các lượt.

    experiment chứa experiment_id, strategy, learning_rate và epochs.
    Chỉ thay best.pth khi kết quả validation tốt hơn các epoch đã xét.
    """
    from torch.utils.tensorboard import SummaryWriter

    name = experiment["experiment_id"]
    epochs = experiment["epochs"]
    lr = experiment["learning_rate"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    versions = {pkg: version(pkg) for pkg in ("torch", "torchvision", "scikit-learn")}
    history = []
    with SummaryWriter(output / name) as writer:
        for epoch in range(1, epochs + 1):
            loss, acc = run_epoch(model, train_loader, optimizer)
            val_loss, val_acc = run_epoch(model, val_loader)
            writer.add_scalar("Loss/train", loss, epoch)
            writer.add_scalar("Loss/val", val_loss, epoch)
            writer.add_scalar("Accuracy/train", acc, epoch)
            writer.add_scalar("Accuracy/val", val_acc, epoch)
            writer.add_scalar("Learning_rate", lr, epoch)
            print(f"{name} {epoch}/{epochs} | train {acc:.2%} | val {val_acc:.2%}")

            row = dict(experiment, batch_size=train_loader.batch_size, epoch=epoch, train_loss=loss,
                       train_accuracy=acc, val_loss=val_loss, val_accuracy=val_acc)
            history.append(row)
            if winner is None or score(row) > score(winner):
                winner = row
                metadata = dict(row, seed=SEED, versions=versions, optimizer="AdamW",
                                weight_decay=optimizer.defaults["weight_decay"])
                save_model(model, output / "best.pth", metadata)
    return history, winner
