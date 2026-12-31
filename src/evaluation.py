"""Đánh giá trên tập test và dự đoán từng ảnh."""

import matplotlib.pyplot as plt
import torch
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from torch.utils.data import DataLoader

from .dataset import CLASSES, eval_transform
from .trainer import run_epoch


def evaluate(model, test, batch_size=64):
    """Trả loss trung bình, accuracy 0–1 và nhãn dự đoán theo thứ tự ảnh test."""
    predicted = []
    loader = DataLoader(test, batch_size, shuffle=False)
    loss, accuracy = run_epoch(model, loader, predictions=predicted)
    return loss, accuracy, predicted


def plot_confusion_matrix(targets, predicted):
    """Vẽ và trả ma trận số ảnh theo nhãn thật (hàng) và nhãn dự đoán (cột)."""
    cm = confusion_matrix(targets, predicted, labels=range(len(CLASSES)))
    _, ax = plt.subplots(figsize=(8.5, 7), layout="constrained")
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(
        xticks_rotation=45, cmap="Blues", colorbar=False, ax=ax, values_format="d")
    ax.set(title="ResNet18 · CIFAR-10 test · Số ảnh", xlabel="Dự đoán", ylabel="Nhãn thật")
    return cm


@torch.inference_mode()
def predict(model, image: Image.Image, k=3):
    """Ảnh PIL → k cặp (tên lớp, xác suất 0–1) theo thứ tự giảm dần."""
    model.eval()
    batch = eval_transform(image.convert("RGB")).unsqueeze(0)
    logits = model(batch.to(next(model.parameters()).device))
    scores, labels = logits.softmax(dim=1)[0].topk(k)
    return [(CLASSES[i], p) for i, p in zip(labels.tolist(), scores.tolist())]
