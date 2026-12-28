"""M01 quản lý cấu hình chung. M04 xác nhận thông số sau khi thử một batch."""

from pathlib import Path
from typing import Literal, TypedDict

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    DEVICE = "cpu"  # Cho phép xem và kiểm tra bộ khung khi chưa cài PyTorch.
else:
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data" / "raw"
SAMPLE_DIR = ROOT_DIR / "data" / "samples"
OUTPUT_DIR = ROOT_DIR / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"
RESULTS_DIR = OUTPUT_DIR / "results"
LOG_DIR = OUTPUT_DIR / "tensorboard"
FIGURE_DIR = OUTPUT_DIR / "figures"
BEST_MODEL_PATH = MODEL_DIR / "best.pth"
RESULTS_CSV = RESULTS_DIR / "experiment_results.csv"

SEED = 42
VAL_RATIO = 0.1
CLASS_NAMES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
NUM_CLASSES = len(CLASS_NAMES)
# Chuẩn hóa RGB theo trọng số ImageNet của ResNet18.
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)

# Giá trị khởi đầu để chạy thử. Chốt trước EXP01 và giữ nguyên đến hết EXP05.
IMAGE_SIZE = 224
NUM_WORKERS = 0
EPOCHS = 10
LR1, LR2 = 1e-3, 1e-4
B1, B2 = 32, 64

Strategy = Literal["fc", "layer4", "layer3"]
ExperimentID = Literal["EXP01", "EXP02", "EXP03", "EXP04", "EXP05"]


class Experiment(TypedDict):
    """M04 truyền vào fit(). Dùng các hằng số phía trên khi tạo từng lần chạy."""

    experiment_id: ExperimentID
    strategy: Strategy
    learning_rate: float
    batch_size: int
    image_size: int
    epochs: int
    seed: int


class CheckpointMetadata(Experiment):
    """M04 chuyển cho M06 khi lưu. Các chỉ số cùng thuộc best_epoch, đếm từ 1."""

    best_epoch: int
    train_loss: float
    train_accuracy: float
    val_loss: float
    val_accuracy: float


class ExperimentResult(CheckpointMetadata):
    """Một dòng của RESULTS_CSV. Đường dẫn tương đối tính từ ROOT_DIR."""

    training_time_s: float
    checkpoint_path: str
