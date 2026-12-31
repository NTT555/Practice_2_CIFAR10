# Practice 2 · Phân loại ảnh CIFAR-10 với ResNet18

## 01 · Yêu cầu đề bài

**Hands-on practice with pre-trained neural network architectures**

### Exercises

1. **Experiment with different pre-trained models (VGG, DenseNet, etc.).**
2. **Adjust the hyperparameters (learning rate, batch size, etc.).**
3. **Use TensorBoard to monitor the training process.**

### Objective

- Become familiar with loading and using pre-trained models from `torchvision.models`.
- Understand how to adapt and fine-tune pre-trained models for specific tasks.

<details>
<summary>Steps · Xem 7 bước thực hành trong đề gốc</summary>

#### 1. Environment Setup

- Ensure you have PyTorch and `torchvision` installed.
- If not, install them using the following command.

```bash
pip install torch torchvision
```

#### 2. Load a Pre-trained Model

- `torchvision.models` provides various pre-trained models like ResNet, VGG, DenseNet, etc.
- `pretrained=True` loads weights pre-trained on the ImageNet dataset.

#### 3. Explore the Model Architecture

- Print the model to examine its structure.
- Identify the layers and parameters of the model.

#### 4. Adapt the Model for a Specific Task

- Typically, the final layer of a pre-trained model (the classification layer) needs to be replaced to match the number of classes in your dataset.
- You can freeze earlier layers to prevent them from updating weights during retraining (transfer learning).
- Or you can unfreeze a few of the final layers to fine-tune the model.

#### 5. Prepare the Data

- Load and prepare your dataset.
- Use `torchvision.transforms` to preprocess the data.
- Use `torch.utils.data.DataLoader` to create data batches.

#### 6. Train the Model

- Define the loss function and optimizer.
- Write the training loop to train the model on your dataset.

#### 7. Evaluate the Model

Evaluate the model's performance on a test dataset.

</details>

[Đề bài đầy đủ](docs/Practice_2_Requirements.md)

## 02 · Bài toán

Từ một ảnh RGB, dự đoán một trong 10 lớp CIFAR-10. Nhóm sử dụng **ResNet18** với trọng số ImageNet. Năm lần chạy dưới đây so sánh các cấu hình của cùng một mô hình. Phần thử nhiều kiến trúc ở yêu cầu 1 nằm ngoài phạm vi nhóm chọn.

**Trạng thái** · Đã có cấu hình và chữ ký hàm. Xem [phân công và quy ước chung](#phan-cong), triển khai các hàm của bạn rồi kiểm tra trong notebook tương ứng.

## 03 · Dữ liệu

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) có 60.000 ảnh RGB kích thước 32 × 32. Dùng cùng cách chia cho cả 5 lần chạy.

| Tập | Số ảnh | Cách dùng |
|---|---:|---|
| Train | 45.000 | Học trọng số. Chỉ tập này dùng augmentation ngẫu nhiên. |
| Validation | 5.000 | Chọn cấu hình và epoch tốt nhất. |
| Test | 10.000 | Giữ riêng tập test gốc để đánh giá cuối. |

Chia phân tầng 50.000 ảnh train gốc với seed cố định. Giữ thứ tự nhãn từ 0 đến 9 theo dataset.

`airplane` · `automobile` · `bird` · `cat` · `deer` · `dog` · `frog` · `horse` · `ship` · `truck`

## 04 · Quy trình

```mermaid
flowchart TD
    A["CIFAR-10"] --> B["Train và validation"]
    A --> C["Test giữ riêng"]
    B --> D["Tiền xử lý và DataLoader"]
    D --> E["Huấn luyện ResNet18"]
    E --> F["TensorBoard và CSV"]
    E --> G["Chọn checkpoint theo validation"]
    G --> H["Đánh giá cuối"]
    C --> H
    G --> I["Demo ảnh mới"]
```

## 05 · Mô hình

Nạp ResNet18 đã huấn luyện trên ImageNet. In kiến trúc, xác định các layer và đếm tham số trước và sau khi thay `fc`. Với batch B ảnh, đầu ra có kích thước `B × 10`.

- **Feature extraction** · Giữ cố định backbone, chỉ huấn luyện `fc`.
- **Partial fine-tuning** · Cho phép cập nhật thêm một hoặc hai stage cuối. Kiểm tra trọng số đã đóng băng sau một bước huấn luyện.

## 06 · Thí nghiệm và TensorBoard

| Lần chạy | Phần được huấn luyện | Learning rate | Batch size | So sánh |
| --- | --- | --- | --- | --- |
| EXP01 | `fc` | LR1 | B1 | Mốc ban đầu |
| EXP02 | `layer4` và `fc` | LR1 | B1 | Với EXP01 |
| EXP03 | `layer3`, `layer4` và `fc` | LR1 | B1 | Với EXP02 |
| EXP04 | Giữ phạm vi tốt nhất của EXP01–03 | LR2 | B1 | Ảnh hưởng của LR |
| EXP05 | Giữ phạm vi của EXP04 | LR tốt hơn | B2 | Ảnh hưởng của batch size |

Nhóm chọn hai learning rate khác nhau (LR1, LR2) và hai batch size khác nhau (B1, B2) sau khi thử nhanh trên một batch. Ghi giá trị thực vào `config.py` và CSV. Giữ cùng dữ liệu, kích thước ảnh, trạng thái khởi tạo, optimizer và số epoch tối đa. Mỗi lần chạy bắt đầu từ cùng trọng số ban đầu.

So sánh EXP04 với lần tốt nhất trong EXP01–03 để chọn LR cho EXP05. Chọn checkpoint cuối cùng theo validation accuracy cao nhất trong cả 5 lần chạy. Nếu bằng nhau, ưu tiên validation loss thấp hơn.

Trong TensorBoard, dùng thư mục riêng cho từng lần chạy. Theo dõi loss và accuracy của train và validation cùng learning rate theo epoch.

## 07 · Cấu trúc project

| Vị trí | Nội dung |
|---|---|
| `docs/` | Đề bài gốc |
| `data/raw/` và `data/samples/` | CIFAR-10 tải về và ảnh cho demo |
| `notebooks/` | 6 bài thực hành, mỗi người phụ trách một bài |
| `src/` | 8 module dùng chung |
| `config.py` | Đường dẫn, seed, thiết bị, kích thước ảnh và tham số của các lần chạy |
| `train.py` | Điều phối huấn luyện từ cấu hình |
| `outputs/` | Mô hình, log TensorBoard, hình và kết quả CSV |

<a id="phan-cong"></a>

## 08 · Phân công 6 thành viên

Bấm vào số Notebook để xem công việc và kết quả cần bàn giao. Viết logic dùng chung trong file Python, dùng Notebook để kiểm tra và trình bày kết quả.

| Thành viên | Phần việc | File phụ trách | Notebook | Thời gian hoàn thành |
| --- | --- | --- | --- | --- |
| **M01** · Dữ liệu & cấu hình | Tải và chia CIFAR-10. Lưu lựa chọn chung của nhóm trong cấu hình. | [dataset.py](src/dataset.py) · [config.py](config.py) | [Mở 01](notebooks/01_data_understanding_eda.ipynb) | 12:00 29/12/2026 – 18:00 29/12/2026 |
| **M02** · Tiền xử lý | Chuẩn hóa ảnh, tạo augmentation và DataLoader. | [preprocessing.py](src/preprocessing.py) | [Mở 02](notebooks/02_data_preprocessing.ipynb) | 18:00 29/12/2026 – 23:00 29/12/2026 |
| **M03** · ResNet18 · Nhóm trưởng | Thay lớp cuối, thiết lập ba phạm vi huấn luyện, kiểm tra đầu ra. | [model.py](src/model.py) | [Mở 03](notebooks/03_model_architecture.ipynb) | 12:00 29/12/2026 – 12:00 30/12/2026 (24 giờ) |
| **M04** · Huấn luyện | Viết vòng lặp train và validation. Điều phối 5 lần chạy với M06. | [trainer.py](src/trainer.py) · [train.py](train.py) | [Mở 04](notebooks/04_training_experiments.ipynb) | 12:00 30/12/2026 – 12:00 31/12/2026 (24 giờ) |
| **M05** · Đánh giá & biểu đồ | Đánh giá trên test, vẽ ma trận nhầm lẫn và xem ảnh đoán sai. | [evaluation.py](src/evaluation.py) · [visualization.py](src/visualization.py) | [Mở 05](notebooks/05_evaluation.ipynb) | 12:00 31/12/2026 – 18:00 31/12/2026 |
| **M06** · TensorBoard & demo | Ghi log, lưu và nạp mô hình tốt nhất. Trình diễn dự đoán ảnh mới. | [utils.py](src/utils.py) · [inference.py](src/inference.py) | [Mở 06](notebooks/06_inference_demo.ipynb) | Bắt đầu 12:00 29/12/2026<br>**12:00 30/12/2026** – Bàn giao chức năng ghi log TensorBoard và lưu checkpoint<br>**20:00 31/12/2026** – Bàn giao demo dự đoán ảnh mới |

### Quy ước chung khi viết code

1. Mở file phụ trách, đọc mô tả từng hàm và thay dòng `...` bằng phần xử lý. Giữ nguyên tên hàm, tham số và kiểu trả về. Nếu dùng một lớp trong thân hàm, hãy import lớp đó bên ngoài khối `if TYPE_CHECKING:`.
2. Dùng [config.py](config.py) cho đường dẫn, thiết bị, nhãn và tham số. M01 và M04 chốt các giá trị thử sau khi chạy một batch. Mỗi lần chạy dùng một dict `Experiment`. Hàm `fit` trả `ExperimentResult` khớp với [các cột CSV](outputs/results/experiment_results.csv).
3. Dùng ảnh `float32 [B, 3, H, W]`, nhãn `int64 [B]` từ 0 đến 9 và logits `[B, 10]`. Accuracy và độ tin cậy nằm trong khoảng 0–1. Chỉ đổi sang phần trăm khi hiển thị.

**Ví dụ cho M04** · Sau khi các hàm tương ứng được triển khai, có thể chạy riêng EXP01 như sau.

```python
import config as cfg
from src.model import build_model
from src.preprocessing import get_dataloaders
from src.trainer import fit
from src.utils import set_seed

experiment = cfg.Experiment(
    experiment_id="EXP01", strategy="fc", learning_rate=cfg.LR1,
    batch_size=cfg.B1, image_size=cfg.IMAGE_SIZE, epochs=cfg.EPOCHS, seed=cfg.SEED,
)
set_seed(experiment["seed"])
train_loader, val_loader, _ = get_dataloaders(experiment["batch_size"])
model = build_model(experiment["strategy"]).to(cfg.DEVICE)
result = fit(model, train_loader, val_loader, experiment)
```

**Bàn giao** · M02 gửi một batch cho M03 kiểm tra. M06 bàn giao các hàm trong `utils.py` khi M04 bắt đầu. Sau 5 lần chạy, M04 và M06 gửi ngay CSV, cấu hình và checkpoint tốt nhất cho M05. M05 và M06 dùng `model, metadata = load_checkpoint(cfg.BEST_MODEL_PATH, cfg.DEVICE)` từ `src.utils`.

> [!IMPORTANT]
> - **Trước khi làm**, chuyển sang nhánh cá nhân rồi pull code từ nhánh của thành viên đã bàn giao phần bạn cần.
> - **Khi hoàn thành**, kiểm thử, commit và push lên nhánh cá nhân. Báo tên nhánh cho thành viên tiếp theo.
> - **Không push trực tiếp lên `main`.** Nhóm trưởng sẽ tổng hợp và merge code vào `main`.
>
> **Quy tắc viết comment**
> - Ưu tiên tiếng Anh. Viết ngắn gọn và dùng thống nhất định dạng `# Comment` trong file Python và ô code của notebook.
> - Giải thích **vì sao** chọn kiến trúc, siêu tham số hoặc phương pháp. Tránh mô tả lại những thao tác đã rõ trong code.

## 09 · Cài đặt và chạy

Từ Anaconda Prompt, vào thư mục chứa README rồi tạo môi trường riêng.

```bat
conda create -n practice2-cifar10 python=3.11
conda activate practice2-cifar10
python -m pip install -r requirements.txt
python -m ipykernel install --user --name practice2-cifar10 --display-name "Python (practice2-cifar10)"
jupyter notebook
```

Chọn kernel `Python (practice2-cifar10)`. Nếu dùng VS Code, mở cả thư mục project. Khi chạy từ `notebooks/`, xác định đúng thư mục gốc để import `src` và đọc `config.py`.

Sau khi hoàn thiện code, kiểm tra theo thứ tự 01–03, huấn luyện với 04, đánh giá với 05 và demo với 06. Có thể dùng `python train.py` từ thư mục gốc cho bước huấn luyện nếu đã triển khai. Tránh chạy trùng cùng một thí nghiệm ở cả hai nơi.

Mở terminal thứ hai tại thư mục gốc, kích hoạt cùng môi trường và xem log bằng lệnh sau.

```bash
tensorboard --logdir outputs/tensorboard
```

Lưu ảnh kết quả, CSV và checkpoint tốt nhất lên GitHub. Sau khi chọn mô hình theo mục 06, M06 kiểm tra và push `outputs/models/best.pth` cùng cấu hình tương ứng. M05 lấy CSV từ nhánh M04 và checkpoint từ nhánh M06 theo mục 08. Giữ dataset, ảnh demo riêng, checkpoint trung gian và log lớn ngoài Git.

## 10 · Kết quả và đánh giá

### So sánh trên validation

Số liệu từ [experiment_results.csv](outputs/results/experiment_results.csv), đối chiếu với [biểu đồ từ log TensorBoard](outputs/figures/06_tensorboard.png). Mỗi dòng lấy loss và accuracy tại cùng epoch. CSV lưu accuracy dưới dạng tỉ lệ từ 0 đến 1.

| Lần chạy | LR | Batch | Epoch tốt nhất | Val loss | Val accuracy | Thời gian (s) |
| --- | --- | --- | --- | --- | --- | --- |
| EXP01 | 0,001 | 32 | 10 | 0,3364 | 88,34% | 1290,181 |
| EXP02 | 0,001 | 32 | 10 | 0,2051 | 94,02% | 1357,437 |
| EXP03 | 0,001 | 32 | 9 | 0,2205 | 93,18% | 1394,166 |
| EXP04 | 0,0001 | 32 | 3 | 0,1762 | 94,28% | 1336,528 |
| **EXP05** | **0,0001** | **64** | **10** | **0,2087** | **94,54%** | **1314,725** |

M05 và M06 dùng [best.pth](outputs/models/best.pth) của EXP05 cùng [config.py](config.py). Để kiểm tra lại log trong Notebook 06, đặt event file và `epochs.csv` của từng lần chạy vào `outputs/tensorboard/EXP01/` đến `EXP05/`. Khi không có log, notebook hiển thị biểu đồ đã lưu.

### Đánh giá trên test

Sau khi chốt mô hình bằng validation, M05 ghi kết quả test tại đây. Thêm confusion matrix, vài ảnh dự đoán sai và nhận xét về cặp lớp dễ nhầm.

| Run đã chọn | Test loss | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---|---|---|---|
| | | | | | |

## 11 · Inference demo

Mở [Notebook 06](notebooks/06_inference_demo.ipynb), đặt ảnh vào `data/samples/` và chỉnh `sample_names` để chọn ảnh. Notebook dùng `eval_transform` của M02, kiểm tra metadata của checkpoint và hiển thị ba lớp có điểm Softmax cao nhất.

[Kết quả demo](outputs/figures/06_inference.png) dùng [mèo Chelsea của Stefan van der Walt, CC0](https://raw.githubusercontent.com/scikit-image/scikit-image/v0.24.0/skimage/data/chelsea.png) và [ảnh chó của PyTorch Hub](https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg). Tải hai ảnh về với tên `chelsea.png` và `dog.jpg` để chạy lại cùng ví dụ.

## 12 · Kết luận

EXP05 đạt validation accuracy cao nhất (94,54%) khi huấn luyện `layer4` và `fc`, learning rate 0,0001, batch size 64. So với chỉ huấn luyện `fc`, mở thêm `layer4` tăng 5,68 điểm phần trăm. Mở tiếp `layer3` giảm 0,84 điểm. Với `layer4`, giảm learning rate và sau đó tăng batch size giúp tăng lần lượt 0,26 và 0,26 điểm phần trăm.

Mô hình nhận đúng ảnh mèo nhưng nhầm ảnh chó thành mèo với điểm 82,18%. Điểm Softmax cao vẫn có thể đi kèm dự đoán sai. Hai ảnh minh họa không dùng để tính accuracy trên tập test.

## 13 · Tài liệu tham khảo

- [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)
- [Torchvision · ResNet18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)
- [PyTorch · Transfer learning](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)
- [PyTorch · TensorBoard](https://docs.pytorch.org/tutorials/recipes/recipes/tensorboard_with_pytorch.html)
