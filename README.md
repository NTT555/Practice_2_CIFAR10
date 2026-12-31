# CIFAR-10 với ResNet18

[Notebook thực hành](CIFAR10.ipynb) · [Mã huấn luyện](train.py) · [Đề bài](docs/Practice_2_Requirements.md) · [Quy tắc viết code và comment](AGENT.md#coding--comment-guidelines)

**ResNet18 đạt 93,70% accuracy trên 10.000 ảnh test.** EXP05 được chọn theo validation accuracy (94,54%). Notebook so sánh riêng hai mạng pretrained, phân tích các lớp dễ nhầm và minh họa dự đoán trên ảnh mới.

## Cấu trúc project

```text
Practice_2_CIFAR10/
├── CIFAR10.ipynb             # Báo cáo thực hành theo 7 bước
├── train.py                  # Chạy 5 thí nghiệm và kiểm thử mô hình tốt nhất
├── src/
│   ├── dataset.py            # Đọc ảnh, chia tập, biến đổi và tạo batch
│   ├── model.py              # Tạo ResNet18, trích đặc trưng, lưu và nạp checkpoint
│   ├── trainer.py            # Huấn luyện, ghi TensorBoard và chọn epoch tốt nhất
│   └── evaluation.py         # Đánh giá, vẽ ma trận nhầm lẫn và dự đoán
├── data/
│   ├── raw/                  # CIFAR-10 gốc
│   └── samples/              # Ảnh dùng cho demo
├── outputs/
│   ├── models/               # Checkpoint dùng trong báo cáo
│   ├── figures/              # Hình minh họa
│   ├── results/              # Bảng kết quả trong báo cáo
│   └── runs/                 # Tạo khi chạy train.py, mỗi lần một thư mục
├── docs/Practice_2_Requirements.md
├── requirements.txt
├── AGENT.md
└── .gitignore
```

## Chạy bài

Dùng Python 3.11 và mở terminal ở thư mục gốc. Trên Windows, chạy trong PowerShell với môi trường ảo sau.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m notebook CIFAR10.ipynb
```

Nếu đã có môi trường, mở notebook bằng lệnh cuối và chọn **Restart Kernel and Run All Cells**. Notebook tải [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) và trọng số ImageNet khi cần. Nếu Python gặp lỗi chứng chỉ khi tải CIFAR-10, có thể tải [tệp gốc](https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz) bằng trình duyệt vào `data/raw/`, giữ nguyên tên tệp để Torchvision kiểm tra và giải nén.

Notebook kiểm tra một bước cập nhật, huấn luyện hai lớp tuyến tính nhỏ, đọc [kết quả đã lưu](outputs/results/experiment_results.csv) và đánh giá [best.pth](outputs/models/best.pth). Không cần chạy lại 50 epoch để xem kết quả.

## Huấn luyện từ đầu

```powershell
.\.venv\Scripts\python.exe train.py
```

Mỗi lần chạy tạo một thư mục trong `outputs/runs/` chứa checkpoint tốt nhất, lịch sử từng epoch, bảng so sánh, kết quả test và log TensorBoard. Chạy `.\.venv\Scripts\python.exe -m tensorboard.main --logdir outputs/runs` ở terminal thứ hai để theo dõi.

Để phân tích lần chạy mới, trỏ `RESULTS` trong notebook tới thư mục đó và đặt `CHECKPOINT = RESULTS / "best.pth"`. Các hình và nhận xét tĩnh mô tả kết quả gốc. Phiên bản thư viện, thiết bị và phép toán GPU có thể làm số liệu thay đổi dù cùng seed.

## So sánh hai mạng pretrained

Giữ cố định đặc trưng ImageNet, học một lớp tuyến tính bằng AdamW trong 5 epoch trên cùng 1.000 ảnh train. Đo accuracy sau epoch cuối trên cùng 500 ảnh validation, seed 42, batch size 32 và learning rate 0,001.

| Mạng | Số đặc trưng | Accuracy validation ↑ |
|---|---:|---:|
| ResNet18 | 512 | 75,8% |
| MobileNetV3 Small | 576 | 77,8% |

MobileNetV3 Small phân loại đúng thêm 10 ảnh trên 500 ảnh. Kết quả này chỉ áp dụng cho phép thử nhỏ. Năm lượt dưới đây dùng nhiều dữ liệu hơn và cho phép cập nhật thêm các lớp của ResNet18.

## ResNet18 trên tập validation CIFAR-10

Chia phân tầng 45.000 ảnh train và 5.000 ảnh validation với seed 42. Mỗi lượt dùng trọng số ImageNet, ảnh 224 × 224, AdamW và 10 epoch. Chọn epoch có validation accuracy cao nhất. Nếu bằng nhau, chọn loss thấp hơn.

EXP01–03 so sánh các lớp được phép cập nhật. EXP04 giảm learning rate cho chiến lược tốt nhất. EXP05 giữ chiến lược và learning rate tốt nhất sau 4 lượt rồi tăng batch size lên 64.

| Lượt | Lớp được học | LR | Batch | Epoch | Val loss | Val accuracy |
|---|---|---:|---:|---:|---:|---:|
| EXP01 | fc | 0,001 | 32 | 10 | 0,3364 | 88,34% |
| EXP02 | layer4, fc | 0,001 | 32 | 10 | 0,2051 | 94,02% |
| EXP03 | layer3, layer4, fc | 0,001 | 32 | 9 | 0,2205 | 93,18% |
| EXP04 | layer4, fc | 0,0001 | 32 | 3 | 0,1762 | 94,28% |
| **EXP05** | **layer4, fc** | **0,0001** | **64** | **10** | **0,2087** | **94,54%** |

[Tiền xử lý](outputs/figures/02_preprocessing_comparison.png) · [TensorBoard](outputs/figures/06_tensorboard.png) · [Lịch sử 50 epoch đã làm tròn](outputs/results/epoch_history.csv)

## EXP05 trên tập test CIFAR-10

| Ảnh đúng | Loss ↓ | Accuracy ↑ | Macro precision ↑ | Macro recall ↑ | Macro F1 ↑ |
|---:|---:|---:|---:|---:|---:|
| 9.370/10.000 | 0,2290 | 93,70% | 93,70% | 93,70% | 93,68% |

Accuracy trên test thấp hơn validation 0,84 điểm phần trăm. Mô hình nhầm 82 ảnh mèo thành chó và 49 ảnh chó thành mèo, chiếm 20,8% tổng số lỗi. Các số liệu này đến từ lần đánh giá checkpoint EXP05 đã lưu, không dùng để chọn cấu hình.

Xem chỉ số từng lớp, ma trận nhầm lẫn và ảnh dự đoán sai ở mục 6 trong [notebook](CIFAR10.ipynb).

## Demo

Đặt ảnh JPG, PNG hoặc WebP vào `data/samples/`. Notebook hiển thị ba lớp có xác suất cao nhất cho mỗi ảnh. Nếu thư mục trống, notebook dùng ảnh test đầu tiên để kiểm tra dự đoán từng ảnh và dự đoán theo batch có khớp nhau không.

[Demo đã lưu](outputs/figures/06_inference.png) dùng [ảnh mèo Chelsea của Stefan van der Walt, CC0](https://raw.githubusercontent.com/scikit-image/scikit-image/v0.24.0/skimage/data/chelsea.png) và [ảnh chó của PyTorch Hub](https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg). Mô hình nhận đúng ảnh mèo nhưng nhầm ảnh chó thành mèo với xác suất 82,18%.
