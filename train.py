"""M04 · Điểm chạy chung cho python train.py và Notebook 04."""

from config import ExperimentResult


def main() -> list[ExperimentResult]:
    """Chạy EXP01–05 theo mục 06 README, ghi RESULTS_CSV và trả 5 dòng theo thứ tự.

    Trước mỗi lần chạy, gọi set_seed, tạo DataLoader và khởi tạo lại build_model
    từ cùng trọng số ban đầu. Truyền cấu hình Experiment vào fit.
    EXP01–03 thử fc, layer4, layer3 với LR1 và B1. EXP04 giữ chiến lược tốt nhất,
    thử LR2 và B1. EXP05 giữ chiến lược đó, dùng LR tốt hơn và B2.
    Chọn val_accuracy cao nhất, nếu bằng nhau chọn val_loss thấp hơn.
    Cùng M06 sao chép checkpoint thắng vào BEST_MODEL_PATH và cập nhật
    checkpoint_path của dòng thắng trong CSV để M05 dùng được sau khi pull.
    """
    ...


if __name__ == "__main__":
    main()
