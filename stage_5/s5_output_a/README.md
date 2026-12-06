# A_Stage5_Handoff.zip — Gói Bàn Giao Chính Thức Giai Đoạn 5 (Thành viên A)

Gói bàn giao hoàn chỉnh Giai đoạn 5 của Thành viên A (Đánh giá chính thức tập Test 1.539 ảnh, Phân tích 9 lớp, Đường cong ROC/FROC/PR/Confusion Matrix chuẩn xác, 20 ảnh Test chung `fixed_test` và Benchmark Tesla T4 chuẩn D).

## Thông số đánh giá thống nhất
- `Ultralytics 8.4.218`, `PyTorch 2.11.0+cu130`, `GPU Tesla T4`, `FP32 (half=False)`
- Tập Test chính thức (`1.539` ảnh, `3.101` boxes): `imgsz=640`, `batch=16`, `workers=2`, `conf=0.001`, `iou=0.7`, `max_det=300`, `rect=True`, `augment=False`.
- Bộ 20 ảnh Test chung (`fixed20/fixed_test_images.txt`, thứ tự `1..20` khớp 100% `fixed_test.zip` của D & B): `conf=0.25`, `iou=0.7`, `imgsz=640`, `FP32`.

## Cấu trúc thư mục
- `A_Stage5_Report.md`: Báo cáo tổng hợp & nhận xét cân bằng Giai đoạn 5.
- `checkpoints/`: 3 checkpoint `best.pt` đã khóa (`YOLO11s Baseline`, `YOLO11s Proposed`, `YOLOv8s Baseline`).
- `test_results/`: Bảng tổng hợp Test, so sánh 9 lớp (`AP50`, `AP50-95`, `P`, `R`, `Δ pp`) và tóm tắt AUC / Recall theo kích thước Small-Medium-Large.
- `curves/` & `figures/`: Dữ liệu CSV & ảnh PNG của **Candidate-level ROC** (có ghi rõ giới hạn), **Image-level One-vs-Rest ROC**, **FROC**, **PR Curve**, **Confusion Matrix** (custom `conf=0.25, iou=0.45` + Ultralytics trong `test_eval_ultralytics/`), và biểu đồ so sánh tổng hợp / 9 lớp / 2 trang lưới 20 ảnh.
- `fixed20/`:
  - `fixed_test_images.txt`, `fixed_test_images.csv`, `fixed_test_images_used.json` (đúng 20 ảnh duy nhất, thứ tự `1..20`).
  - `A_fixed20_error_stats.csv`: Thống kê chi tiết `TP, FP, FN, MisCls` cho từng ảnh trong 20 ảnh.
  - `side_by_side/`: 20 ảnh ghép 3 cột (`GT | YOLO11s Baseline | YOLO11s Proposed`).
  - `individual_pred/`: 60 ảnh dự đoán riêng của cả 3 mô hình (phục vụ B ghép so sánh toàn nhóm).
  - `predictions_json/`: 3 file JSON tọa độ dự đoán chính xác trên 20 ảnh.
- `benchmark_t4/`: Kết quả Benchmark Tesla T4 theo chuẩn 50 ảnh Validation của D.
- `notebooks/`: Notebook tái lập `A_Stage5_Final_Test_And_Fixed20_Kaggle.ipynb`.
- `SHA256SUMS.txt`: Bảng băm SHA-256 kiểm tra toàn vẹn mọi tệp (`sha256sum -c SHA256SUMS.txt`).
