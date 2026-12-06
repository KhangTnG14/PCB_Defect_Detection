# BÁO CÁO KẾT QUẢ GIAI ĐOẠN 5 – THÀNH VIÊN A
## Đánh giá Chính thức Tập Test Độc Lập, Phân tích 9 Lớp, Đường cong ROC/FROC/PR & 20 Ảnh Test Chung (`fixed_test`)

- **Thành viên phụ trách**: Thành viên A (`YOLOv8s` Baseline, `YOLO11s` Baseline, `YOLO11s` Proposed — `NWD + Exponentially Modulated CIoU`).
- **Tập dữ liệu**: `DsPCBSD+` (`10.259` ảnh, `9` lớp theo thứ tự `SH, SP, SC, OP, MB, HB, CS, CFO, BMFO`, `seed=42`: Train `7.181` | Val `1.539` | Test `1.539`, `3.101` hộp nhãn Test).
- **Giao thức đánh giá thống nhất toàn nhóm**: `Ultralytics 8.4.218`, `PyTorch 2.11.0+cu130`, `GPU Tesla T4`, `imgsz=640`, `batch=16`, `workers=2`, `conf=0.001`, `iou=0.7`, `max_det=300`, `half=False` (FP32), `rect=True`, `augment=False`, **`split="test"`**.
- **Đơn vị chênh lệch**: Toàn bộ chênh lệch tuyệt đối giữa các chỉ số phần trăm sử dụng đơn vị **điểm phần trăm (`pp`)**.

---

## 1. Bảng Tổng hợp Kết quả Chính thức (Validation & Test — Giao thức Chung `Ultralytics 8.4.218`)

| Tập | Mô hình (50 epochs, `seed=42`) | Params | `Precision` | `Recall` | `F1-score` | `mAP@0.5` | `mAP@0.5:0.95` | T4 Benchmark FPS (`50 Val`) |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **Val** | `YOLO11s Baseline` (GĐ 2) | 9,431,275 | 82.37% | 79.10% | 80.70% | 85.42% | 51.51% | `59.82 ± 0.24` |
| **Val** | **`YOLO11s Proposed` (`Mod-CIoU + NWD`, GĐ 4)** | **9,431,275** | **83.49%** | **79.32%** | **81.35%** | **86.14%** | **51.77%** | `60.25 ± 0.35` |
| *Val* | *Δ (`Proposed − Baseline`)* | *`0`* | *`+1.12 pp`* | *`+0.22 pp`* | *`+0.65 pp`* | *`+0.72 pp`* | *`+0.27 pp`* | *(tương đương)* |
| **Test** | `YOLOv8s Baseline` (GĐ 2) | 11,139,083 | **82.83%** | 78.53% | 80.62% | 84.53% | 50.57% | `52.77 ± 0.08` |
| **Test** | `YOLO11s Baseline` (GĐ 2) | 9,431,275 | 80.22% | 80.98% | 80.60% | 85.14% | **51.52%** | `59.82 ± 0.24` |
| **Test** | **`YOLO11s Proposed` (`Mod-CIoU + NWD`, GĐ 4)** | **9,431,275** | 81.87% | **81.42%** | **81.65%** | **85.71%** | 51.28% | `60.25 ± 0.35` |
| *Test* | *Δ (`YOLO11s Proposed − Baseline`)* | *`0`* | **`+1.66 pp`** | **`+0.44 pp`** | **`+1.05 pp`** | **`+0.56 pp`** | **`-0.24 pp`** | *(tương đương)* |
| *Tham khảo* | *Nhóm 14 (`YOLOv8s`, `512px`, `20ep`)* | *11.14M* | — | — | — | — | *42.76%* | — |

> **Lưu ý về mốc tham khảo Nhóm 14**: Chỉ mang tính tham khảo do khác kích thước ảnh (`512` vs `640`), số epoch (`20` vs `50`), tập chia và phiên bản/quy trình đánh giá.
> **Lưu ý về FPS Benchmark T4**: Thời gian suy luận thuần (`Inference_ms`) của `YOLO11s Baseline` (`12.47 ms`) và `Proposed` (`12.48 ms`) gần như đồng nhất; **không kết luận hàm Loss giúp tăng tốc suy luận**.

---

## 2. Phân tích Chi tiết Theo 9 Lớp Lỗi PCB trên Tập Test Độc Lập (1.539 ảnh)

| Lớp | Baseline `P` | Proposed `P` | Baseline `R` | Proposed `R` | Baseline `AP50` | Proposed `AP50` | **Δ `AP50` (`pp`)** | Baseline `AP50-95` | Proposed `AP50-95` | **Δ `AP50-95` (`pp`)** |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **`CS`** | 69.50% | **73.13%** | 67.28% | **67.49%** | 73.34% | **75.14%** | **`+1.79 pp`** | 47.23% | **48.09%** | **`+0.86 pp`** |
| **`CFO`** | 67.14% | **70.81%** | 66.89% | **68.92%** | 69.90% | **71.25%** | **`+1.35 pp`** | **39.96%** | 39.73% | `-0.23 pp` |
| **`BMFO`** | 84.68% | **85.83%** | 84.92% | **86.90%** | 88.58% | **89.91%** | **`+1.33 pp`** | 47.73% | **47.98%** | **`+0.26 pp`** |
| **`OP`** | **83.18%** | 82.84% | 85.16% | **85.71%** | 89.06% | **90.11%** | **`+1.05 pp`** | **55.68%** | 55.60% | `-0.08 pp` |
| **`MB`** | 81.67% | **83.87%** | 76.52% | **77.46%** | 83.76% | **84.67%** | **`+0.92 pp`** | **39.52%** | 39.44% | `-0.08 pp` |
| **`HB`** | 90.70% | **90.86%** | 97.25% | 97.25% | 97.90% | **98.04%** | `+0.13 pp` | **82.39%** | 81.84% | `-0.55 pp` |
| **`SC`** | 79.46% | **80.60%** | **80.94%** | 80.75% | **85.34%** | 85.07% | `-0.28 pp` | 51.44% | **51.55%** | `+0.12 pp` |
| **`SP`** | 82.55% | **83.22%** | **77.67%** | 76.00% | **84.41%** | 83.96% | `-0.45 pp` | **38.12%** | 37.51% | **`-0.61 pp`** |
| **`SH`** | 83.06% | **85.71%** | 92.21% | **92.31%** | **94.00%** | 93.22% | **`-0.78 pp`** | **61.68%** | 59.82% | **`-1.86 pp`** |

### Phân tích theo kích thước hộp lỗi trên tập Test (`3.101` hộp, `conf=0.25`, `IoU=0.5`)

| Nhóm kích thước (quy đổi $640\times 640$) | Số hộp GT | Baseline TP (Recall) | Proposed TP (Recall) | **Δ Recall (`pp`)** |
| :--- | :-: | :-: | :-: | :-: |
| **Small** ($< 32^2\text{ px}$) | 505 | 343 (`67.92%`) | **345 (`68.32%`)** | **`+0.40 pp`** |
| **Medium** ($32^2 \le A < 96^2\text{ px}$) | 1,657 | 1,367 (`82.50%`) | **1,369 (`82.62%`)** | **`+0.12 pp`** |
| **Large** ($\ge 96^2\text{ px}$) | 939 | **842 (`89.67%`)** | 836 (`89.03%`) | **`-0.64 pp`** |

**Nhận định cơ chế**: Hàm Loss `0.65 Modulated-CIoU + 0.35 NWD` cải thiện rõ khả năng phát hiện ở ngưỡng `IoU=0.5` (`AP50` tăng ở **6/9 lớp**, nổi bật trên các lớp khó `CS +1.79 pp`, `CFO +1.35 pp`, `BMFO +1.33 pp`, `OP +1.05 pp`, `MB +0.92 pp`) và nâng nhẹ Recall nhóm vật thể Small/Medium (`+0.40 pp` / `+0.12 pp`). Tuy nhiên, do trọng số CIoU giảm từ `1.0` xuống `0.65` (và `NWD` kém nhạy hơn với độ khít biên ở ngưỡng IoU rất chặt `0.75–0.95`), độ chính xác định vị chặt (`AP50-95`) bị đánh đổi giảm trên **`SH` (`-1.86 pp`)**, **`SP` (`-0.61 pp`)**, **`HB` (`-0.55 pp`)** và nhóm Large (`-0.64 pp`), kéo tổng `Test mAP50-95` giảm nhẹ **`-0.24 pp`** (`51.52% → 51.28%`).

---

## 3. Bộ đường cong đánh giá chuẩn xác trên tập Test (đã khắc phục phương pháp ROC/FROC)

Thay thế hoàn toàn cách gọi ROC detection-level cũ trong `pcb_utils.py`, Giai đoạn 5 xuất đủ **4 bộ đường cong độc lập** (CSV + JSON + PNG):

1. **Candidate-level ROC** (trên ứng viên TP/FP sau NMS tại `IoU≥0.5`, **ghi rõ giới hạn loại trừ các GT bị bỏ sót chưa được đề xuất**):
   - Macro AUC: `YOLO11s Baseline = 0.9709` vs `YOLO11s Proposed = 0.9698`.
2. **Image-level One-vs-Rest ROC** (nhãn hiện diện lớp trên ảnh vs max confidence của lớp trên ảnh, đủ mẫu dương/âm ở cả 9/9 lớp nên không có lớp `N/A`):
   - Macro AUC: `YOLO11s Baseline = 0.9800` vs `YOLO11s Proposed = 0.9796` (nổi bật `CS` tăng `0.9893 → 0.9955`, `SH` tăng `0.9874 → 0.9929`).
3. **FROC** (FP trung bình/ảnh vs Recall trên toàn bộ tổng GT): phản ánh đúng tỷ lệ bỏ sót ở mức báo động giả thực tế trong kiểm tra AOI công nghiệp.
4. **PR Curve (101-point COCO)** & **Confusion Matrix** (Ultralytics + custom `conf=0.25, iou=0.45` đồng nhất với Thành viên B).

---

## 4. Kết quả trên ĐÚNG 20 Ảnh Test Chung (`fixed_test.zip` / `stage_4/fixed_test_b/`)

- **Xác minh danh sách**: Đủ chính xác **20/20 ảnh duy nhất, không trùng lặp, 100% thuộc tập Test**, giữ nguyên thứ tự `1..20` của D & B (khắc phục hoàn toàn lỗi 18 ảnh / trùng 1 ảnh ở bản GĐ 4 cũ).
- **Ngưỡng suy luận**: `conf=0.25`, `iou=0.7`, `imgsz=640`, `FP32`, `max_det=300` (khớp đánh giá lỗi tại `IoU≥0.5`).
- **Tổng hợp lỗi trên 20 ảnh (`44` hộp Ground Truth)**:

| Mô hình | Tổng GT | `TP` | `FP` (Báo giả) | `FN` (Bỏ sót) | `MisCls` (Nhầm lớp) | **Tổng lỗi (`FP+FN+MisCls`)** |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| `YOLO11s Baseline` | 44 | 34 | 21 | 9 | 1 | **31** |
| **`YOLO11s Proposed`** | **44** | **37 (+3)** | **13 (-8)** | **6 (-3)** | **1 (0)** | **20 (-11 lỗi)** |
| *`YOLOv8s Baseline`* | *44* | *37* | *22* | *7* | *0* | *29* |

- **Phân bố theo từng ảnh (`YOLO11s Proposed` vs `Baseline`)**:
  - **Proposed tốt hơn (`6` ảnh)**: `#01 S_10304669.jpg` (bắt thêm 3 lỗi nhỏ `SP, SC, CFO`: `TP 2→5, FN 5→2`), `#03 S_11833627.jpg` (bắt đủ `7/7`, giảm 2 FP), `#07 S_12415940.jpg` (sửa 1 lỗi nhầm lớp thành TP), `#09 S_11073923.jpg` (giảm mạnh FP trên `CS` từ `8→4`, đánh đổi +1 FN), `#11 S_12455769.jpg` (giảm 1 FP), `#14 S_11044086.jpg` (giảm 1 FP).
  - **Baseline tốt hơn (`1` ảnh)**: `#02 S_11082892.jpg` (Proposed thêm 1 FP: `FP 0→1`).
  - **Ngang nhau (`13` ảnh)**: trong đó `10` ảnh cả hai bắt hoàn hảo `0` lỗi; riêng `#19 0428369.jpg` Baseline bị `1 FP` còn Proposed bị `1 MisCls` (cùng tổng 1 lỗi).

---

## 5. Kết luận cân bằng & Hạn chế thực nghiệm

1. **Điểm mạnh**: Trên tập Test chuẩn chung `Ultralytics 8.4.218`, `YOLO11s Proposed (Mod-CIoU + NWD)` cải thiện đồng thời **`Precision` (`+1.66 pp`)**, **`Recall` (`+0.44 pp`)**, **`F1` (`+1.05 pp`)** và **`mAP@0.5` (`+0.56 pp`)** (tăng `AP50` ở 6/9 lớp và giảm 11 lỗi trên bộ 20 ảnh Test chung) mà **không thêm tham số (`9.43M`)** hay làm chậm tốc độ suy luận (`60.25 FPS`).
2. **Hạn chế cần thừa nhận trung thực (KHÔNG khẳng định vượt trội toàn diện)**:
   - **`Test mAP@0.5:0.95` giảm nhẹ `-0.24 pp`** (`51.52% → 51.28%`), chủ yếu do giảm độ khít biên ở lớp `SH` (`-1.86 pp`), `SP` (`-0.61 pp`) và `HB` (`-0.55 pp`).
   - **Chỉ thử nghiệm trên 1 seed (`seed=42`)**, chưa có đánh giá đa seed để khẳng định ý nghĩa thống kê.
   - **Tập Test đã từng được đánh giá sớm trong notebook Ablation lịch sử GĐ 3** (đã ghi nhận minh bạch ở GĐ 3–4; không dùng Test để chọn lại cấu hình).
   - **Khác biệt bản vá nhỏ Ultralytics** lúc huấn luyện (`8.4.219` ở GĐ 2, `8.4.227` ở GĐ 4) so với bản đánh giá thống nhất (`8.4.218`), tuy nhiên cả 3 checkpoint đã xác minh tương thích 100% và `113/115` khóa `train_args` giống hệt nhau.
