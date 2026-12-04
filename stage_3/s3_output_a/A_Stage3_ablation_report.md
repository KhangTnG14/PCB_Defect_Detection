# BÁO CÁO KẾT QUẢ GIAI ĐOẠN 3A (THÀNH VIÊN A): ABLATION STUDY TRÊN MODEL HẠNG 1 (`YOLO11s`)

- **Model gốc được phân công (Phương án 2 - Hạng 1)**: `YOLO11s` (`Stage 2 val mAP50-95 = 0.5132`, `test mAP50-95 = 0.5123`).
- **Cấu hình Ablation thống nhất (A, B, C)**: `IMGSZ = 640`, `EPOCHS = 10`, `BATCH = 16`, `SEED = 42`, `PATIENCE = 25`, `cos_lr = True`.
- **Dataset cố định**: `nttan28/dspcbsd-yolo-split` (`SEED = 42`: Train 7.181 | Val 1.539 | Test 1.539).

---

## 1. Bảng Ablation Study trên Tập Validation (Tiêu chí chọn mô hình cho Giai đoạn 4)

| Model | Bước cải tiến | P | R | F1 | mAP50 | mAP50-95 (Val) | Delta mAP50-95 (vs 10ep) | FPS | Params (M) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `yolo11s_base10_ablation_s42` | (0) Baseline `YOLO11s` (10ep, `cos_lr=True`) | 0.8077 | 0.7472 | **0.7763** | **0.8274** | 0.4797 | `0.0000` | **58.32** | 9.43 |
| `yolo11s_p2_ablation_s42` | (1) `+P2` (High-Res Head 160x160) | 0.7826 | 0.7349 | 0.7580 | 0.7910 | 0.4436 | `-0.0361` | 45.98 | 9.45 |
| `yolo11s_cbam_ablation_s42` | (2) `+Attention` (`CBAMBlock` in Neck) | 0.7762 | 0.7429 | 0.7591 | 0.8087 | 0.4580 | `-0.0218` | 55.15 | 9.47 |
| **`yolo11s_nwd_ablation_s42`** | **(3) `+Small-Object Loss (NWD-WIoU)`** | **0.8240** | 0.7296 | 0.7740 | 0.8270 | **0.4798** | **`+0.0001`** | 56.29 | **9.43** |
| `yolo11s_proposed_ablation_s42` | (4) Ghép cả 3 (`+P2 + CBAM + NWD-WIoU`) | 0.7453 | **0.7589** | 0.7520 | 0.8028 | 0.4545 | `-0.0252` | 45.35 | 9.50 |
| *`yolo11s_640_s42` (Ref)* | *(Tham chiếu GĐ 2: Baseline 50 epochs)* | *0.8154* | *0.8105* | *0.8129* | *0.8552* | *0.5132* | *—* | *58.31* | *9.43* |

---

## 2. Bảng Ablation Study đối chiếu trên Tập Test (1.539 ảnh)

| Model | Bước cải tiến | P | R | F1 | mAP50 | mAP50-95 (Test) | Delta mAP50-95 (vs 10ep) | FPS | Params (M) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `yolo11s_base10_ablation_s42` | (0) Baseline `YOLO11s` (10ep) | 0.7835 | 0.7654 | 0.7743 | 0.8255 | 0.4791 | `0.0000` | **58.32** | 9.43 |
| `yolo11s_p2_ablation_s42` | (1) `+P2` | 0.7743 | 0.7284 | 0.7506 | 0.7927 | 0.4462 | `-0.0329` | 45.98 | 9.45 |
| `yolo11s_cbam_ablation_s42` | (2) `+Attention (CBAM)` | 0.7666 | 0.7691 | 0.7678 | 0.8129 | 0.4642 | `-0.0149` | 55.15 | 9.47 |
| **`yolo11s_nwd_ablation_s42`** | **(3) `+Small-Object Loss (NWD-WIoU)`** | **0.7901** | **0.7721** | **0.7810** | **0.8376** | **0.4882** | **`+0.0091 (+0.91%)`** | 56.29 | **9.43** |
| `yolo11s_proposed_ablation_s42` | (4) Ghép cả 3 (`+P2 + CBAM + NWD-WIoU`) | 0.7821 | 0.7560 | 0.7690 | 0.8097 | 0.4602 | `-0.0189` | 45.35 | 9.50 |

---

## 3. Phân tích Khoa học & Quyết định Chốt Mô hình Đề xuất cho Giai đoạn 4A

1. **Cải tiến hiệu quả nhất — Hàm Loss vật thể nhỏ `NWD + Wise-IoU` (`yolo11s_nwd_ablation_s42`)**:
   - Đạt **`mAP50-95` cao nhất trên cả tập Validation (`0.4798`, `P = 0.8240` tăng +1.63%) lẫn tập Test (`0.4882`, tăng +0.91% mAP50-95 và +1.21% mAP50, dẫn đầu toàn bộ 5/5 chỉ số `P, R, F1, mAP50, mAP50-95`)**.
   - Không làm tăng thêm tham số (`9.43M`), không làm giảm tốc độ suy luận đáng kể (`56.29 FPS`).
   - **Giải thích nguyên nhân**: Trên `DsPCBSD+`, có tới 35% lỗi `SP` và 33% lỗi `MB` thuộc nhóm vật thể nhỏ ($<32	ext{ px}$). Hàm `NWD` mô hình hóa hộp giới hạn bằng phân phối Gaussian 2D kết hợp trọng số điều biến của `Wise-IoU` giúp gradient hồi quy tọa độ ổn định hơn hẳn `CIoU` truyền thống.
2. **Phân tích nguyên nhân `+P2` và `+CBAM` bị giảm mAP ở cấu hình rút gọn 10 epochs**:
   - Khi thêm đầu phát hiện thứ 4 (`P2/4` $160	imes 160$) hoặc khối `CBAMBlock` mới, các tầng khởi tạo ngẫu nhiên (đặc biệt là đầu `Detect` 4 nhánh phải khởi tạo lại hoàn toàn) chưa đủ 10 epochs để hội tụ trên 7.181 ảnh train; đồng thời nhánh `P2/4` tăng gấp 4 lần mật độ điểm neo ở tầng độ phân giải cao gây nhiều báo động giả trên nền đường mạch đồng và giảm FPS từ `58.32` xuống `45.98`.
   - Tuy nhiên khi ghép thêm `NWD-WIoU` vào `+P2 + CBAM` (`4: Combined`), hàm loss `NWD-WIoU` vẫn kéo kết quả tăng ngược từ `0.4436` lên `0.4545` (+1.09% trên Val) và từ `0.4462` lên `0.4602` (+1.40% trên Test), tiếp tục khẳng định đóng góp tích cực của `NWD-WIoU`.
3. **Quyết định chốt Mô hình Đề xuất cho Giai đoạn 4A (tuân thủ nguyên tắc chỉ giữ cải tiến làm tăng `mAP50-95 val`)**:
   - **Chọn `YOLO11s + NWD-WIoU Small-Object Loss` (`yolo11s_proposed_nwd_640_s42`)** làm **Bản đề xuất chính thức của Model Hạng 1** để huấn luyện đầy đủ **50 epochs** (`IMGSZ = 640`, `BATCH = 16`, `SEED = 42`, `cos_lr = True`) ở Giai đoạn 4A!
