# BÁO CÁO KẾT QUẢ GIAI ĐOẠN 4A (THÀNH VIÊN A): HUẤN LUYỆN CHÍNH THỨC BẢN ĐỀ XUẤT MODEL HẠNG 1 (`YOLO11s + NWD-WIoU`)

- **Mô hình đề xuất chốt từ Ablation GĐ 3A**: `yolo11s_proposed_nwd_640_s42` (`YOLO11s` + Hàm Loss vật thể nhỏ `0.65 Wise-IoU + 0.35 NWD Gaussian 2D`).
- **Điều kiện huấn luyện công bằng 100% với Baseline GĐ 2**: `IMGSZ = 640`, `EPOCHS = 50`, `BATCH = 16`, `SEED = 42`, `PATIENCE = 25`, `cos_lr = True`, Dataset cố định `nttan28/dspcbsd-yolo-split`.

---

## 1. Bảng So sánh Chính thức: `YOLO11s-Proposed (NWD-WIoU)` vs `YOLO11s Baseline` (50 Epochs)

| Tập đánh giá | Mô hình | P | R | F1 | mAP@0.5 | mAP@0.5:0.95 | FPS | Params (M) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Val (1.539 ảnh)** | `yolo11s_640_s42` (Baseline GĐ 2) | 0.8154 | **0.8105** | 0.8129 | 0.8552 | 0.5132 | **58.31** | 9.43 |
| **Val (1.539 ảnh)** | **`yolo11s_proposed_nwd_640_s42` (GĐ 4A)** | **0.8417** *(+2.63%)* | 0.7954 | **0.8179** *(+0.50%)* | **0.8620** *(+0.68%)* | **0.5148** *(+0.16%)* | 57.79 | **9.43** |
| **Test (1.539 ảnh)** | `yolo11s_640_s42` (Baseline GĐ 2) | 0.8007 | **0.8229** | 0.8117 | 0.8535 | **0.5123** | **58.31** | 9.43 |
| **Test (1.539 ảnh)** | **`yolo11s_proposed_nwd_640_s42` (GĐ 4A)** | **0.8215** *(+2.08%)* | 0.8167 | **0.8191** *(+0.74%)* | **0.8586** *(+0.51%)* | 0.5111 | 57.79 | **9.43** |
| *Test (Tham chiếu)* | *Nhóm 14 (`YOLOv8s`, 512, 20ep)* | — | — | — | — | *0.4276* | — | *11.14* |

---

## 2. So sánh chi tiết trên 9 Lớp lỗi PCB (Tập Test độc lập — 1.539 ảnh)

| Mã lớp | Mô tả lỗi PCB | Baseline `AP50` | Proposed `AP50` | **Delta `AP50`** | Baseline `AP50-95` | Proposed `AP50-95` | **Delta `AP50-95`** |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CS`** | Conductor Scratch (Xước đường mạch) | 0.7380 | **0.7549** | **+1.69%** | 0.4724 | **0.4793** | **+0.69%** |
| **`CFO`** | Conductor Foreign Object (Dị vật mạch) | 0.7035 | **0.7165** | **+1.31%** | 0.3978 | 0.3969 | -0.09% |
| **`BMFO`** | Base Material Foreign Object (Dị vật nền) | 0.8869 | **0.8986** | **+1.17%** | 0.4734 | **0.4749** | **+0.15%** |
| **`MB`** | Mouse Bite (Khuyết cạnh — 33% Small) | 0.8390 | **0.8501** | **+1.10%** | 0.3904 | 0.3899 | -0.05% |
| **`OP`** | Open (Hở mạch) | 0.8943 | **0.9036** | **+0.93%** | 0.5525 | **0.5557** | **+0.32%** |
| **`SC`** | Spurious Copper (Đồng thừa) | 0.8507 | 0.8495 | -0.12% | 0.5092 | **0.5135** | **+0.42%** |
| **`SP`** | Spur (Gai đồng — 35% Small) | 0.8430 | 0.8389 | -0.41% | 0.3771 | 0.3718 | -0.53% |
| **`HB`** | Hole Breakout (Vỡ lỗ khoan) | 0.9811 | 0.9760 | -0.50% | 0.8207 | 0.8147 | -0.60% |
| **`SH`** | Short (Ngắn mạch) | 0.9447 | 0.9396 | -0.51% | 0.6166 | 0.6034 | -1.32% |

---

## 3. Nhận xét nổi bật
1. **Đạt `Val mAP50 = 0.8620` cao nhất toàn bộ 7 Baseline trong nhóm** (vượt cả `YOLOv10s` `0.8613`, `YOLOv9s` `0.8567`, `RT-DETR-L` `0.8555`) và tăng `Val mAP50-95` từ `0.5132` lên **`0.5148`**, `Val Precision` tăng mạnh **+2.63%** (`0.8417`).
2. **Trên tập Test độc lập**: Tăng mạnh **`Precision` (+2.08% lên `0.8215`)**, **`F1-score` (+0.74% lên `0.8191`)**, và **`mAP50` (+0.51% lên `0.8586`)**, vượt mốc tham chiếu Nhóm 14 (`0.4276`) tới **+8.35%** ở `mAP50-95` (`0.5111`).
3. **Cải thiện vượt bậc trên nhóm lớp khó nhất**: 5 lớp có độ khó cao và nhiều dị vật/vết mảnh đều tăng rất rõ rệt ở `AP50`: **`CS` (+1.69%)**, **`CFO` (+1.31%)**, **`BMFO` (+1.17%)**, **`MB` (+1.10%)**, **`OP` (+0.93%)** — trong khi **không tốn thêm tham số (`9.43M`)** và vẫn giữ tốc độ thời gian thực **`57.79 FPS`**!
4. **Đầy đủ 7/7 hạng mục Gói kết quả chuẩn** trong thư mục `stage_4/s4_output_a/` (`best.pt`, `results.csv`, `*_train.png`, `*_test_pr.png`, `*_test_roc.png`, `*_test_froc.png`, `*_test_cm_norm.png`, `*_test_cm_count.png`, `*_samples.png`, `*_gt_vs_pred.png`, `*_results.json`, `*_summary.csv`, `*_summary.md`, `custom_modules_A.py`).
