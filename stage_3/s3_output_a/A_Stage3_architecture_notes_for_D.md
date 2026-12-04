# GHI CHÚ KIẾN TRÚC MODEL HẠNG 1 (`YOLO11s` — GIAI ĐOẠN 3A) BÀN GIAO CHO THÀNH VIÊN D VẼ SƠ ĐỒ

## 1. Các cấu trúc đã thử nghiệm trong Ablation Study Giai đoạn 3A
1. **Kiến trúc gốc `YOLO11s`** (`Layer 0..22` + `Detect(P3/8, P4/16, P5/32)`, `9.43M` params).
2. **Biến thể `(1) +P2` (`custom_archs/yolo11s_p2.yaml`)**:
   - Giữ nguyên `Layer 0..22`, bổ sung nhánh `P2/4` ($160\times 160$) ở `Layer 23..25` (`Upsample(Layer 16) -> Concat(Layer 2) -> C3k2(64)`), chuyển đầu ra thành 4 tỷ lệ `Detect([25, 16, 19, 22])` (`9.45M` params).
3. **Biến thể `(2) +CBAM` (`custom_archs/yolo11s_cbam.yaml`)**:
   - Giữ nguyên `Layer 0..22`, chèn `CBAMBlock` (Channel + Spatial Attention trong `custom_archs/custom_modules_A.py`) vào 3 đầu ra Neck (`Layer 23: CBAM(128)`, `Layer 24: CBAM(256)`, `Layer 25: CBAM(512)`) trước `Detect([23, 24, 25])` (`9.47M` params).
4. **Biến thể `(3) +NWD-WIoU Small-Object Loss` — MÔ HÌNH ĐƯỢC CHỌN CHO GIAI ĐOẠN 4A**:
   - Giữ nguyên toàn bộ kiến trúc nhẹ & tốc độ cao của `YOLO11s` (`Backbone C3k2 + SPPF + C2PSA`, `Neck PAN-FPN`, `3-Scale Anchor-Free Decoupled Detect Head`, `9.43M` params, `56.29 FPS`).
   - **Cải tiến tại khối Huấn luyện / Hàm mất mát hồi quy hộp giới hạn (`BboxLoss` trong `custom_archs/custom_modules_A.py`)**:
     - Thay hàm `CIoU Loss` mặc định bằng hàm kết hợp **Normalized Wasserstein Distance (`NWD`) + Wise-IoU (`WIoU`)**:
       $$\mathcal{L}_{\text{box}} = 0.65 \cdot (1 - \text{CIoU})\exp\big(0.35(1 - \text{CIoU}_{\text{detach}})\big) + 0.35 \cdot \left(1 - \exp\left(-\frac{W_2(\mathcal{N}_p, \mathcal{N}_t)}{C}\right)\right)$$
     - Trong đó $W_2^2(\mathcal{N}_p, \mathcal{N}_t) = (c_{x1}-c_{x2})^2 + (c_{y1}-c_{y2})^2 + \frac{(w_1-w_2)^2 + (h_1-h_2)^2}{4}$ và $C = 12.0$.
5. **Biến thể `(4) Combined` (`custom_archs/yolo11s_p2_cbam_proposed.yaml`)**:
   - Ghép cả `P2/4` + `CBAMBlock` (4 đầu ra `Layer 26..29`) + `NWD-WIoU Loss` (`9.50M` params).

## 2. Gợi ý vẽ Sơ đồ Kiến trúc cho Mô hình Đề xuất của Thành viên A (`YOLO11s-NWD`)
Khi D vẽ sơ đồ kiến trúc cho Model Hạng 1 (`YOLO11s-NWD-WIoU`):
- Vẽ chuẩn khối **Input ($640\times 640$) $\rightarrow$ Backbone (`Conv`, `C3k2`, `SPPF`, `C2PSA`) $\rightarrow$ Neck (`FPN + PAN` đa tỷ lệ `P3/8, P4/16, P5/32`) $\rightarrow$ Decoupled Detect Head (`Box + Cls`)**.
- **Nhấn mạnh (tô màu nổi bật) ở khối `Training Loss Branch`**: `DFL Loss + BCE Cls Loss + Proposed Hybrid Small-Object Box Loss (0.65 Wise-IoU + 0.35 NWD Gaussian 2D)`.
