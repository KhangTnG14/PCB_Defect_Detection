# Ghi chú kiến trúc model C

- Baseline được giao: yolov8s, hạng 3 trong phương án cải tiến 2; hạng gốc 6/7 theo validation mAP50-95.
- Checkpoint đối chứng gốc: D:\CK_DEEP\outputs\stage3_input_extracted\yolov8s\yolov8s_640_s42_best.pt; baseline Detect 3 tầng P3-P5.
- P2: thêm nhánh đặc trưng stride 4 (P2/4) và đầu Detect bốn mức P2-P5.
- Attention: không dùng CBAM trong cấu hình thắng.
- Loss vật thể nhỏ: không bật trong cấu hình thắng.
- Cấu hình Stage 4 chọn theo validation mAP50-95: baseline.
- Ablation chỉ dùng validation; không chạy test ở bước này.
