# Ghi chú kiến trúc model C

- Baseline được giao: yolov8s, hạng 3 trong phương án cải tiến 2; hạng gốc 6/7 theo validation mAP50-95.
- P2: thêm nhánh đặc trưng stride 4 (P2/4) và đầu Detect bốn mức P2–P5.
- Attention: không dùng CBAM trong cấu hình thắng.
- Loss vật thể nhỏ: không bật trong cấu hình thắng.
- Cấu hình ablation được chọn theo validation mAP50-95: baseline.
- Kết quả từng cấu hình xem trong C_ablation_table.csv; không chọn bằng test.
