# Cấu trúc dự án PCB Defect Detection

Tài liệu này mô tả cây thư mục và vai trò các thành phần có trong repository tại thời điểm kiểm kê. Cây bên dưới không bao gồm metadata nội bộ của Git (`.git/`); các tệp artifact bị `.gitignore` loại trừ nhưng đang có trên máy được liệt kê riêng ở cuối.

## Cây thư mục

```text
PCB_DeepLearning/
|-- .gitignore
|-- STAGE1_DATA_REPORT.md
|-- STAGE2_BASELINES_REPORT_A.md
|-- data.yaml
|-- draw_optical_system.py
|-- pcb_utils.py
|-- shared_baseline_config.json
|-- structure.md
|-- figures/
|   |-- A_baselines_ap_per_class.png
|   |-- yolo11s_640_s42_test_cm_count.png
|   |-- yolo11s_640_s42_test_cm_norm.png
|   |-- yolo11s_640_s42_test_froc.png
|   |-- yolo11s_640_s42_test_pr.png
|   |-- yolo11s_640_s42_test_roc.png
|   |-- yolo11s_640_s42_train.png
|   |-- yolov8s_640_s42_test_cm_count.png
|   |-- yolov8s_640_s42_test_cm_norm.png
|   |-- yolov8s_640_s42_test_froc.png
|   |-- yolov8s_640_s42_test_pr.png
|   |-- yolov8s_640_s42_test_roc.png
|   `-- yolov8s_640_s42_train.png
|-- image/
|   |-- optical_system_draft.png
|   `-- optical_system_draft.svg
|-- notebooks/
|   |-- A_Stage1_Data_Prep_DsPCBSD.ipynb
|   |-- A_Stage2_Baselines_YOLOv8s_YOLO11s.ipynb
|   `-- pcb-yolo-template.ipynb
|-- smoke_test/
|   |-- smoke_rtdetr_l_summary.md
|   `-- figures/
|       |-- smoke_rtdetr_l_gt_vs_pred.png
|       |-- smoke_rtdetr_l_samples.png
|       |-- smoke_rtdetr_l_test_cm_count.png
|       |-- smoke_rtdetr_l_test_cm_norm.png
|       |-- smoke_rtdetr_l_test_froc.png
|       |-- smoke_rtdetr_l_test_pr.png
|       |-- smoke_rtdetr_l_test_roc.png
|       `-- smoke_rtdetr_l_train.png
|-- stage_1/
|   `-- b_output/
|       |-- stage1_bbox_size_distribution.csv
|       |-- stage1_check_class_by_split.csv
|       |-- stage1_check_split.csv
|       |-- stage1_class_statistics.csv
|       |-- stage1_eda_charts.png
|       `-- stage1_split_manifest_seed42.csv
|-- stage_2/
|   |-- s2_output_a/
|   |   |-- A_baselines_per_class_ap50.csv
|   |   |-- A_baselines_test_summary.csv
|   |   |-- A_baselines_test_summary.md
|   |   |-- A_baselines_val_summary.csv
|   |   |-- gpu_budget_estimate.csv
|   |   |-- yolo11s_640_s42/
|   |   |   |-- yolo11s_640_s42.log
|   |   |   |-- yolo11s_640_s42_results.csv
|   |   |   |-- yolo11s_640_s42_results.json
|   |   |   |-- yolo11s_640_s42_summary.csv
|   |   |   `-- yolo11s_640_s42_summary.md
|   |   `-- yolov8s_640_s42/
|   |       |-- yolov8s_640_s42.log
|   |       |-- yolov8s_640_s42_results.csv
|   |       |-- yolov8s_640_s42_results.json
|   |       |-- yolov8s_640_s42_summary.csv
|   |       `-- yolov8s_640_s42_summary.md
|   |-- s2_output_b/
|   |   `-- rtdetr_l_640_s42/
|   |       |-- rtdetr_l_640_s42.log
|   |       |-- rtdetr_l_640_s42_args.yaml
|   |       |-- rtdetr_l_640_s42_epoch_time.csv
|   |       |-- rtdetr_l_640_s42_results.csv
|   |       |-- rtdetr_l_640_s42_results.json
|   |       |-- rtdetr_l_640_s42_summary.csv
|   |       |-- rtdetr_l_640_s42_summary.md
|   |       |-- rtdetr_l_640_s42_train.log
|   |       |-- eval/
|   |       |   |-- rtdetr_l_640_s42_test/
|   |       |   |   |-- BoxF1_curve.png
|   |       |   |   |-- BoxPR_curve.png
|   |       |   |   |-- BoxP_curve.png
|   |       |   |   |-- BoxR_curve.png
|   |       |   |   |-- confusion_matrix.png
|   |       |   |   |-- confusion_matrix_normalized.png
|   |       |   |   |-- val_batch0_labels.jpg
|   |       |   |   |-- val_batch0_pred.jpg
|   |       |   |   |-- val_batch1_labels.jpg
|   |       |   |   |-- val_batch1_pred.jpg
|   |       |   |   |-- val_batch2_labels.jpg
|   |       |   |   `-- val_batch2_pred.jpg
|   |       |   `-- rtdetr_l_640_s42_val/
|   |       |       |-- BoxF1_curve.png
|   |       |       |-- BoxPR_curve.png
|   |       |       |-- BoxP_curve.png
|   |       |       |-- BoxR_curve.png
|   |       |       |-- confusion_matrix.png
|   |       |       |-- confusion_matrix_normalized.png
|   |       |       |-- val_batch0_labels.jpg
|   |       |       |-- val_batch0_pred.jpg
|   |       |       |-- val_batch1_labels.jpg
|   |       |       |-- val_batch1_pred.jpg
|   |       |       |-- val_batch2_labels.jpg
|   |       |       `-- val_batch2_pred.jpg
|   |       `-- figures/
|   |           |-- rtdetr_l_640_s42_fixed_samples.png
|   |           |-- rtdetr_l_640_s42_gt_vs_pred.png
|   |           |-- rtdetr_l_640_s42_test_cm_count.png
|   |           |-- rtdetr_l_640_s42_test_cm_norm.png
|   |           |-- rtdetr_l_640_s42_test_froc.png
|   |           |-- rtdetr_l_640_s42_test_pr.png
|   |           |-- rtdetr_l_640_s42_test_roc.png
|   |           `-- rtdetr_l_640_s42_train.png
|   |-- s2_output_c/
|   |   |-- C_baselines_per_class_ap50.csv
|   |   |-- C_baselines_per_class_ap50_95.csv
|   |   |-- C_baselines_test_summary.csv
|   |   |-- C_baselines_test_summary.md
|   |   |-- C_baselines_val_summary.csv
|   |   |-- C_fixed_test_set_status.md
|   |   |-- C_gpu_budget_estimate.csv
|   |   |-- fixed_test_images.csv
|   |   |-- shared_baseline_config.json
|   |   |-- yolo11n_640_s42.log
|   |   |-- yolo11n_640_s42_epoch_time.csv
|   |   |-- yolo11n_640_s42_results.csv
|   |   |-- yolo11n_640_s42_results.json
|   |   |-- yolo11n_640_s42_summary.csv
|   |   |-- yolo11n_640_s42_summary.md
|   |   |-- yolov8n_640_s42.log
|   |   |-- yolov8n_640_s42_epoch_time.csv
|   |   |-- yolov8n_640_s42_results.csv
|   |   |-- yolov8n_640_s42_results.json
|   |   |-- yolov8n_640_s42_summary.csv
|   |   |-- yolov8n_640_s42_summary.md
|   |   |-- eval/
|   |   |   |-- yolo11n_640_s42_test/
|   |   |   |   |-- BoxF1_curve.png
|   |   |   |   |-- BoxPR_curve.png
|   |   |   |   |-- BoxP_curve.png
|   |   |   |   |-- BoxR_curve.png
|   |   |   |   |-- confusion_matrix.png
|   |   |   |   `-- confusion_matrix_normalized.png
|   |   |   |-- yolo11n_640_s42_val/
|   |   |   |   |-- BoxF1_curve.png
|   |   |   |   |-- BoxPR_curve.png
|   |   |   |   |-- BoxP_curve.png
|   |   |   |   |-- BoxR_curve.png
|   |   |   |   |-- confusion_matrix.png
|   |   |   |   `-- confusion_matrix_normalized.png
|   |   |   |-- yolov8n_640_s42_test/
|   |   |   |   |-- BoxF1_curve.png
|   |   |   |   |-- BoxPR_curve.png
|   |   |   |   |-- BoxP_curve.png
|   |   |   |   |-- BoxR_curve.png
|   |   |   |   |-- confusion_matrix.png
|   |   |   |   `-- confusion_matrix_normalized.png
|   |   |   `-- yolov8n_640_s42_val/
|   |   |       |-- BoxF1_curve.png
|   |   |       |-- BoxPR_curve.png
|   |   |       |-- BoxP_curve.png
|   |   |       |-- BoxR_curve.png
|   |   |       |-- confusion_matrix.png
|   |   |       `-- confusion_matrix_normalized.png
|   |   `-- figures/
|   |       |-- C_baselines_ap50_per_class.png
|   |       |-- C_baselines_val_comparison.png
|   |       |-- yolo11n_640_s42_fixed_test_predictions.png
|   |       |-- yolo11n_640_s42_test_cm_count.png
|   |       |-- yolo11n_640_s42_test_cm_norm.png
|   |       |-- yolo11n_640_s42_test_froc.png
|   |       |-- yolo11n_640_s42_test_pr.png
|   |       |-- yolo11n_640_s42_test_roc.png
|   |       |-- yolo11n_640_s42_train.png
|   |       |-- yolov8n_640_s42_fixed_test_predictions.png
|   |       |-- yolov8n_640_s42_test_cm_count.png
|   |       |-- yolov8n_640_s42_test_cm_norm.png
|   |       |-- yolov8n_640_s42_test_froc.png
|   |       |-- yolov8n_640_s42_test_pr.png
|   |       |-- yolov8n_640_s42_test_roc.png
|   |       `-- yolov8n_640_s42_train.png
|   `-- s2_output_d/
|       |-- yolov10s_640_s42_bundle/
|       |   |-- yolov10s_640_s42.log
|       |   |-- yolov10s_640_s42_results.csv
|       |   |-- yolov10s_640_s42_results.json
|       |   |-- yolov10s_640_s42_summary.csv
|       |   |-- yolov10s_640_s42_summary.md
|       |   |-- yolov8s_640_s42.log
|       |   |-- eval/
|       |   |   |-- yolov10s_640_s42_test/
|       |   |   |   |-- BoxF1_curve.png
|       |   |   |   |-- BoxPR_curve.png
|       |   |   |   |-- BoxP_curve.png
|       |   |   |   |-- BoxR_curve.png
|       |   |   |   |-- confusion_matrix.png
|       |   |   |   |-- confusion_matrix_normalized.png
|       |   |   |   |-- val_batch0_labels.jpg
|       |   |   |   |-- val_batch0_pred.jpg
|       |   |   |   |-- val_batch1_labels.jpg
|       |   |   |   |-- val_batch1_pred.jpg
|       |   |   |   |-- val_batch2_labels.jpg
|       |   |   |   `-- val_batch2_pred.jpg
|       |   |   `-- yolov10s_640_s42_val/
|       |   |       |-- BoxF1_curve.png
|       |   |       |-- BoxPR_curve.png
|       |   |       |-- BoxP_curve.png
|       |   |       |-- BoxR_curve.png
|       |   |       |-- confusion_matrix.png
|       |   |       |-- confusion_matrix_normalized.png
|       |   |       |-- val_batch0_labels.jpg
|       |   |       |-- val_batch0_pred.jpg
|       |   |       |-- val_batch1_labels.jpg
|       |   |       |-- val_batch1_pred.jpg
|       |   |       |-- val_batch2_labels.jpg
|       |   |       `-- val_batch2_pred.jpg
|       |   `-- figures/
|       |       |-- yolov10s_640_s42_gt_vs_pred.png
|       |       |-- yolov10s_640_s42_samples.png
|       |       |-- yolov10s_640_s42_test_cm_count.png
|       |       |-- yolov10s_640_s42_test_cm_norm.png
|       |       |-- yolov10s_640_s42_test_froc.png
|       |       |-- yolov10s_640_s42_test_pr.png
|       |       |-- yolov10s_640_s42_test_roc.png
|       |       `-- yolov10s_640_s42_train.png
|       `-- yolov9s_640_s42_bundle/
|           |-- yolov9s_640_s42.log
|           |-- yolov9s_640_s42_results.csv
|           |-- yolov9s_640_s42_results.json
|           |-- yolov9s_640_s42_summary.csv
|           |-- yolov9s_640_s42_summary.md
|           |-- eval/
|           |   |-- yolov9s_640_s42_test/
|           |   |   |-- BoxF1_curve.png
|           |   |   |-- BoxPR_curve.png
|           |   |   |-- BoxP_curve.png
|           |   |   |-- BoxR_curve.png
|           |   |   |-- confusion_matrix.png
|           |   |   |-- confusion_matrix_normalized.png
|           |   |   |-- val_batch0_labels.jpg
|           |   |   |-- val_batch0_pred.jpg
|           |   |   |-- val_batch1_labels.jpg
|           |   |   |-- val_batch1_pred.jpg
|           |   |   |-- val_batch2_labels.jpg
|           |   |   `-- val_batch2_pred.jpg
|           |   `-- yolov9s_640_s42_val/
|           |       |-- BoxF1_curve.png
|           |       |-- BoxPR_curve.png
|           |       |-- BoxP_curve.png
|           |       |-- BoxR_curve.png
|           |       |-- confusion_matrix.png
|           |       |-- confusion_matrix_normalized.png
|           |       |-- val_batch0_labels.jpg
|           |       |-- val_batch0_pred.jpg
|           |       |-- val_batch1_labels.jpg
|           |       |-- val_batch1_pred.jpg
|           |       |-- val_batch2_labels.jpg
|           |       `-- val_batch2_pred.jpg
|           `-- figures/
|               |-- yolov9s_640_s42_gt_vs_pred.png
|               |-- yolov9s_640_s42_samples.png
|               |-- yolov9s_640_s42_test_cm_count.png
|               |-- yolov9s_640_s42_test_cm_norm.png
|               |-- yolov9s_640_s42_test_froc.png
|               |-- yolov9s_640_s42_test_pr.png
|               |-- yolov9s_640_s42_test_roc.png
|               `-- yolov9s_640_s42_train.png
`-- stage_3/
    |-- README.md
    |-- s3_output_a/
    |   |-- A_Stage3_Ablation_P2_SmallLoss_executed.ipynb
    |   |-- A_Stage3_ablation_report.md
    |   |-- A_Stage3_ablation_test.csv
    |   |-- A_Stage3_ablation_val.csv
    |   |-- A_Stage3_architecture_notes_for_D.md
    |   |-- custom_archs/
    |   |   |-- custom_modules_A.py
    |   |   |-- yolo11s_cbam.yaml
    |   |   |-- yolo11s_p2.yaml
    |   |   `-- yolo11s_p2_cbam_proposed.yaml
    |   `-- figures/
    |       |-- yolo11s_base10_ablation_s42_train.png
    |       |-- yolo11s_cbam_ablation_s42_train.png
    |       |-- yolo11s_nwd_ablation_s42_train.png
    |       |-- yolo11s_p2_ablation_s42_train.png
    |       `-- yolo11s_proposed_ablation_s42_train.png
    |-- s3_output_b/
    |   |-- ablation_curves.png
    |   |-- ablation_per_class_AP50_95.csv
    |   |-- ablation_results.json
    |   |-- ablation_table.csv
    |   |-- pcb_mods.py
    |   |-- yolo11n_ablation.log
    |   |-- yolo11n_0_base_640_s42_e10_args.yaml
    |   |-- yolo11n_0_base_640_s42_e10_epoch_time.csv
    |   |-- yolo11n_0_base_640_s42_e10_results.csv
    |   |-- yolo11n_1_p2_640_s42_e10_args.yaml
    |   |-- yolo11n_1_p2_640_s42_e10_epoch_time.csv
    |   |-- yolo11n_1_p2_640_s42_e10_results.csv
    |   |-- yolo11n_2_cbam_640_s42_e10_args.yaml
    |   |-- yolo11n_2_cbam_640_s42_e10_epoch_time.csv
    |   |-- yolo11n_2_cbam_640_s42_e10_results.csv
    |   |-- yolo11n_3_nwd_640_s42_e10_args.yaml
    |   |-- yolo11n_3_nwd_640_s42_e10_epoch_time.csv
    |   |-- yolo11n_3_nwd_640_s42_e10_results.csv
    |   |-- yolo11n_3b_nwd_r02_640_s42_e10_args.yaml
    |   |-- yolo11n_3b_nwd_r02_640_s42_e10_epoch_time.csv
    |   |-- yolo11n_3b_nwd_r02_640_s42_e10_results.csv
    |   |-- yolo11n_4_combo_p2_cbam_nwd_640_s42_e10_args.yaml
    |   |-- yolo11n_4_combo_p2_cbam_nwd_640_s42_e10_epoch_time.csv
    |   |-- yolo11n_4_combo_p2_cbam_nwd_640_s42_e10_results.csv
    |   |-- cfg/
    |   |   |-- yolo11n-cbam.yaml
    |   |   |-- yolo11n-p2-cbam.yaml
    |   |   `-- yolo11n-p2.yaml
    |   |-- eval/
    |   |   |-- yolo11n_0_base_640_s42_e10_val/ [trống]
    |   |   |-- yolo11n_1_p2_640_s42_e10_val/ [trống]
    |   |   |-- yolo11n_2_cbam_640_s42_e10_val/ [trống]
    |   |   |-- yolo11n_3_nwd_640_s42_e10_val/ [trống]
    |   |   |-- yolo11n_3b_nwd_r02_640_s42_e10_val/ [trống]
    |   |   `-- yolo11n_4_combo_p2_cbam_nwd_640_s42_e10_val/ [trống]
    `-- s3_output_c/
        |-- C_ablation_table.csv
        |-- C_architecture_change_notes.md
        |-- pcb_c_modules.py
        `-- yolov8s_P2.yaml
```

## Vai trò các thành phần

### Tệp ở thư mục gốc

- `data.yaml`: cấu hình dữ liệu theo định dạng Ultralytics YOLO, gồm đường dẫn gốc, các split `train`/`val`/`test` và 9 lớp lỗi PCB.
- `pcb_utils.py`: các tiện ích dùng chung cho seed/logging, đọc cấu hình dữ liệu, kiểm tra nhãn và split, huấn luyện/đánh giá mô hình, tổng hợp chỉ số và vẽ biểu đồ.
- `draw_optical_system.py`: mã Python tạo bản vẽ sơ đồ hệ quang học kiểm tra PCB/PCBA.
- `shared_baseline_config.json`: cấu hình baseline dùng chung.
- `STAGE1_DATA_REPORT.md`, `STAGE2_BASELINES_REPORT_A.md`: báo cáo tổng hợp kết quả chuẩn bị dữ liệu và baseline.
- `.gitignore`: loại trừ môi trường Python, dữ liệu gốc, weights và tệp tạm của quá trình huấn luyện khỏi Git.

### Notebook

- `notebooks/A_Stage1_Data_Prep_DsPCBSD.ipynb`: kiểm toán, thống kê và chia dữ liệu DsPCBSD+ cho Stage 1.
- `notebooks/A_Stage2_Baselines_YOLOv8s_YOLO11s.ipynb`: cấu hình và chạy baseline YOLOv8s/YOLO11s.
- `notebooks/pcb-yolo-template.ipynb`: notebook mẫu cho quy trình train/validation/test với YOLO hoặc RT-DETR.

### Kết quả theo giai đoạn

- `stage_1/b_output/`: bảng CSV về thống kê lớp/kích thước bounding box, kiểm tra nhãn và split; kèm biểu đồ EDA và manifest chia dữ liệu seed 42.
- `stage_2/s2_output_a/`: kết quả so sánh baseline YOLOv8s và YOLO11s, gồm summary, logs, metrics và ước tính ngân sách GPU.
- `stage_2/s2_output_b/`: kết quả RT-DETR-L; chứa tham số chạy, logs, bảng kết quả, biểu đồ và ảnh đánh giá riêng cho validation/test.
- `stage_2/s2_output_c/`: baseline YOLOv8n/YOLO11n, cấu hình dùng chung, tập ảnh test cố định, summary, biểu đồ và kết quả đánh giá.
- `stage_2/s2_output_d/`: các gói kết quả YOLOv9s và YOLOv10s, mỗi gói có log, metrics, biểu đồ và đánh giá validation/test. Gói YOLOv10s còn có log `yolov8s_640_s42.log`.
- `stage_3/README.md`: tài liệu giới thiệu Stage 3.
- `stage_3/s3_output_a/`: notebook, báo cáo, ghi chú kiến trúc, cấu hình/custom module YOLO11s và biểu đồ cho các thí nghiệm ablation.
- `stage_3/s3_output_b/`: kết quả ablation YOLO11n, cấu hình YAML, module tùy chỉnh, logs, tham số chạy, thời gian mỗi epoch và metrics. Các thư mục con trong `eval/` hiện đang trống.
- `stage_3/s3_output_c/`: bảng ablation, ghi chú thay đổi kiến trúc, module tùy chỉnh và cấu hình YOLOv8s P2.
- `figures/`: các hình kết quả baseline tổng hợp ở cấp dự án.
- `smoke_test/`: báo cáo và hình smoke test cho RT-DETR-L.
- `image/`: hình sơ đồ quang học ở định dạng PNG và SVG.

Các tên như `*_results.csv`, `*_results.json`, `*_summary.*`, `*_epoch_time.csv`, `*_args.yaml`, `*.log`, `Box*_curve.png`, `confusion_matrix*.png` và `val_batch*_*.jpg` là các artifact theo dõi huấn luyện/đánh giá. Nhiều nhóm thí nghiệm có cùng loại tệp nhưng được đặt trong thư mục thí nghiệm riêng.

## Dữ liệu và tệp không có trong checkout

- `data.yaml` đang trỏ tới `/kaggle/working/dspcbsd_yolo`; đây là đường dẫn tuyệt đối của môi trường Kaggle, không phải thư mục dataset trong repository này.
- Repository hiện không có các thư mục dữ liệu `datasets/`, `data/` hoặc `raw_data/`. `.gitignore` chủ động loại trừ các thư mục đó.
- Không có file weights `.pt`, `.pth` hoặc `.onnx` được Git theo dõi. Tuy nhiên, checkout hiện tại có một số weights `.pt` cục bộ đang bị ignore:
  - `stage_2/s2_output_b/rtdetr_l_640_s42/rtdetr_l_640_s42_best.pt`
  - `stage_2/s2_output_c/yolo11n_640_s42_best.pt`
  - `stage_2/s2_output_c/yolo11n_640_s42_last.pt`
  - `stage_2/s2_output_c/yolov8n_640_s42_best.pt`
  - `stage_2/s2_output_c/yolov8n_640_s42_last.pt`
  - `stage_2/s2_output_d/yolov10s_640_s42_bundle/yolov10s_640_s42_best.pt`
  - `stage_2/s2_output_d/yolov9s_640_s42_bundle/yolov9s_640_s42_best.pt`
  - `stage_3/s3_output_b/yolo11n_0_base_640_s42_e10_best.pt`
  - `stage_3/s3_output_b/yolo11n_1_p2_640_s42_e10_best.pt`
  - `stage_3/s3_output_b/yolo11n_2_cbam_640_s42_e10_best.pt`
  - `stage_3/s3_output_b/yolo11n_3_nwd_640_s42_e10_best.pt`
  - `stage_3/s3_output_b/yolo11n_3b_nwd_r02_640_s42_e10_best.pt`
  - `stage_3/s3_output_b/yolo11n_4_combo_p2_cbam_nwd_640_s42_e10_best.pt`
  - `stage_3/s3_output_c/yolov8s_640_s42_best.pt`
- Các ảnh `val_batch*_labels.jpg` và `val_batch*_pred.jpg` trong `stage_2/s2_output_c/eval/` cũng đang có trên máy nhưng bị ignore. Mỗi thư mục `yolo11n_640_s42_test/`, `yolo11n_640_s42_val/`, `yolov8n_640_s42_test/` và `yolov8n_640_s42_val/` có sáu ảnh: ba ảnh `val_batch0` đến `val_batch2` với hậu tố `_labels.jpg` và ba ảnh tương ứng với hậu tố `_pred.jpg`.
- `.gitignore` có quy tắc loại trừ cache, log/tệp tạm và thư mục tracking như `wandb/`, `mlruns/`, `runs/`. Vì vậy cây trên mô tả checkout/repository hiện tại, không bao hàm các tệp cục bộ bị ignore.
- Thư mục `.git/` là metadata của repository, không phải thành phần ứng dụng nên không liệt kê trong cây.

## Nhận xét về cách tổ chức

### Điểm hợp lý

- Phân chia `stage_1`, `stage_2`, `stage_3` giúp nhìn ra tiến trình công việc: chuẩn bị dữ liệu, baseline và thử nghiệm cải tiến.
- Các artifact huấn luyện thường được nhóm theo model/experiment và tách `eval/`, `figures/`, giúp đối chiếu các lần chạy.
- Notebook, mã tiện ích, báo cáo và cấu hình đã có tên tương đối gợi nghĩa; các kết quả có seed và image size trong tên nên dễ truy vết.
- Dữ liệu gốc và model weights được loại khỏi Git, tránh đưa các tệp lớn vào lịch sử repository.

### Điểm nên cải thiện

1. **Tên các thư mục output chưa tự mô tả.** `s2_output_a` đến `s2_output_d` và `s3_output_a` đến `s3_output_c` phụ thuộc vào quy ước bên ngoài; người mới khó biết mục tiêu của mỗi nhánh khi chỉ nhìn cây. Nên dùng tên chủ đề/mô hình, hoặc giữ mã hiện tại nhưng lập bảng ánh xạ trong README.
2. **Artifact chiếm phần lớn cấu trúc và phân tán nhiều nơi.** Hình baseline nằm ở `figures/`, hình smoke test nằm riêng, còn các hình stage nằm sâu trong output. Nên thống nhất quy ước gom artifact theo stage/experiment và tránh lưu bản trùng nếu không cần.
3. **Ranh giới giữa mã nguồn và kết quả chưa rõ.** Mã Python/YAML tùy chỉnh của Stage 3 nằm cạnh báo cáo và metrics trong thư mục output. Khi phát triển tiếp, có thể tách mã tái sử dụng vào `src/` hoặc `configs/`, còn dữ liệu kết quả chỉ để dưới `outputs/` hoặc `artifacts/`.
4. **Thiếu hướng dẫn khởi động ở cấp repository.** Nên có README gốc trình bày mục tiêu dự án, thứ tự notebook/stage, yêu cầu môi trường, cách chuẩn bị dữ liệu và điểm bắt đầu chạy. Hiện `README.md` chỉ xuất hiện trong `stage_3/`.
5. **Đường dẫn dữ liệu trong `data.yaml` gắn với một môi trường cụ thể.** Đường dẫn Kaggle tuyệt đối sẽ không dùng trực tiếp được trên máy khác. Có thể cung cấp cấu hình mẫu tương đối hoặc hướng dẫn thay đường dẫn, đồng thời không đưa dữ liệu riêng tư/lớn vào Git.
6. **Quy ước định dạng có thể chuẩn hóa thêm.** Một số output có tên chứa `A_`, `C_`, seed/model, một số khác dùng `bundle`; nên thống nhất cách đặt tên và cấu trúc con để tự động hóa so sánh kết quả dễ hơn.

**Kết luận:** Cấu trúc hiện tại hợp lý cho một dự án nghiên cứu đang tiến hành theo nhiều giai đoạn và đã giữ được dấu vết thí nghiệm. Tuy nhiên, nó chưa tối ưu cho người mới tiếp cận hoặc cho việc mở rộng lâu dài: ưu tiên bổ sung README gốc, làm rõ ý nghĩa các nhánh output, và tách rõ mã nguồn/cấu hình khỏi artifact kết quả. Đây là các đề xuất tổ chức, không phải thay đổi đã thực hiện trong repository.
