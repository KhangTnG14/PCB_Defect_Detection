THANH VIEN C - GIAI DOAN 4: YOLOv8s baseline (cau hinh duoc chon theo validation)

Training: 50/50 epochs, img=640, batch=16, seed=42.
Best checkpoint: training_run/C_proposed_yolov8s_baseline_640_s42/weights/best.pt
Last checkpoint: training_run/C_proposed_yolov8s_baseline_640_s42/weights/last.pt

Fresh evaluation was rerun against this exact best.pt on the full validation and test splits.
Validation: P=0.8330, R=0.7958, F1=0.8140, mAP50=0.8384, mAP50-95=0.5021.
Test: P=0.8215, R=0.8064, F1=0.8139, mAP50=0.8377, mAP50-95=0.5005.
Approx. inference speed reported by validator: 86.9 FPS (val), 87.0 FPS (test).

Stage 4 does not require prediction on the separate fixed 20-image set; no such predictions are included.

Contents: full training run archive (checkpoint, args.yaml, results.csv, training/validation plots),
new val/test summaries, per-class AP50-95, full-split evaluation plots, architecture/data YAML,
and source notebook/modules for reproducibility.
