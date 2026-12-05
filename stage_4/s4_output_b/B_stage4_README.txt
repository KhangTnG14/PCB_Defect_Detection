B – Stage 4 validation handoff
Proposed: YOLO11n NWD ratio=0.2 C=12.8, 50 epochs, seed 42.
Baseline checkpoint SHA256: 2f067ab3ed1f736d7bf89ac6543e07d9498701d02f31cf111bf8378f8dbc2ac5 (from results_stage2_C.zip).
Proposed checkpoint SHA256: bd0f558e254aaeee1f9894cf7ae62e803889744fbaf04c23aa6f3a59dc8752c4.
Validation mAP50-95 baseline=0.50732587, proposed=0.50844631, delta=+0.1120 percentage points.
Other historical baseline values: 0.5082151606788822 (group JSON), 0.5048226602951316 (C ZIP JSON); not used to compute this paired evaluation delta.
Different training library versions/settings may confound causal comparison; see training_config_audit.csv. One seed; do not claim significant improvement. No model selection on test.
ROC is candidate-level (post-NMS, IoU>=0.5; TP/(all matched TP candidates), FP/(all unmatched FP candidates)), excludes unproposed FN. FROC uses GT denominator. CM custom conf=.25 IoU=.45; Ultralytics CM separately in evaluation.
Benchmark on validation, not directly interchangeable with log inference speed.
Pending group Stage 5: final test results, shared fixed 20-image side-by-side, error analysis, group comparison. Baseline training CSV present: True.
Download ZIP and notebook separately; do not rely on working directory persisting.
