"""Mô-đun cải tiến YOLO11n (Giai đoạn 3): CBAM, P2, loss vật thể nhỏ (NWD). Ultralytics 8.4.218."""
from pathlib import Path

import torch
from ultralytics.nn.modules import CBAM


class CBAMn(CBAM):
    """CBAM đăng ký được trong YAML: [from, 1, CBAMn, [số_kênh_đầu_vào]] (parse_model không tự chèn c1)."""

    def __init__(self, c1, k=7):
        super().__init__(c1, k)


def register():
    """Cho phép YAML gọi CBAMn (parse_model tra tên trong namespace của ultralytics.nn.tasks)."""
    import ultralytics.nn.tasks as T
    T.CBAMn = CBAMn


_BACKBONE = """backbone:
  - [-1, 1, Conv, [64, 3, 2]] # 0-P1/2
  - [-1, 1, Conv, [128, 3, 2]] # 1-P2/4
  - [-1, 2, C3k2, [256, False, 0.25]]
  - [-1, 1, Conv, [256, 3, 2]] # 3-P3/8
  - [-1, 2, C3k2, [512, False, 0.25]]
  - [-1, 1, Conv, [512, 3, 2]] # 5-P4/16
  - [-1, 2, C3k2, [512, True]]
  - [-1, 1, Conv, [1024, 3, 2]] # 7-P5/32
  - [-1, 2, C3k2, [1024, True]]
  - [-1, 1, SPPF, [1024, 5]] # 9
  - [-1, 2, C2PSA, [1024]] # 10
"""

_HEAD_TOP = """  - [-1, 1, nn.Upsample, [None, 2, "nearest"]] # 11
  - [[-1, 6], 1, Concat, [1]] # 12 cat backbone P4
  - [-1, 2, C3k2, [512, False]] # 13
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]] # 14
  - [[-1, 4], 1, Concat, [1]] # 15 cat backbone P3
  - [-1, 2, C3k2, [256, False]] # 16 (P3/8)
"""

_HEAD_NOP2 = """  - [-1, 1, Conv, [256, 3, 2]] # 17
  - [[-1, 13], 1, Concat, [1]] # 18
  - [-1, 2, C3k2, [512, False]] # 19 (P4/16)
  - [-1, 1, Conv, [512, 3, 2]] # 20
  - [[-1, 10], 1, Concat, [1]] # 21
  - [-1, 2, C3k2, [1024, True]] # 22 (P5/32)
"""

_HEAD_P2 = """  - [-1, 1, nn.Upsample, [None, 2, "nearest"]] # 17
  - [[-1, 2], 1, Concat, [1]] # 18 cat backbone P2
  - [-1, 2, C3k2, [128, False]] # 19 (P2/4)
  - [-1, 1, Conv, [128, 3, 2]] # 20
  - [[-1, 16], 1, Concat, [1]] # 21
  - [-1, 2, C3k2, [256, False]] # 22 (P3/8)
  - [-1, 1, Conv, [256, 3, 2]] # 23
  - [[-1, 13], 1, Concat, [1]] # 24
  - [-1, 2, C3k2, [512, False]] # 25 (P4/16)
  - [-1, 1, Conv, [512, 3, 2]] # 26
  - [[-1, 10], 1, Concat, [1]] # 27
  - [-1, 2, C3k2, [1024, True]] # 28 (P5/32)
"""


def make_yaml(path, p2=False, cbam=False):
    """Ghi YAML YOLO11n (+P2) (+CBAM trước Detect). Số kênh CBAM tính cho scale n (width 0.25).
    Tên file phải dạng yolo11n-*.yaml để Ultralytics nhận scale 'n'."""
    outs, chans = ([19, 22, 25, 28], [32, 64, 128, 256]) if p2 else ([16, 19, 22], [64, 128, 256])
    head = "head:\n" + _HEAD_TOP + (_HEAD_P2 if p2 else _HEAD_NOP2)
    if cbam:
        base = 29 if p2 else 23
        for o, c in zip(outs, chans):
            head += f"  - [{o}, 1, CBAMn, [{c}]] # CBAM trên đầu ra {o}\n"
        outs = list(range(base, base + len(outs)))
    head += f"  - [{outs}, 1, Detect, [nc]] # Detect\n"
    txt = ("nc: 80\nscales:\n  n: [0.50, 0.25, 1024]\n\n" + _BACKBONE + "\n" + head)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(txt)
    return str(path)


_ORIG = {}


def set_nwd(on, ratio=0.5, C=12.8):
    """Bật/tắt loss vật thể nhỏ: loss_box = (1-ratio)*CIoU + ratio*NWD (NWD tính theo pixel, C=12.8).
    Phải gọi TRƯỚC model.train()."""
    from ultralytics.utils import loss as L
    if "fwd" not in _ORIG:
        _ORIG["fwd"] = L.BboxLoss.forward
    if not on:
        L.BboxLoss.forward = _ORIG["fwd"]
        return
    orig = _ORIG["fwd"]

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores,
                target_scores_sum, fg_mask, imgsz, stride):
        loss_iou, loss_dfl = orig(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores,
                                  target_scores_sum, fg_mask, imgsz, stride)
        idx = fg_mask.nonzero(as_tuple=True)
        if idx[0].numel() == 0:
            return loss_iou, loss_dfl
        s = stride.reshape(-1, 1)[idx[1]].float()               # stride theo từng anchor dương
        w = target_scores[idx].sum(-1, keepdim=True).float()
        p, t = pred_bboxes[idx].float() * s, target_bboxes[idx].float() * s   # xyxy, đơn vị pixel
        pc, tc = (p[:, :2] + p[:, 2:]) / 2, (t[:, :2] + t[:, 2:]) / 2
        pwh, twh = p[:, 2:] - p[:, :2], t[:, 2:] - t[:, :2]
        w2 = ((pc - tc) ** 2).sum(-1, keepdim=True) + ((pwh - twh) ** 2).sum(-1, keepdim=True) / 4
        nwd = torch.exp(-torch.sqrt(w2 + 1e-7) / C)
        loss_nwd = ((1.0 - nwd) * w).sum() / target_scores_sum
        return (1 - ratio) * loss_iou + ratio * loss_nwd, loss_dfl

    L.BboxLoss.forward = forward


def remap_pretrained(model, pt="yolo11n.pt", p2=False, cbam=False):
    """Nạp lại trọng số pretrained YOLO11n vào model P2/CBAM bằng cách đổi chỉ số lớp (theo đúng hình dạng).
    Layer gốc: backbone 0-10, head 13,16,17,19,20,22, Detect=23. Lớp mới thêm khởi tạo ngẫu nhiên."""
    import re
    from ultralytics.nn.tasks import load_checkpoint
    from ultralytics.utils.torch_utils import intersect_dicts
    src = load_checkpoint(pt)[0].float().state_dict()
    if p2:
        lmap = {i: i for i in range(0, 17)}                 # backbone + head 11-16 giữ nguyên chỉ số
        lmap.update({17: 23, 19: 25, 20: 26, 22: 28})       # P3->P4->P5 bị đẩy xuống
        lmap[23] = 33 if cbam else 29                       # Detect
        lvl = lambda l: l + 1                               # Detect có thêm mức P2 ở vị trí 0
    else:
        lmap = {i: i for i in range(0, 23)}
        lmap[23] = 26 if cbam else 23                       # CBAM chèn trước Detect
        lvl = lambda l: l
    new = {}
    for k, v in src.items():
        m = re.match(r"model\.(\d+)\.(.*)", k)
        if not m or int(m[1]) not in lmap:
            continue
        i, rest = int(m[1]), m[2]
        if i == 23:
            rest = re.sub(r"^(cv2|cv3)\.(\d+)\.", lambda mm: f"{mm[1]}.{lvl(int(mm[2]))}.", rest)
        new[f"model.{lmap[i]}.{rest}"] = v
    csd = intersect_dicts(new, model.model.state_dict())
    model.model.load_state_dict(csd, strict=False)
    print(f"[remap] nạp {len(csd)}/{len(model.model.state_dict())} mục từ {pt}")
