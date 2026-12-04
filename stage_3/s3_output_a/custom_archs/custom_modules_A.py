%%writefile custom_modules_A.py
"""
custom_modules_A.py - Mã mô-đun cải tiến cho Model Hạng 1 (YOLO11s) - Thành viên A.
Bàn giao cho Thành viên D ở Giai đoạn 3:
  1. CBAMBlock (Channel + Spatial Attention với khởi tạo bảo toàn đặc trưng 2*sigmoid(0) = 1.0)
  2. SEBlock (Squeeze-and-Excitation Attention)
  3. CoordAtt (Coordinate Attention)
  4. Hàm Loss cho vật thể nhỏ trên PCB: NWD (Normalized Wasserstein Distance) + Wise-IoU
"""
import sys
import inspect
import torch
import torch.nn as nn
import ultralytics
import ultralytics.nn.modules as ul_modules
import ultralytics.nn.tasks as ul_tasks
from ultralytics.utils.loss import BboxLoss
from ultralytics.utils.metrics import bbox_iou


class CBAMBlock(nn.Module):
    """
    Convolutional Block Attention Module (CBAM) tối ưu cho lỗi nhỏ trên bo mạch PCB.
    - Dùng phép gộp mean + amax thay cho AdaptiveMaxPool2d để tương thích 100% với deterministic=True trên CUDA.
    - Khởi tạo lớp tích chập cuối bằng 0 và nhân hệ số 2.0 * sigmoid(...) để tại epoch 0 hệ số cổng = 1.0,
      giúp bảo toàn 100% đặc trưng pretrained của YOLO11s ngay từ bước huấn luyện đầu tiên.
    """
    def __init__(self, c1: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        mid = max(8, c1 // reduction)
        self.fc1 = nn.Conv2d(c1, mid, 1, bias=False)
        self.act = nn.SiLU(inplace=True)
        self.fc2 = nn.Conv2d(mid, c1, 1, bias=False)
        self.spatial = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.spatial.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.fc2(self.act(self.fc1(x.mean(dim=(2, 3), keepdim=True))))
        max_out = self.fc2(self.act(self.fc1(x.amax(dim=(2, 3), keepdim=True))))
        ca = torch.sigmoid(avg_out + max_out) * 2.0
        x = x * ca
        sa_in = torch.cat([x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)], dim=1)
        sa = torch.sigmoid(self.spatial(sa_in)) * 2.0
        return x * sa


class SEBlock(nn.Module):
    """Squeeze-and-Excitation Attention với khởi tạo bảo toàn đặc trưng."""
    def __init__(self, c1: int, reduction: int = 16):
        super().__init__()
        mid = max(8, c1 // reduction)
        self.fc1 = nn.Conv2d(c1, mid, 1, bias=True)
        self.act = nn.SiLU(inplace=True)
        self.fc2 = nn.Conv2d(mid, c1, 1, bias=True)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.sigmoid(self.fc2(self.act(self.fc1(x.mean(dim=(2, 3), keepdim=True))))) * 2.0
        return x * w


class CoordAtt(nn.Module):
    """Coordinate Attention Module."""
    def __init__(self, c1: int, reduction: int = 16):
        super().__init__()
        mip = max(8, c1 // reduction)
        self.conv1  = nn.Conv2d(c1, mip, 1, 1, 0, bias=False)
        self.bn1    = nn.BatchNorm2d(mip)
        self.act    = nn.SiLU(inplace=True)
        self.conv_h = nn.Conv2d(mip, c1, 1, 1, 0, bias=True)
        self.conv_w = nn.Conv2d(mip, c1, 1, 1, 0, bias=True)
        nn.init.zeros_(self.conv_h.weight); nn.init.zeros_(self.conv_h.bias)
        nn.init.zeros_(self.conv_w.weight); nn.init.zeros_(self.conv_w.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        n, c, h, w = x.shape
        x_h = x.mean(dim=3, keepdim=True)
        x_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)
        y = self.act(self.bn1(self.conv1(torch.cat([x_h, x_w], dim=2))))
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)
        return identity * (self.conv_h(x_h).sigmoid() * 2.0) * (self.conv_w(x_w).sigmoid() * 2.0)


def register_custom_modules():
    """Đăng ký các module tuỳ chỉnh vào namespace của Ultralytics và __main__."""
    main_mod = sys.modules.get("__main__")
    for cls_obj in (CBAMBlock, SEBlock, CoordAtt):
        setattr(ul_modules, cls_obj.__name__, cls_obj)
        setattr(ul_tasks, cls_obj.__name__, cls_obj)
        if main_mod is not None:
            setattr(main_mod, cls_obj.__name__, cls_obj)


# ------------------------------------------------------------------------------
# Hàm Loss cho Vật thể nhỏ: NWD (Normalized Wasserstein Distance) + Wise-IoU
# ------------------------------------------------------------------------------
_ORIG_BBOX_LOSS_FORWARD = BboxLoss.forward

def nwd_similarity(pred_bboxes: torch.Tensor, target_bboxes: torch.Tensor, constant: float = 12.0, eps: float = 1e-7) -> torch.Tensor:
    """
    Normalized Wasserstein Distance (NWD) giữa 2 tập hộp xyxy (Wang et al., 2021).
    Mô hình hoá mỗi BBox bằng phân phối Gaussian 2D, giúp gradient mượt ngay cả với lỗi PCB nhỏ < 16x16 px.
    """
    cx1 = (pred_bboxes[:, 0] + pred_bboxes[:, 2]) * 0.5
    cy1 = (pred_bboxes[:, 1] + pred_bboxes[:, 3]) * 0.5
    w1  = (pred_bboxes[:, 2] - pred_bboxes[:, 0]).clamp(min=eps)
    h1  = (pred_bboxes[:, 3] - pred_bboxes[:, 1]).clamp(min=eps)

    cx2 = (target_bboxes[:, 0] + target_bboxes[:, 2]) * 0.5
    cy2 = (target_bboxes[:, 1] + target_bboxes[:, 3]) * 0.5
    w2  = (target_bboxes[:, 2] - target_bboxes[:, 0]).clamp(min=eps)
    h2  = (target_bboxes[:, 3] - target_bboxes[:, 1]).clamp(min=eps)

    center_dist_sq = (cx1 - cx2).pow(2) + (cy1 - cy2).pow(2)
    wh_dist_sq     = ((w1 - w2).pow(2) + (h1 - h2).pow(2)) * 0.25
    w2_sq          = center_dist_sq + wh_dist_sq
    return torch.exp(-torch.sqrt(w2_sq + eps) / constant)


def _nwd_wiou_bbox_loss_forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores,
                                target_scores_sum, fg_mask, img_size=None, batch_idx=None):
    weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
    iou = bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, CIoU=True)

    # Wise-IoU modulation
    with torch.no_grad():
        iou_detached = iou.detach().clamp(0, 1)
        wiou_factor = torch.exp((1.0 - iou_detached) * 0.35)
    loss_ciou_wiou = (1.0 - iou) * wiou_factor

    # NWD loss cho vật thể nhỏ (tỷ trọng alpha = 0.35 để kết hợp hài hòa với mAP50-95 IoU)
    nwd = nwd_similarity(pred_bboxes[fg_mask], target_bboxes[fg_mask], constant=12.0).unsqueeze(-1)
    loss_nwd = 1.0 - nwd

    alpha = 0.35
    combined_box_loss = (1.0 - alpha) * loss_ciou_wiou + alpha * loss_nwd
    loss_iou = (combined_box_loss * weight).sum() / target_scores_sum

    if self.dfl_loss:
        target_ltrb = ultralytics.utils.tal.bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
        loss_dfl = self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask]) * weight
        loss_dfl = loss_dfl.sum() / target_scores_sum
    else:
        loss_dfl = torch.tensor(0.0).to(pred_dist.device)

    return loss_iou, loss_dfl


def set_small_object_loss(enabled: bool):
    if enabled:
        sig = inspect.signature(_ORIG_BBOX_LOSS_FORWARD)
        if len(sig.parameters) >= 8:
            BboxLoss.forward = _nwd_wiou_bbox_loss_forward
            print("[LOSS] Đã BẬT hàm Loss vật thể nhỏ: NWD + Wise-IoU (alpha=0.35)")
        else:
            print("[LOSS] Giữ CIoU mặc định do khác chữ ký hàm.")
    else:
        BboxLoss.forward = _ORIG_BBOX_LOSS_FORWARD
        print("[LOSS] Đã đặt về hàm Loss CIoU mặc định.")