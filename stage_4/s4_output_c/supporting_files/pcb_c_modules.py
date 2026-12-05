"""Stage-C YOLOv8/YOLO11 P2, CBAM, and small-object assignment-loss module."""
import torch
import torch.nn as nn
from ultralytics.nn.modules import CBAM
from ultralytics.nn.tasks import DetectionModel
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics import YOLO
ACTIVE_CBAM=False; ACTIVE_SMALL_OBJECT_LOSS=False; P2_LAYER_INDEX=None
SMALL_AREA_PIXELS=32*32; SMALL_OBJECT_ALPHA=0.5

def set_ablation_mode(cbam=False,small_object_loss=False,p2_layer_index=None,small_area_pixels=32*32,alpha=0.5):
    global ACTIVE_CBAM,ACTIVE_SMALL_OBJECT_LOSS,P2_LAYER_INDEX,SMALL_AREA_PIXELS,SMALL_OBJECT_ALPHA
    ACTIVE_CBAM=bool(cbam);ACTIVE_SMALL_OBJECT_LOSS=bool(small_object_loss);P2_LAYER_INDEX=p2_layer_index
    SMALL_AREA_PIXELS=int(small_area_pixels);SMALL_OBJECT_ALPHA=float(alpha)
class SmallObjectAwareAssigner:
    """Increase target-score weight for GT area <=32x32 pixels at 640px."""
    def __init__(self,base,area_threshold=32*32,alpha=0.5):self.base=base;self.area_threshold=area_threshold;self.alpha=alpha
    def __call__(self,*args,**kwargs):
        out=self.base(*args,**kwargs)
        if len(out)<5 or len(args)<5:return out
        _,tb,ts,fg,gt_idx=out;gt=args[4]
        if gt.ndim!=3 or gt.shape[1]==0:return out
        wh=(gt[...,2:]-gt[...,:2]).clamp(min=0);small=wh[...,0]*wh[...,1]<=self.area_threshold
        weights=1.0+self.alpha*small.to(ts.dtype);idx=gt_idx.long().clamp(min=0,max=weights.shape[1]-1)
        assigned=weights.gather(1,idx);assigned=torch.where(fg,assigned,torch.ones_like(assigned))
        return out[0],tb,ts*assigned.unsqueeze(-1),fg,gt_idx

def _weight_criterion(c):
    def wrap(loss):loss.assigner=SmallObjectAwareAssigner(loss.assigner,SMALL_AREA_PIXELS,SMALL_OBJECT_ALPHA)
    if hasattr(c,'one2many') and hasattr(c,'one2one'):wrap(c.one2many);wrap(c.one2one)
    elif hasattr(c,'assigner'):wrap(c)
    return c
class PCBBlockWithCBAM(nn.Module):
    def __init__(self, block, attention):
        super().__init__()
        self.block = block
        self.attention = attention
        self.f = getattr(block, "f", -1)
        self.i = getattr(block, "i", None)
        self.type = getattr(block, "type", block.__class__.__name__)
        self.np = getattr(block, "np", sum(p.numel() for p in block.parameters()))

    def forward(self, x):
        return self.attention(self.block(x))
class PCBAblationModel(DetectionModel):
    def init_criterion(self):
        c=super().init_criterion();return _weight_criterion(c) if ACTIVE_SMALL_OBJECT_LOSS else c
class PCBAblationTrainer(DetectionTrainer):
    def get_model(self,cfg=None,weights=None,verbose=True):
        model=PCBAblationModel(cfg,nc=self.data['nc'],ch=self.data.get('channels',3),verbose=verbose)
        if weights:
            model.load(weights)
            # Transfer pretrained P3/P4/P5 detection heads to P2 model branches 1..3.
            try:
                source=YOLO(weights).model;old=source.model[-1];new=model.model[-1]
                for attr in ('cv2','cv3','one2one_cv2','one2one_cv3'):
                    a=getattr(old,attr,None);b=getattr(new,attr,None)
                    if isinstance(a,nn.ModuleList) and isinstance(b,nn.ModuleList) and len(a)==3 and len(b)==4:
                        for i in range(3):b[i+1].load_state_dict(a[i].state_dict(),strict=True)
                del source
            except Exception as exc:print('Warning: partial detect-head transfer:',exc)
        if ACTIVE_CBAM:
            if P2_LAYER_INDEX is None:raise ValueError('P2_LAYER_INDEX is required for CBAM.')
            block=model.model[P2_LAYER_INDEX]
            projection = getattr(getattr(block, "cv2", None), "conv", None)
            if isinstance(projection, nn.Conv2d):
                ch = projection.out_channels
            else:
                projection = getattr(block, "conv", None)
                ch = projection.out_channels if isinstance(projection, nn.Conv2d) else getattr(block, "out_channels", None)
            if ch is None:
                raise RuntimeError(f"Cannot infer P2 output channels for {type(block).__name__}.")
            if ch is None:raise RuntimeError('Cannot infer P2 output channels.')
            model.model[P2_LAYER_INDEX] = PCBBlockWithCBAM(block, CBAM(ch, kernel_size=7))
        return model
