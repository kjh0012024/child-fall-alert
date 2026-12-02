"""Skeleton classifiers. All take (N, 3, T, 17, 1) from skel.to_input and return (N, n_cls) logits."""
import importlib.util, os
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F


class TCN(nn.Module):
    """Small temporal-conv sanity baseline."""
    def __init__(self, n_cls, c=3, v=17, h=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(c * v, h, 9, padding=4), nn.BatchNorm1d(h), nn.ReLU(),
            nn.Conv1d(h, h, 9, stride=2, padding=4), nn.BatchNorm1d(h), nn.ReLU(),
            nn.Dropout(0.3), nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(h, n_cls))

    def forward(self, x):
        n, c, t, v, m = x.shape
        return self.net(x.permute(0, 1, 3, 4, 2).reshape(n, c * v * m, t))


# ---- Shift-GCN-style lightweight model ---------------------------------------------------------
# shortcut: pure-PyTorch re-implementation of the Shift-GCN idea (non-local spatial shift + temporal
# shift + 1x1 convs), NOT the official ShiftGCN++: that code hard-codes 25 NTU joints, needs a compiled
# CUDA shift op and an NTU-pretrained teacher for distillation. Port those if the paper-exact model is required.

def sshift(x):
    """Non-local spatial shift: channel c at joint v reads joint (v + c) % V.  x: (N,C,T,V)"""
    C, V = x.shape[1], x.shape[3]
    c = torch.arange(C, device=x.device)
    idx = (torch.arange(V, device=x.device)[None] + c[:, None]) % V      # (C,V)
    return x[:, c[:, None], :, idx].permute(2, 0, 3, 1)                   # (C,V,N,T) -> (N,C,T,V)


def tshift(x, k=4):
    """Temporal shift: channel c is shifted by (c % (2k+1)) - k frames, zero padded."""
    C, T = x.shape[1], x.shape[2]
    c = torch.arange(C, device=x.device)
    idx = (c % (2 * k + 1))[:, None] + torch.arange(T, device=x.device)[None]   # (C,T)
    return F.pad(x, (0, 0, k, k))[:, c[:, None], idx]


class ShiftBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.stride = stride
        self.s_lin, self.s_bn = nn.Conv2d(cin, cout, 1), nn.BatchNorm2d(cout)
        self.t_lin, self.t_bn = nn.Conv2d(cout, cout, 1), nn.BatchNorm2d(cout)
        self.res = nn.Identity() if cin == cout and stride == 1 else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride=(stride, 1)), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = F.relu(self.s_bn(sshift(self.s_lin(sshift(x)))))
        y = self.t_bn(tshift(self.t_lin(tshift(y)))[:, :, ::self.stride])
        return F.relu(y + self.res(x))


class ShiftGCN(nn.Module):
    def __init__(self, n_cls, c=3, v=17, widths=(32, 32, 64, 64, 128, 128)):
        super().__init__()
        self.bn = nn.BatchNorm1d(c * v)
        chans = (c,) + widths
        self.blocks = nn.Sequential(*[ShiftBlock(chans[i], chans[i + 1], 2 if i and chans[i] != chans[i + 1] else 1)
                                      for i in range(len(widths))])
        self.fc = nn.Linear(widths[-1], n_cls)

    def forward(self, x):
        n, c, t, v, m = x.shape
        x = self.bn(x[..., 0].permute(0, 1, 3, 2).reshape(n, c * v, t)).view(n, c, v, t).permute(0, 1, 3, 2)
        return self.fc(self.blocks(x).mean((2, 3)))


# ---- LSTC-MDA (official model code, cloned next to this project) --------------------------------
# SkateFormer partitions joints into equal-size body parts: 17 COCO joints + a virtual neck = 6 parts x 3.
PARTS = [6, 8, 10,  5, 7, 9,  12, 14, 16,  11, 13, 15,  0, 1, 2,  3, 4, 17]   # r_arm l_arm r_leg l_leg face ears+neck


class LSTC(nn.Module):
    """Wraps LSTC-MDA's SkateFormer+tconv.  Needs:  git clone https://github.com/xiaobaoxia/LSTC-MDA
    (default ./LSTC-MDA, or set LSTC_MDA_DIR) and `pip install timm`.  T must be 64 (hard-coded upstream)."""
    def __init__(self, n_cls):
        super().__init__()
        f = Path(os.environ.get("LSTC_MDA_DIR", "LSTC-MDA")) / "model" / "SkateFormer_tconv.py"
        if not f.exists():
            raise SystemExit(f"{f} not found: git clone https://github.com/xiaobaoxia/LSTC-MDA  (or set LSTC_MDA_DIR)")
        spec = importlib.util.spec_from_file_location("skateformer_tconv", f)
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        # same settings as upstream config/train/ntu_cs/SkateFormer_j_tconv_jmda_add_mixup.yaml, sizes for 18 joints
        self.net = mod.SkateFormer_(
            num_classes=n_cls, num_people=1, num_points=18, kernel_size=7, num_heads=32, attn_drop=0.5,
            head_drop=0.0, rel=True, drop_path=0.2, mlp_ratio=4.0, index_t=True,
            type_1_size=(8, 3), type_2_size=(8, 6), type_3_size=(8, 3), type_4_size=(8, 6))

    def forward(self, x):
        assert x.shape[2] == 64, "LSTC-MDA needs T=64"
        neck = x[:, :, :, 5:7].mean(3, keepdim=True)
        neck[:, 2] = x[:, 2, :, 5:7].amin(2, keepdim=True)        # neck is missing if either shoulder is
        x = torch.cat([x, neck], 3)[:, :, :, PARTS]
        index_t = torch.linspace(-1, 1, 64, device=x.device).expand(len(x), -1)   # uniform sampling of the clip
        return self.net(x, index_t)


def build_model(name, n_cls=3):
    return {"tcn": TCN, "shiftgcn": ShiftGCN, "lstc": LSTC}[name](n_cls)
