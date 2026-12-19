"""Pretrained human-motion encoder (MotionBERT, Zhu et al. ICCV 2023, Apache-2.0; code and weights in
``models/external/motionbert/``, manifest with SHA-256) as an encoder: DSTformer representation [B, T, 17, 512]
averaged over joints → projected to d_model and fused (added, after layer norm) with the projected frame features.
Variants: ``motionbert_frozen`` (backbone frozen) and ``motionbert_ft`` (backbone fine-tuned at 0.1 × LR).
``lift3d`` runs the authors' Human3.6M-fine-tuned lifting checkpoint once over every unit and stores root-relative 3D
joints as extra input channels (``mb3d.npz``) for the 3D-lifting variant.
"""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

from cabaccess.paths import DATA, WORK

MB = WORK / "models" / "external" / "motionbert"
if str(MB) not in sys.path:
    sys.path.insert(0, str(MB))
from lib.model.DSTformer import DSTformer  # noqa: E402  (Apache-2.0, vendored by download)

CKPT = {"release": ("configs/pretrain/MB_pretrain.yaml", "checkpoint/pretrain/MB_release/latest_epoch.bin"), "lite": ("configs/pretrain/MB_lite.yaml", "checkpoint/pretrain/MB_lite/latest_epoch.bin"),
        "pose3d": ("configs/pose3d/MB_ft_h36m.yaml", "checkpoint/pose3d/FT_MB_release_MB_ft_h36m/best_epoch.bin")}


def load_backbone(variant: str = "release") -> tuple[DSTformer, dict]:
    cfg_path, ck_path = CKPT[variant]
    cfg = yaml.safe_load((MB / cfg_path).read_text())
    m = DSTformer(dim_in=3, dim_out=3, dim_feat=cfg["dim_feat"], dim_rep=cfg["dim_rep"], depth=cfg["depth"], num_heads=cfg["num_heads"], mlp_ratio=cfg["mlp_ratio"],
                  norm_layer=partial(nn.LayerNorm, eps=1e-6), maxlen=cfg["maxlen"], num_joints=cfg["num_joints"])
    ck = torch.load(MB / ck_path, map_location="cpu", weights_only=False)["model_pos"]
    sd = {k.replace("module.", "", 1): v for k, v in ck.items()}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not [k for k in missing if not k.startswith("head")], missing
    return m, cfg


class MotionBERTEncoder(nn.Module):
    def __init__(self, in_dim: int, d_model: int = 96, variant: str = "release", finetune: bool = False, dropout: float = 0.2, causal: bool = False):
        super().__init__()
        self.backbone, cfg = load_backbone(variant)
        self.finetune, self.maxlen = finetune, int(cfg["maxlen"])
        for p in self.backbone.parameters():
            p.requires_grad_(finetune)
        self.proj = nn.Sequential(nn.Linear(int(cfg["dim_rep"]), d_model), nn.LayerNorm(d_model))
        self.feat = nn.Sequential(nn.Linear(in_dim, d_model), nn.LayerNorm(d_model))
        self.mix = nn.Sequential(nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, d_model), nn.LayerNorm(d_model))
        self.d_model = d_model

    def forward(self, x: torch.Tensor, pad: torch.Tensor, mb: torch.Tensor | None = None) -> torch.Tensor:     # x [B, T, D], mb [B, T, 17, 3]
        assert mb is not None, "MotionBERT encoder needs the mb inputs"
        T = x.shape[1]
        if T > self.maxlen:
            raise ValueError(f"sequence longer than MotionBERT maxlen {self.maxlen}")
        with torch.set_grad_enabled(self.finetune and self.training):
            rep = self.backbone.get_representation(mb)                                              # [B, T, 17, 512]
        h = self.proj(rep.mean(2)) + self.feat(x)                                                   # [B, T, d]
        return self.mix(h) * (~pad).float().unsqueeze(-1)


@torch.no_grad()
def lift3d(out_path: Path | None = None, batch: int = 64, device: str | None = None) -> None:
    """Run the Human3.6M-fine-tuned MotionBERT lifter over every unit's inputs → root-relative 3D joints [T, 17, 3]."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    m, cfg = load_backbone("pose3d"); m = m.to(device).eval()
    z = np.load(DATA / "derived" / "features" / "mb_inputs.npz")
    out = {}
    for k in z.files:
        a = z[k]; T = len(a); res = np.zeros((T, 17, 3), np.float32)
        for s in range(0, T, cfg["maxlen"]):
            chunk = torch.from_numpy(a[s:s + cfg["maxlen"]])[None].to(device)
            y = m(chunk)[0].cpu().numpy()                                                           # [t, 17, 3]
            res[s:s + len(y)] = y
        out[k] = res
    np.savez_compressed(out_path or (DATA / "derived" / "features" / "mb3d.npz"), **out)
    print(f"lifted {len(out)} units")


if __name__ == "__main__":
    lift3d()
