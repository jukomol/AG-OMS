"""Door-state classifier used by the perception pipeline: the whole frame, letterboxed to 640 x 360, goes to a
MobileNetV3-Small (ImageNet weights) with one output logit, p(door open).
"""

from __future__ import annotations

import cv2
import numpy as np
from torch import nn

FRAME_HW = (360, 640)          # whole-frame input: letterbox to 16:9 (door cameras are 32:9, so 640 x 180 plus padding)
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def whole_frame(img: np.ndarray, zone: dict | None = None) -> np.ndarray:
    """Letterboxed full frame (the open door leaf swings into the frame outside the door zone)."""
    H, W = FRAME_HW
    s = min(W / img.shape[1], H / img.shape[0])
    r = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    out = np.full((H, W, 3), 114, np.uint8)
    y0, x0 = (H - r.shape[0]) // 2, (W - r.shape[1]) // 2
    out[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    return out


def build_model() -> nn.Module:
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    m = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 1)
    return m
