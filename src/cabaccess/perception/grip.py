"""``ObjectGripDetector``: open-vocabulary "is this hand holding something" score per wrist.

Crop around each usable wrist (side = ``crop_frac`` × person-box height, min ``crop_min`` px), upscale to 640 and run
YOLO-World v2 (Ultralytics, AGPL-3.0) with the prompts "object, tool, phone, bucket". Detections that overlap a
railing or stairs mask (≥ 30% of the detection box) are dropped, so the structure being gripped is not an "object".
Score per hand = highest remaining detection confidence (0 when none / wrist unusable).
"""

from __future__ import annotations

import cv2
import numpy as np

from cabaccess.paths import weights_dir
from cabaccess.rules.kinematics import L_WR, R_WR
from cabaccess.schemas.perception import FramePerceptionInput

STRUCTURE_OVERLAP_MAX = 0.3


def structure_mask(frame: FramePerceptionInput, H: int, W: int) -> np.ndarray:
    """Union of the machinery masks. All-RLE frames are merged in RLE space and decoded once (same pixels as OR-ing the
    decoded instances, about 10 times faster on 5120 x 1440 frames)."""
    if frame.machinery and all(s.mask is None and s.rle is not None for s in frame.machinery):
        from pycocotools import mask as mask_utils

        return mask_utils.decode(mask_utils.merge([s.rle for s in frame.machinery], intersect=False)).astype(bool)
    structure = np.zeros((H, W), bool)
    for s in frame.machinery:
        structure |= s.to_binary(H, W)
    return structure


class ObjectGripDetector:
    def __init__(self, weights: str, prompts: list[str], crop_frac: float = 0.25, crop_min: int = 96,
                 device: str = "cpu", kp_min: float = 0.3, det_conf: float = 0.05):
        from ultralytics import YOLOWorld

        self.model = YOLOWorld(str(weights_dir() / weights))
        self.model.set_classes(list(prompts))
        self.crop_frac, self.crop_min, self.device, self.kp_min, self.det_conf = crop_frac, crop_min, device, kp_min, det_conf

    def crops(self, image: np.ndarray, frame: FramePerceptionInput) -> list[tuple[int, str, tuple[int, int, int, int]]]:
        H, W = image.shape[:2]
        out = []
        for i, p in enumerate(frame.persons):
            kp = p.keypoints.array
            side = max(self.crop_frac * p.box.height, self.crop_min)
            for limb, j in (("LH", L_WR), ("RH", R_WR)):
                if kp[j, 2] < self.kp_min:
                    continue
                x, y = kp[j, :2]
                x0, y0 = int(max(x - side / 2, 0)), int(max(y - side / 2, 0))
                x1, y1 = int(min(x + side / 2, W)), int(min(y + side / 2, H))
                if x1 - x0 >= 8 and y1 - y0 >= 8:
                    out.append((i, limb, (x0, y0, x1, y1)))
        return out

    def __call__(self, image: np.ndarray, frame: FramePerceptionInput) -> tuple[list[dict[str, float]], list[dict]]:
        """Per-person {"LH": score, "RH": score} and the kept detections (frame pixel coordinates)."""
        H, W = image.shape[:2]
        scores = [{"LH": 0.0, "RH": 0.0} for _ in frame.persons]
        dets = []
        items = self.crops(image, frame)
        if not items:
            return scores, dets
        ims = [cv2.resize(image[y0:y1, x0:x1], (640, 640), interpolation=cv2.INTER_LINEAR) for _, _, (x0, y0, x1, y1) in items]
        res = self.model.predict(ims, imgsz=640, conf=self.det_conf, device=self.device, verbose=False)
        structure = structure_mask(frame, H, W) if any(len(r.boxes) for r in res) else None
        for (i, limb, (x0, y0, x1, y1)), r in zip(items, res):
            sx, sy = (x1 - x0) / 640, (y1 - y0) / 640
            for b, c, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
                bx = np.array([x0 + b[0] * sx, y0 + b[1] * sy, x0 + b[2] * sx, y0 + b[3] * sy])
                ix0, iy0, ix1, iy1 = np.round(bx).astype(int)
                area = max((ix1 - ix0) * (iy1 - iy0), 1)
                ov = structure[max(iy0, 0):max(iy1, 0), max(ix0, 0):max(ix1, 0)].sum() / area
                keep = ov < STRUCTURE_OVERLAP_MAX
                dets.append({"person": i, "limb": limb, "box": bx.round(1).tolist(), "conf": float(c),
                             "label": self.model.names[int(k)], "structure_overlap": float(ov), "kept": bool(keep)})
                if keep:
                    scores[i][limb] = max(scores[i][limb], float(c))
        return scores, dets
