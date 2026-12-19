"""Top-down pose utilities shared by ViTPose++ (and the MoveNet floor): person crops, heatmap targets,
augmentation, decoding and COCO-format predictions.

Conventions (ViTPose / SimpleBaseline): the person box is expanded to the model aspect ratio
(w:h = 192:256) and scaled by 1.25; an affine warp maps it to the 256×192 input; targets are Gaussian
heatmaps at 1/4 resolution (64×48, σ = 2) weighted by keypoint visibility. Decoding takes the heatmap
argmax with a quarter-pixel shift toward the higher neighbor and maps back through the inverse affine.
Training augmentation: random scale (±25%), rotation (±30°, p = 0.6), horizontal flip with COCO-17 flip
pairs, color jitter, Gaussian noise / motion blur, and random erasing (occlusion, p = 0.3).
"""

from __future__ import annotations

import math
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from cabaccess.schemas.perception import COCO_FLIP_INDEX

INPUT_HW = (256, 192)
HEATMAP_HW = (64, 48)
SIGMA = 2.0
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def box_to_center_scale(box_xywh: np.ndarray, aspect: float = INPUT_HW[1] / INPUT_HW[0], pad: float = 1.25) -> tuple[np.ndarray, np.ndarray]:
    x, y, w, h = box_xywh
    c = np.array([x + w / 2, y + h / 2], np.float32)
    if w > aspect * h:
        h = w / aspect
    else:
        w = h * aspect
    return c, np.array([w, h], np.float32) * pad


def affine_matrix(center: np.ndarray, size: np.ndarray, rot_deg: float, out_hw: tuple[int, int]) -> np.ndarray:
    """2×3 matrix mapping the rotated box (center, size) to the output image."""
    oh, ow = out_hw
    r = math.radians(rot_deg)
    cs, sn = math.cos(r), math.sin(r)
    src_dir = np.array([-sn, cs]) * size[1] * 0.5            # rotated "down" direction; "right" = it turned −90°
    src = np.stack([center, center + src_dir, center + np.array([src_dir[1], -src_dir[0]]) * size[0] / size[1]]).astype(np.float32)
    dst = np.array([[ow / 2, oh / 2], [ow / 2, oh], [ow, oh / 2]], np.float32)
    return cv2.getAffineTransform(src, dst)


def warp_points(pts: np.ndarray, M: np.ndarray) -> np.ndarray:
    return pts @ M[:, :2].T + M[:, 2]


def gaussian_heatmaps(kpts: np.ndarray, vis: np.ndarray, M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Targets (17, 64, 48) and weights (17,) for keypoints in image coordinates."""
    hh, hw = HEATMAP_HW
    stride = INPUT_HW[0] / hh
    p = warp_points(kpts, M) / stride
    ys, xs = np.mgrid[0:hh, 0:hw]
    t = np.zeros((17, hh, hw), np.float32)
    w = vis.astype(np.float32).copy()
    for j in range(17):
        if w[j] <= 0:
            continue
        x, y = p[j]
        if not (-3 * SIGMA <= x < hw + 3 * SIGMA and -3 * SIGMA <= y < hh + 3 * SIGMA):
            w[j] = 0
            continue
        t[j] = np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2 * SIGMA**2))
    return t, w


def decode_heatmaps(hm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N, 17, h, w) → coordinates in heatmap pixels (N, 17, 2) and max values (N, 17)."""
    n, k, h, w = hm.shape
    flat = hm.reshape(n, k, -1)
    idx = flat.argmax(-1)
    maxv = flat.max(-1)
    xy = np.stack([idx % w, idx // w], -1).astype(np.float32)
    for i in range(n):
        for j in range(k):
            x, y = int(xy[i, j, 0]), int(xy[i, j, 1])
            if 0 < x < w - 1:
                xy[i, j, 0] += 0.25 * np.sign(hm[i, j, y, x + 1] - hm[i, j, y, x - 1])
            if 0 < y < h - 1:
                xy[i, j, 1] += 0.25 * np.sign(hm[i, j, y + 1, x] - hm[i, j, y - 1, x])
    return xy, maxv


class TopDownDataset(Dataset):
    """Person instances (COCO pose annotations with a box) → (input tensor, heatmaps, weights, meta)."""

    def __init__(self, coco: dict, train: bool, boxes: dict[int, list] | None = None, erasing_p: float = 0.3):
        self.train = train
        self.erasing_p = erasing_p
        self.files = {im["id"]: im["file_name"] for im in coco["images"]}
        if boxes is None:
            self.items = [(a["image_id"], np.asarray(a["bbox"], np.float32), np.asarray(a["keypoints"], np.float32).reshape(17, 3), a["id"], 1.0)
                          for a in coco["annotations"] if not a.get("iscrowd") and a["bbox"][2] > 1 and a["bbox"][3] > 1]
        else:   # detector boxes (inference): {image_id: [[x, y, w, h, score], ...]}
            self.items = [(iid, np.asarray(b[:4], np.float32), np.zeros((17, 3), np.float32), -1, float(b[4]))
                          for iid, bs in boxes.items() for b in bs]
        self._cache: dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.items)

    def _image(self, iid: int) -> np.ndarray:
        img = cv2.imread(self.files[iid])
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def __getitem__(self, i: int):
        iid, box, kp, aid, score = self.items[i]
        img = self._image(iid)
        c, s = box_to_center_scale(box)
        rot, flip = 0.0, False
        if self.train:
            s = s * np.clip(np.random.randn() * 0.25 + 1, 0.75, 1.25)
            if random.random() < 0.6:
                rot = float(np.clip(np.random.randn() * 30, -45, 45))
            flip = random.random() < 0.5
        M = affine_matrix(c, s, rot, INPUT_HW)
        crop = cv2.warpAffine(img, M, (INPUT_HW[1], INPUT_HW[0]), flags=cv2.INTER_LINEAR)
        kxy, vis = kp[:, :2].copy(), (kp[:, 2] > 0).astype(np.float32)
        if flip:
            crop = crop[:, ::-1].copy()
            M = np.array([[-1, 0, INPUT_HW[1] - 1], [0, 1, 0]], np.float64) @ np.vstack([M, [0, 0, 1]])
            kxy, vis = kxy[list(COCO_FLIP_INDEX)], vis[list(COCO_FLIP_INDEX)]
        if self.train:
            crop = self._photometric(crop)
        t, w = gaussian_heatmaps(kxy, vis, M) if aid >= 0 else (np.zeros((17, *HEATMAP_HW), np.float32), np.zeros(17, np.float32))
        x = (crop.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        meta = {"image_id": iid, "ann_id": aid, "M": M.astype(np.float32), "score": score, "box": box}
        return torch.from_numpy(x.transpose(2, 0, 1)), torch.from_numpy(t), torch.from_numpy(w), meta

    def _photometric(self, crop: np.ndarray) -> np.ndarray:
        img = crop.astype(np.float32)
        img = img * random.uniform(0.7, 1.3) + random.uniform(-25, 25)                  # brightness/contrast
        if random.random() < 0.2:
            img += np.random.randn(*img.shape) * random.uniform(3, 15)                     # Gaussian noise
        img = np.clip(img, 0, 255).astype(np.uint8)
        if random.random() < 0.15:                                                         # motion blur
            k = random.choice([3, 5, 7])
            ker = np.zeros((k, k), np.float32)
            ker[k // 2, :] = 1 / k
            img = cv2.filter2D(img, -1, ker)
        if random.random() < self.erasing_p:                                               # occlusion
            h, w = img.shape[:2]
            eh, ew = int(h * random.uniform(0.1, 0.35)), int(w * random.uniform(0.1, 0.35))
            y0, x0 = random.randint(0, h - eh), random.randint(0, w - ew)
            img[y0:y0 + eh, x0:x0 + ew] = np.random.randint(0, 255, 3)
        return img


def collate(batch):
    x, t, w, meta = zip(*batch)
    return torch.stack(x), torch.stack(t), torch.stack(w), list(meta)


def to_coco_results(hm: np.ndarray, metas: list[dict]) -> list[dict]:
    """Heatmaps (N, 17, 64, 48) → COCO keypoint results in image coordinates."""
    xy, maxv = decode_heatmaps(hm)
    stride = INPUT_HW[0] / HEATMAP_HW[0]
    out = []
    for i, m in enumerate(metas):
        Minv = cv2.invertAffineTransform(m["M"].astype(np.float64)[:2])
        pts = warp_points(xy[i] * stride, Minv)
        k = np.concatenate([pts, maxv[i][:, None]], 1)
        score = float(maxv[i][maxv[i] > 0.2].mean()) if (maxv[i] > 0.2).any() else float(maxv[i].mean())
        x, y, bw, bh = m["box"]
        out.append({"image_id": int(m["image_id"]), "category_id": 4, "keypoints": k.reshape(-1).round(3).tolist(),
                    "score": score * float(m["score"]), "bbox": [float(x), float(y), float(bw), float(bh)]})
    return out
