"""Ultralytics adapter (YOLO11 / YOLO26 segmentation and pose) for the perception training protocol.

Protocol:
* Phase A: backbone frozen (first 11 layers), heads trained ``phase_a_epochs`` at the base LR.
* Phase B: unfrozen, LR = 0.1 × base, cosine decay, weight decay = 2 × default, early stopping on
  validation mask AP@[.50:.95] (seg) / OKS AP@[.50:.95] (pose) with patience 20 (counter reset at
  unfreeze: Phase B is a new run started from Phase A's last weights).
* Optimizer: AdamW (momentum 0.9). The "framework default" LR is the one Ultralytics' ``optimizer=auto``
  picks for a dataset of this size: 0.002·5 / (4 + nc); it is made explicit so the LR sweep multiplies a
  fixed base. Everything else mirrors what ``optimizer=auto`` does: ``warmup_bias_lr = 0`` and gradient
  accumulation to the default nominal batch 64 (8 batches of 8 per step). With either the default
  bias warmup of 0.1 or nbs = 8 the pretrained head collapses in the first epoch.
* Augmentation: random crop/scale (mosaic + affine scale), color jitter (HSV), horizontal flip that
  **swaps left/right railing** (``RandomFlip`` patched) and uses COCO keypoint flip pairs,
  Gaussian noise, motion and defocus blur, copy-paste in "mixup" mode for segmentation (the "flip"
  mode would paste mirrored instances without swapping their class), random erasing for pose
  occlusion. No vertical flip, no MixUp / CutMix.

Ultralytics' fitness is replaced by the pre-specified metric (custom trainers), so ``best.pt`` and the
patience counter follow mask AP / OKS AP alone.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np

SEG_FLIP_MAP = np.array([0, 2, 1, 3], dtype=np.float32)   # stairs, left_railing <-> right_railing, person
METRIC_KEY = {"segment": "metrics/mAP50-95(M)", "pose": "metrics/mAP50-95(P)"}
BACKBONE_LAYERS = 11


def default_lr(nc: int) -> float:
    """LR that Ultralytics' optimizer='auto' selects for < 10k iterations (AdamW)."""
    return round(0.002 * 5 / (4 + nc), 6)


# The 'auto' LR diverges (pose) or stalls (seg) once warmup is active on these ~220-image folds, so the
# Ultralytics sweep is centred on 0.1x it: lr_mult {0.5, 1, 2} -> {0.05, 0.1, 0.2}x default_lr(nc).
LR_SCALE = 0.1


FLIP_SWAP = {"enabled": True}      # off for the merged-handrail ablation (2 classes, nothing to swap)


def install_patches(task: str, swap: bool = True) -> None:
    """Patch RandomFlip so a horizontal flip swaps left/right railing classes (segmentation)."""
    from ultralytics.data import augment

    FLIP_SWAP["enabled"] = swap
    if getattr(augment.RandomFlip, "_agri_patched", False):
        return
    original = augment.RandomFlip.apply_instances

    def apply_instances(self, labels, params):
        labels = original(self, labels, params)
        if (task == "segment" and FLIP_SWAP["enabled"] and params["flip"] and params["direction"] == "horizontal"
                and "cls" in labels):
            cls = labels["cls"]
            if len(cls):
                labels["cls"] = SEG_FLIP_MAP[cls.astype(int).reshape(-1)].reshape(cls.shape).astype(cls.dtype)
        return labels

    augment.RandomFlip.apply_instances = apply_instances
    augment.RandomFlip._agri_patched = True


def albumentations_list(task: str, erasing_p: float) -> list:
    """Pixel-level augmentations (labels unchanged): noise, motion/defocus blur, random erasing (pose)."""
    import albumentations as A

    t = [A.GaussNoise(std_range=(0.02, 0.08), p=0.2), A.MotionBlur(blur_limit=(3, 9), p=0.15),
         A.Defocus(radius=(2, 5), p=0.1)]
    if task == "pose" and erasing_p > 0:
        t.append(A.CoarseDropout(num_holes_range=(1, 4), hole_height_range=(0.04, 0.12),
                                 hole_width_range=(0.02, 0.06), fill=114, p=erasing_p))
    return t


def make_trainer_class(task: str):
    """Trainer whose fitness (best checkpoint + patience) is the pre-specified AP metric only."""
    if task == "segment":
        from ultralytics.models.yolo.segment import SegmentationTrainer as Base
    else:
        from ultralytics.models.yolo.pose import PoseTrainer as Base
    key = METRIC_KEY[task]

    class AgriTrainer(Base):
        _agri_best: float | None = None

        def validate(self):
            metrics, fitness = super().validate()
            if metrics and key in metrics:
                fitness = float(metrics[key])
                if self._agri_best is None or fitness > self._agri_best:
                    self._agri_best = fitness
                self.best_fitness = self._agri_best
            return metrics, fitness

    return AgriTrainer


def train_two_phase(job: dict, logger) -> dict:
    """Run Phase A + Phase B for one (model, fold, LR) job; returns a result dict."""
    import torch
    from ultralytics import YOLO

    task = job["task"]
    p0 = job["protocol"]
    install_patches(task, swap=not p0.get("merged_handrail", False))
    out = Path(job["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    nc = {"segment": 3, "pose": 1}[task]
    base_lr = default_lr(nc) * LR_SCALE * job["lr_mult"]
    p = job["protocol"]
    common = dict(
        data=job["data_yaml"], imgsz=p["imgsz"], batch=p["batch"], nbs=64, workers=p["workers"],  # framework default
        cache="ram", device=0, optimizer="AdamW", momentum=0.9, amp=True, seed=job["seed"], deterministic=True,
        plots=False, verbose=False, project=str(out), exist_ok=True, val=True, save=True,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=0.0, translate=0.1, scale=0.5, shear=0.0, perspective=0.0,
        flipud=0.0, fliplr=0.5, mosaic=1.0, mixup=0.0, cutmix=0.0, close_mosaic=p["close_mosaic"],
        warmup_bias_lr=0.0,  # exactly what Ultralytics' optimizer='auto' sets for AdamW (trainer.build_optimizer)
        copy_paste=p["copy_paste"] if task == "segment" else 0.0, copy_paste_mode="mixup",
        augmentations=albumentations_list(task, p["erasing_p"]) if p["pixel_augs"] else None,
        single_cls=False, rect=False, overlap_mask=True,
    )
    trainer_cls = make_trainer_class(task)
    # Refit (the selected model on all development images): same schedules as CV, stopped at the median best epoch; no
    # validation (the refit "val" split is the test folder) and the last checkpoint is kept, never "best".
    refit = bool(p.get("refit"))
    if refit:
        common["val"] = False
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    res: dict = {"base_lr": base_lr, "phases": {}}
    # ---------------- Phase A (frozen backbone)
    a_dir = out / "phaseA"
    gradual = p.get("gradual", True)            # ablation: False = no Phase A, Phase B from the pretrained weights
    if gradual and (not (a_dir / "weights" / "last.pt").exists() or not job.get("resume", True)):
        model = YOLO(job["weights"])
        if refit:
            model.add_callback("on_fit_epoch_end", _stop_after(p["stop_a"]))
        model.train(trainer=trainer_cls, name="phaseA", epochs=p["phase_a_epochs"], freeze=BACKBONE_LAYERS,
                    lr0=base_lr, lrf=0.01, cos_lr=False, warmup_epochs=p["warmup_a"], weight_decay=p["wd"],
                    patience=10_000, **common)
    res["phases"]["A"] = _phase_summary(a_dir, task) if gradual else {}
    # ---------------- Phase B (unfrozen, early stopping)
    b_dir = out / "phaseB"
    b_last = b_dir / "weights" / "last.pt"
    skip_b = refit and p["stop_b"] == 0
    if skip_b:
        pass
    elif b_last.exists() and job.get("resume", True) and not (b_dir / "DONE").exists():
        model = YOLO(str(b_last))
        if refit:
            model.add_callback("on_fit_epoch_end", _stop_after(p["stop_b"]))
        model.train(resume=True, trainer=trainer_cls)
    elif not (b_dir / "DONE").exists():
        model = YOLO(str(a_dir / "weights" / "last.pt") if gradual else job["weights"])
        if refit:
            model.add_callback("on_fit_epoch_end", _stop_after(p["stop_b"]))
        model.train(trainer=trainer_cls, name="phaseB", epochs=p["phase_b_max_epochs"], freeze=None,
                    lr0=p["phase_b_lr_factor"] * base_lr, lrf=0.01, cos_lr=True, warmup_epochs=p["warmup_b"],
                    weight_decay=p["wd"] * p["wd_factor"], patience=p["patience"], **common)
    if not skip_b:
        (b_dir / "DONE").write_text("ok")
        res["phases"]["B"] = _phase_summary(b_dir, task)
    res["train_seconds"] = time.time() - t0 + 0.0
    res["peak_train_vram_mib"] = torch.cuda.max_memory_allocated() / 2**20
    if refit:
        best = (a_dir if skip_b else b_dir) / "weights" / "last.pt"
        res["checkpoint"] = str(best)
        shutil.copy(best, out / "refit.pt")
        return res
    best = b_dir / "weights" / "best.pt"
    res["checkpoint"] = str(best)
    shutil.copy(best, out / "best.pt")
    return res


def _stop_after(n_epochs: int):
    """Ultralytics callback: stop after ``n_epochs`` epochs of a longer schedule (last.pt is saved first)."""
    def cb(trainer) -> None:
        if trainer.epoch + 1 >= n_epochs:
            trainer.stop = True
    return cb


def _phase_summary(run_dir: Path, task: str) -> dict:
    import pandas as pd

    csv = run_dir / "results.csv"
    if not csv.exists():
        return {}
    df = pd.read_csv(csv)
    df.columns = [c.strip() for c in df.columns]
    key = METRIC_KEY[task]
    i = int(df[key].idxmax())
    return {"epochs": int(len(df)), "best_epoch": int(df.epoch.iloc[i]), "best_val_internal": float(df[key].iloc[i]),
            "seconds": float(df.time.iloc[-1]) if "time" in df else None,
            "curve": df[["epoch", key]].rename(columns={key: "val_ap"}).to_dict("list")}


EVAL_CONF = 0.01   # detections below 1% confidence do not change AP measurably and dominate mask-encoding cost


def assign_side(masks: list, cls: list[int], scores: list[float], width: int) -> list[int]:
    """Merged-handrail ablation: handrail (class 1) → left_railing if its centroid lies image-right of the
    highest-scoring stairs instance, else right_railing (the annotation convention holds for 1,497 / 1,498 GT railings on
    every camera); no stairs predicted → image centre. Returns COCO category ids (1 stairs, 2 left, 3 right)."""
    import numpy as np

    st = [i for i, c in enumerate(cls) if c == 0]
    ref = width / 2
    if st:
        m = masks[max(st, key=lambda i: scores[i])]
        ref = float(np.nonzero(m.any(0))[0].mean()) if m.any() else ref
    out = []
    for m, c in zip(masks, cls):
        if c == 0:
            out.append(1)
        else:
            x = float(np.nonzero(m.any(0))[0].mean()) if m.any() else ref
            out.append(2 if x > ref else 3)
    return out


def predict_coco(checkpoint: str, images: list[dict], task: str, imgsz: int, half: bool = True,
                 merged: bool = False) -> list[dict]:
    """COCO results for ``images`` (COCO image dicts with absolute ``file_name``) at original resolution."""
    from ultralytics import YOLO

    from cabaccess.perception.coco_io import encode_mask

    model = YOLO(checkpoint)
    out = []
    for im in images:
        r = model.predict(im["file_name"], imgsz=imgsz, conf=EVAL_CONF, iou=0.7, max_det=100, retina_masks=True,
                          half=half, verbose=False, device=0)[0]
        if r.boxes is None or len(r.boxes) == 0:
            continue
        cls = r.boxes.cls.cpu().numpy().astype(int)
        scores = r.boxes.conf.cpu().numpy()
        xyxy = r.boxes.xyxy.cpu().numpy()
        if task == "segment":
            masks = r.masks.data.cpu().numpy() > 0.5                             # (N, H, W) at original size
            cats = assign_side(list(masks), list(cls), list(scores), im["width"]) if merged else [int(c) + 1 for c in cls]
            for c, s, m, b in zip(cats, scores, masks, xyxy):
                out.append({"image_id": im["id"], "category_id": c, "segmentation": encode_mask(m),
                            "score": float(s), "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]})
        else:
            kp = r.keypoints.data.cpu().numpy()                                  # (N, 17, 3)
            for s, k, b in zip(scores, kp, xyxy):
                out.append({"image_id": im["id"], "category_id": 4, "keypoints": k.reshape(-1).round(2).tolist(),
                            "score": float(s), "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]})
    return out


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))
