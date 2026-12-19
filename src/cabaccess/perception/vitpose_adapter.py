"""ViTPose++ adapter (HF transformers, env agri-hf) for the pose training protocol.

* Model: ``VitPoseForPoseEstimation`` (usyd-community/vitpose-plus-base / -large), MoE backbone with
  ``dataset_index = 0`` (COCO expert).
* Loss: visibility-weighted MSE on 64×48 heatmaps (the HF port has no loss).
* Phase A: backbone frozen (only the heatmap head trains) for ``phase_a_epochs``; Phase B: all
  parameters, LR × 0.1, cosine decay, weight decay × 2, AMP, early stopping on validation OKS AP
  computed with ground-truth boxes (patience 20, reset at unfreeze).
* "Framework default" optimizer: AdamW, lr 5e-4, weight decay 0.1 (ViTPose reference configuration).
  Batch 32 with gradient accumulation 2 (effective 64; ViTPose-L fits 32 at 256×192).
* Validation keeps the pre-specified top-down convention: GT boxes for early stopping; end-to-end evaluation
  uses cached person-detector boxes (``person_dets`` file) — see ``predict_coco``.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from cabaccess.perception.topdown import TopDownDataset, collate, to_coco_results

DEFAULT_LR, DEFAULT_WD = 5e-4, 0.1


def _load(repo_or_ckpt: str):
    from transformers import VitPoseForPoseEstimation

    return VitPoseForPoseEstimation.from_pretrained(repo_or_ckpt)


@torch.no_grad()
def infer(model, loader, flip_test: bool = True) -> list[dict]:
    model.eval()
    res = []
    from cabaccess.schemas.perception import COCO_FLIP_INDEX

    for x, _, _, meta in loader:
        x = x.cuda(non_blocking=True)
        idx = torch.zeros(len(x), dtype=torch.long, device="cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            hm = model(pixel_values=x, dataset_index=idx).heatmaps.float()
            if flip_test:
                hf = model(pixel_values=torch.flip(x, [3]), dataset_index=idx).heatmaps.float()
                hf = torch.flip(hf, [3])[:, list(COCO_FLIP_INDEX)]
                hm = (hm + hf) / 2
        res += to_coco_results(hm.cpu().numpy(), meta)
    return res


def _val_ap(model, coco_val: dict, batch: int, workers: int) -> float:
    from cabaccess.perception.coco_eval import evaluate_pose

    dl = DataLoader(TopDownDataset(coco_val, train=False), batch_size=batch, num_workers=workers, collate_fn=collate)
    return float(evaluate_pose(infer(model, dl), coco_val)["oks_AP"])


def _run_phase(model, train_dl, coco_val, epochs: int, lr: float, wd: float, cosine: bool, freeze_backbone: bool,
               patience: int | None, accum: int, ckpt: Path, logger, val_batch: int, workers: int,
               stop_after: int | None = None) -> dict:
    """``coco_val=None`` + ``stop_after`` = refit: the ``epochs``-long schedule run for ``stop_after`` epochs, no
    validation, last weights saved."""
    for name, p in model.named_parameters():
        p.requires_grad_(not (freeze_backbone and name.startswith("backbone")))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    steps = epochs * math.ceil(len(train_dl) / accum)
    warm = min(200, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(warm, 1)) * (0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)) if cosine else 1.0))
    scaler = torch.amp.GradScaler("cuda")
    best, best_ep, curve = -1.0, -1, []
    for ep in range(epochs):
        if stop_after is not None and ep >= stop_after:
            break
        model.train()
        t0 = time.time()
        tot = 0.0
        for i, (x, t, w, _) in enumerate(train_dl):
            x, t, w = x.cuda(non_blocking=True), t.cuda(non_blocking=True), w.cuda(non_blocking=True)
            idx = torch.zeros(len(x), dtype=torch.long, device="cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                hm = model(pixel_values=x, dataset_index=idx).heatmaps.float()
            loss = (((hm - t) ** 2).mean((2, 3)) * w).mean() / accum
            scaler.scale(loss).backward()
            if (i + 1) % accum == 0 or i + 1 == len(train_dl):
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            tot += float(loss) * accum
        if coco_val is None:
            curve.append({"epoch": ep, "loss": tot / len(train_dl), "val_ap": float("nan"), "seconds": time.time() - t0})
            logger.info("epoch %d loss %.5f (refit, no validation)", ep, tot / len(train_dl))
            continue
        ap = _val_ap(model, coco_val, val_batch, workers)
        curve.append({"epoch": ep, "loss": tot / len(train_dl), "val_ap": ap, "seconds": time.time() - t0})
        logger.info("epoch %d loss %.5f val OKS AP %.4f (%.0fs)", ep, tot / len(train_dl), ap, time.time() - t0)
        if ap > best:
            best, best_ep = ap, ep
            model.save_pretrained(ckpt)
        if patience is not None and ep - best_ep >= patience:
            logger.info("early stop at epoch %d (best %d: %.4f)", ep, best_ep, best)
            break
    if coco_val is None:
        model.save_pretrained(ckpt)
        best_ep, best = len(curve) - 1, float("nan")
    return {"epochs": len(curve), "best_epoch": best_ep, "best_val_internal": best,
            "curve": {"epoch": [c["epoch"] for c in curve], "val_ap": [c["val_ap"] for c in curve]}}


def train_two_phase(job: dict, logger) -> dict:
    from cabaccess.perception.coco_io import load_coco, split_images, subset

    out = Path(job["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    p = job["protocol"]
    coco = load_coco("pose_ignore")
    tr, va = subset(coco, split_images(job["fold"], "train")), subset(coco, split_images(job["fold"], "val"))
    bs, accum = job["extra"].get("batch", 32), job["extra"].get("accum", 2)
    dl = DataLoader(TopDownDataset(tr, train=True, erasing_p=p["erasing_p"]), batch_size=bs, shuffle=True,
                    num_workers=p["workers"], collate_fn=collate, drop_last=True, persistent_workers=True)
    lr = DEFAULT_LR * job["lr_mult"]
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    a_ck, b_ck = out / "phaseA", out / "phaseB"
    phases = {}
    refit = bool(p.get("refit"))
    if refit:                               # the refit "val" split is the test folder: never evaluated during training
        va = None
    gradual = p.get("gradual", True)            # ablation: False = no Phase A, Phase B from the pretrained weights
    if gradual and not (a_ck / "config.json").exists():
        m = _load(job["extra"]["repo"]).cuda()
        phases["A"] = _run_phase(m, dl, va, p["phase_a_epochs"], lr, DEFAULT_WD, False, True, None, accum, a_ck, logger, 64,
                                 p["workers"], stop_after=p["stop_a"] if refit else None)
        (out / "phaseA.json").write_text(json.dumps(phases["A"]))
    if refit and p["stop_b"] == 0:
        return {"base_lr": lr, "train_seconds": time.time() - t0, "checkpoint": str(a_ck), "phases": phases,
                "peak_train_vram_mib": torch.cuda.max_memory_allocated() / 2**20}
    m = _load(str(a_ck) if gradual else job["extra"]["repo"]).cuda()
    phases["B"] = _run_phase(m, dl, va, p["phase_b_max_epochs"], p["phase_b_lr_factor"] * lr, DEFAULT_WD * p["wd_factor"],
                             True, False, None if refit else p["patience"], accum, b_ck, logger, 64, p["workers"],
                             stop_after=p["stop_b"] if refit else None)
    return {"base_lr": lr, "train_seconds": time.time() - t0, "checkpoint": str(b_ck), "phases": phases,
            "peak_train_vram_mib": torch.cuda.max_memory_allocated() / 2**20}


def predict_coco(job: dict, checkpoint: str, images: list[dict], dets_file: Path, gt_boxes_coco: dict | None = None) -> list[dict]:
    """End-to-end top-down predictions with cached detector boxes (or GT boxes if ``gt_boxes_coco``)."""
    model = _load(checkpoint).cuda()
    ids = {im["id"] for im in images}
    coco_like = {"images": images, "annotations": [], "categories": []}
    if gt_boxes_coco is not None:
        ds = TopDownDataset({**gt_boxes_coco, "images": images}, train=False)
    else:
        dets = json.loads(Path(dets_file).read_text())
        name_to_id = {im["image"]: im["id"] for im in images}
        boxes = {name_to_id[n]: bs for n, bs in dets.items() if n in name_to_id}
        ds = TopDownDataset(coco_like, train=False, boxes=boxes)
    dl = DataLoader(ds, batch_size=64, num_workers=4, collate_fn=collate)
    return [r for r in infer(model, dl) if r["image_id"] in ids]
