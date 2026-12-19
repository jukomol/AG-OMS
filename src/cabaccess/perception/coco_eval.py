"""Uniform evaluation for every framework, computed with pycocotools.

Segmentation: mask AP@[.50:.95] (primary), AP50, AP75, per-class AP, Boundary AP, box AP.
Pose: OKS AP@[.50:.95] (primary), AP50, AP75 — unannotated bystanders are ``iscrowd`` ignore regions —
and PCK for wrists and ankles separately: a GT joint is correct when the matched prediction lies within
α = 0.1 × sqrt(GT box area) (person scale; torso keypoints are often unlabeled in the overhead views).
Predictions are matched to GT persons greedily by OKS (≥ 0.1).
"""

from __future__ import annotations

import numpy as np

from cabaccess.perception.coco_metrics import COCO_KPT_SIGMAS, coco_evaluate, pck

# Persons have no masks, so the OKS scale uses COCO's segment-area proxy 0.53 x box area (Ultralytics'
# convention); the exported `area` (= box area) would make OKS ~1.9x more lenient than COCO. PCK keeps box area.
OKS_AREA_FACTOR = 0.53

WRISTS, ANKLES = (9, 10), (15, 16)


def top_k(results: list[dict], k: int, per_category: bool = True) -> list[dict]:
    """Highest-scoring ``k`` results per image (and category). Lossless for COCO AP: COCOeval keeps only the top
    ``maxDets[-1]`` detections per image and category (100 for segm/bbox, 20 for keypoints), stably sorted by score."""
    groups: dict[tuple, list] = {}
    for r in results:
        groups.setdefault((r["image_id"], r["category_id"] if per_category else 0), []).append(r)
    out = []
    for g in groups.values():
        out += sorted(g, key=lambda r: -r["score"])[:k]
    return out


def evaluate_seg(results: list[dict], gt: dict, fast: bool = False) -> dict:
    """``fast``: mask AP only (per-epoch validation); the values equal the full evaluation's."""
    results = top_k(results, 100)
    mask = coco_evaluate(gt, results, "segm")
    if fast:
        return {"mask_AP": mask["AP"], "mask_AP50": mask["AP50"], "mask_AP75": mask["AP75"]}
    boundary = coco_evaluate(gt, results, "segm", boundary=True)
    box = coco_evaluate(gt, [{k: v for k, v in r.items() if k != "segmentation"} for r in results], "bbox")
    out = {"mask_AP": mask["AP"], "mask_AP50": mask["AP50"], "mask_AP75": mask["AP75"],
           "boundary_AP": boundary["AP"], "box_AP": box["AP"], "box_AP50": box["AP50"]}
    for c, v in mask["per_class_AP"].items():
        out[f"AP_{c}"] = v
    for c, v in boundary["per_class_AP"].items():
        out[f"BAP_{c}"] = v
    return out


def _oks(dt: np.ndarray, gt: np.ndarray, area: float) -> float:
    vis = gt[:, 2] > 0
    if not vis.any():
        return 0.0
    d2 = ((dt[:, :2] - gt[:, :2]) ** 2).sum(1)
    k2 = (2 * COCO_KPT_SIGMAS) ** 2
    e = d2 / (k2 * (area + np.spacing(1)) * 2)
    return float(np.exp(-e[vis]).mean())


def evaluate_pose(results: list[dict], gt: dict, alpha: float = 0.1, fast: bool = False) -> dict:
    """``fast``: OKS AP only, on the top-20 persons per image (COCOeval's keypoint maxDets; same values), no PCK."""
    gt_oks = {**gt, "annotations": [a if a.get("iscrowd") else {**a, "area": a["area"] * OKS_AREA_FACTOR}
                                    for a in gt["annotations"]]}
    k = coco_evaluate(gt_oks, top_k(results, 20) if fast else results, "keypoints")
    out = {"oks_AP": k["AP"], "oks_AP50": k["AP50"], "oks_AP75": k["AP75"], "oks_AR": k.get("AR", float("nan"))}
    if fast:
        return out
    preds_by_img: dict[int, list] = {}
    for r in results:
        preds_by_img.setdefault(r["image_id"], []).append(r)
    P, G, V, S = [], [], [], []
    for a in gt["annotations"]:
        if a.get("iscrowd", 0) or a.get("num_keypoints", 0) == 0:
            continue
        g = np.asarray(a["keypoints"], float).reshape(17, 3)
        cands = sorted(preds_by_img.get(a["image_id"], []), key=lambda r: -r["score"])
        best, best_oks = None, 0.1
        for r in cands:
            o = _oks(np.asarray(r["keypoints"], float).reshape(17, 3), g, a["area"])
            if o > best_oks:
                best, best_oks = r, o
        pk = np.asarray(best["keypoints"], float).reshape(17, 3)[:, :2] if best else np.full((17, 2), 1e9)
        P.append(pk)
        G.append(g[:, :2])
        V.append(g[:, 2] > 0)
        S.append(np.sqrt(a["area"]))
    if P:
        res = pck(np.stack(P), np.stack(G), np.stack(V), np.array(S), threshold=alpha, joints=list(WRISTS + ANKLES))
        out["PCK_wrists"] = float(np.nanmean([res[j] for j in WRISTS]))
        out["PCK_ankles"] = float(np.nanmean([res[j] for j in ANKLES]))
        out["n_gt_persons"] = len(P)
    return out
