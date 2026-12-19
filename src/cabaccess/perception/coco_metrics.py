"""Shared metrics.

* COCO mask AP / box AP / OKS AP via pycocotools (``COCOeval``), with per-class AP.
* Boundary AP: ``COCOeval`` whose IoU is ``min(mask IoU, boundary IoU)`` (Cheng et al., 2021).
* PCK for selected joints (wrists, ankles) with an explicit normalizer.
* Classification: accuracy, per-class P/R/F1, macro-F1 over present classes, Cohen's κ,
  confusion matrices.
"""

from __future__ import annotations

import contextlib
import copy
import io
from collections.abc import Sequence

import numpy as np
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from sklearn.metrics import cohen_kappa_score, confusion_matrix, precision_recall_fscore_support

COCO_KPT_SIGMAS: np.ndarray = np.array(
    [0.26, 0.25, 0.25, 0.35, 0.35, 0.79, 0.79, 0.72, 0.72, 0.62, 0.62, 1.07, 1.07, 0.87, 0.87, 0.89, 0.89]
) / 10.0

_STAT_NAMES = ("AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl")
_KPT_STAT_NAMES = ("AP", "AP50", "AP75", "APm", "APl", "AR", "AR50", "AR75", "ARm", "ARl")


# --------------------------------------------------------------------------------------
# COCO evaluation
# --------------------------------------------------------------------------------------


def _load_coco(gt: dict) -> COCO:
    coco = COCO()
    coco.dataset = copy.deepcopy(gt)
    with contextlib.redirect_stdout(io.StringIO()):
        coco.createIndex()
    return coco


def _per_class_ap(evaluator, cat_ids: list[int]) -> dict[int, float]:
    """AP@[.50:.95] per category from ``evaluator.eval['precision']`` (area=all, maxDets=last)."""
    precision = evaluator.eval["precision"]  # [T, R, K, A, M]
    out: dict[int, float] = {}
    for k, cat in enumerate(evaluator.params.catIds):
        if cat not in cat_ids:
            continue
        p = precision[:, :, k, 0, -1]
        p = p[p > -1]
        out[cat] = float(p.mean()) if p.size else float("nan")
    return out


def coco_evaluate(
    gt: dict,
    detections: list[dict],
    iou_type: str = "segm",
    kpt_sigmas: np.ndarray | None = None,
    boundary: bool = False,
    dilation_ratio: float = 0.02,
    img_ids: Sequence[int] | None = None,
) -> dict[str, object]:
    """Run COCOeval and return summary stats plus per-class AP.

    Args:
        gt: COCO ground-truth dict (images, annotations, categories).
        detections: COCO result list (``segmentation`` RLE for segm, ``keypoints`` for keypoints).
        iou_type: ``segm``, ``bbox`` or ``keypoints``.
        kpt_sigmas: Per-keypoint OKS sigmas (defaults to COCO-17).
        boundary: Use Boundary IoU (segm only).
        dilation_ratio: Boundary width as a fraction of the image diagonal.
        img_ids: Restrict evaluation to these images.

    Returns:
        ``{"AP": …, "AP50": …, …, "per_class_AP": {cat_name: AP}}``; NaN when no detections.
    """
    coco_gt = _load_coco(gt)
    names = {c["id"]: c["name"] for c in gt["categories"]}
    stat_names = _KPT_STAT_NAMES if iou_type == "keypoints" else _STAT_NAMES
    if len(detections) == 0:
        return {**{k: float("nan") for k in stat_names}, "per_class_AP": {n: float("nan") for n in names.values()}}
    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(copy.deepcopy(detections))
        cls = BoundaryCOCOeval if boundary else COCOeval
        evaluator = cls(coco_gt, coco_dt, iou_type)
        if boundary:
            evaluator.dilation_ratio = dilation_ratio
        if iou_type == "keypoints":
            evaluator.params.kpt_oks_sigmas = COCO_KPT_SIGMAS if kpt_sigmas is None else np.asarray(kpt_sigmas)
        if img_ids is not None:
            evaluator.params.imgIds = list(img_ids)
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    stats = {k: float(v) for k, v in zip(stat_names, evaluator.stats)}
    per_class = _per_class_ap(evaluator, list(names)) if iou_type != "keypoints" else {}
    stats_out: dict[str, object] = dict(stats)
    stats_out["per_class_AP"] = {names[k]: v for k, v in per_class.items()}
    return stats_out


def _mask_to_boundary(mask: np.ndarray, dilation_ratio: float) -> np.ndarray:
    """Inner boundary band of a binary mask (Cheng et al., Boundary IoU).

    Equivalent to the reference implementation (mask minus its erosion by ``d`` iterations of a 3×3
    kernel, zero-padded border) but computed in one pass: a pixel survives d erosions iff its chessboard
    distance to the background (or the image border) exceeds d.
    """
    import cv2

    h, w = mask.shape
    diag = np.sqrt(h**2 + w**2)
    dilation = max(1, int(round(dilation_ratio * diag)))
    padded = cv2.copyMakeBorder(mask.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    dist = cv2.distanceTransform(padded, cv2.DIST_C, 3)[1:h + 1, 1:w + 1]
    return (mask.astype(bool) & (dist <= dilation)).astype(np.uint8)


class BoundaryCOCOeval(COCOeval):
    """COCOeval for ``segm`` whose IoU is ``min(mask IoU, boundary IoU)`` (Boundary AP)."""

    dilation_ratio: float = 0.02

    def computeIoU(self, imgId, catId):  # noqa: N802, N803 — pycocotools API
        p = self.params
        if p.useCats:
            gt, dt = self._gts[imgId, catId], self._dts[imgId, catId]
        else:
            gt = [g for c in p.catIds for g in self._gts[imgId, c]]
            dt = [d for c in p.catIds for d in self._dts[imgId, c]]
        if len(gt) == 0 and len(dt) == 0:
            return []
        inds = np.argsort([-d["score"] for d in dt], kind="mergesort")
        dt = [dt[i] for i in inds][: p.maxDets[-1]]
        g = [x["segmentation"] for x in gt]
        d = [x["segmentation"] for x in dt]
        iscrowd = [int(o["iscrowd"]) for o in gt]
        mask_iou = mask_utils.iou(d, g, iscrowd)
        b_iou = mask_utils.iou(self._boundary_rles(d), self._boundary_rles(g), iscrowd)
        return np.minimum(mask_iou, b_iou)

    def _boundary_rles(self, rles: list) -> list:
        out = []
        for rle in rles:
            band = _mask_to_boundary(mask_utils.decode(rle), self.dilation_ratio)
            out.append(mask_utils.encode(np.asfortranarray(band)))
        return out


# --------------------------------------------------------------------------------------
# PCK
# --------------------------------------------------------------------------------------


def pck(
    pred: np.ndarray,
    gt: np.ndarray,
    visible: np.ndarray,
    normalizer: np.ndarray,
    threshold: float = 0.2,
    joints: Sequence[int] | None = None,
) -> dict[int, float]:
    """Percentage of correct keypoints per joint.

    Args:
        pred: (N, K, 2) predicted coordinates (matched to GT persons).
        gt: (N, K, 2) ground-truth coordinates.
        visible: (N, K) bool — only labeled GT joints are scored.
        normalizer: (N,) per-person scale (e.g. torso diameter or box diagonal), > 0.
        threshold: Correct if distance ≤ ``threshold × normalizer``.
        joints: Joint indices to report (default all).

    Returns:
        ``{joint_index: PCK}`` (NaN when a joint is never visible).
    """
    pred, gt = np.asarray(pred, float), np.asarray(gt, float)
    dist = np.linalg.norm(pred - gt, axis=-1)  # (N, K)
    correct = dist <= threshold * np.asarray(normalizer, float)[:, None]
    vis = np.asarray(visible, bool)
    out: dict[int, float] = {}
    for j in joints if joints is not None else range(gt.shape[1]):
        n = vis[:, j].sum()
        out[int(j)] = float(correct[vis[:, j], j].mean()) if n else float("nan")
    return out


# --------------------------------------------------------------------------------------
# Classification
# --------------------------------------------------------------------------------------


def macro_f1_present(y_true: Sequence, y_pred: Sequence, labels: Sequence) -> float:
    """Macro-F1 over the classes of ``labels`` that occur in ``y_true``."""
    yt = np.asarray(y_true)
    present = [lab for lab in labels if np.any(yt == lab)]
    if not present:
        return float("nan")
    _, _, f1, _ = precision_recall_fscore_support(yt, np.asarray(y_pred), labels=present, zero_division=0)
    return float(np.mean(f1))


def classification_summary(y_true: Sequence, y_pred: Sequence, labels: Sequence[str]) -> dict[str, object]:
    """Accuracy, per-class P/R/F1/support, macro-F1 (present classes), κ and confusion matrix.

    Precision of a class with no predicted positives is NaN (flagged), not 0.
    """
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    labels = list(labels)
    prec, rec, f1, sup = precision_recall_fscore_support(yt, yp, labels=labels, zero_division=np.nan)
    present = [lab for lab in labels if np.any(yt == lab)]
    missing = [lab for lab in labels if lab not in present]
    kappa = float(cohen_kappa_score(yt, yp, labels=labels)) if len(np.unique(np.concatenate([yt, yp]))) > 1 else float("nan")
    return {
        "n": int(yt.size),
        "accuracy": float(np.mean(yt == yp)) if yt.size else float("nan"),
        "macro_f1": macro_f1_present(yt, yp, labels),
        "kappa": kappa,
        "per_class": {
            lab: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(s)}
            for lab, p, r, f, s in zip(labels, prec, rec, f1, sup)
        },
        "classes_absent": missing,
        "confusion": confusion_matrix(yt, yp, labels=labels).tolist(),
        "labels": labels,
    }
