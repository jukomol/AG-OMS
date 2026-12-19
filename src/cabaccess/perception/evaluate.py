"""Reproduce the reported metrics of the frozen perception with the stored weights, then re-evaluate the frozen
models on session-grouped data.

* Reproduction: the deployed refit models on the 37-image test folder of the perception training frames, with the
  original scorer (pycocotools at full resolution; OKS area 0.53 × box, bystander ignore regions, PCK
  wrists/ankles), compared with the numbers stored in the original training job records.
* Leakage check: the development CV of the frozen perception was grouped by recording session (StratifiedGroupKFold),
  but its test folder shares sessions with the development images and the refit models were trained on all development
  images. The grouped re-evaluation therefore runs the five fold checkpoints on their held-out sessions (recomputed
  per fold and pooled out-of-fold) and audits how close every test image lies in time to a development image.
Outputs (in ``reports/phase2/``): ``reproduction.json``, ``grouped_reevaluation.csv``, ``test_proximity_audit.csv``.
Run: ``python -m cabaccess.perception.evaluate``
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from cabaccess.paths import DATA, RESULTS, WORK
from cabaccess.perception.coco_eval import evaluate_pose, evaluate_seg
from cabaccess.perception.coco_io import load_coco, split_images, subset
from cabaccess.perception.ultra import predict_coco as ultra_predict
from cabaccess.perception.vitpose_adapter import predict_coco as vp_predict

OUT = RESULTS / "reports" / "phase2"
MP = WORK / "models" / "perception"
DETS = DATA / "processed" / "exports" / "person_dets_yolo11m.json"
TOL = 0.005          # "rounding": half an AP point


def manifest_entries() -> list[dict]:
    return json.loads((MP / "manifest.json").read_text())["entries"]


def ckpt(model: str, role_prefix: str) -> tuple[Path, dict]:
    for e in manifest_entries():
        if e["model"] == model and e["role"].startswith(role_prefix) and not e["dst"].endswith(("MODEL_CARD.md", "config.json")):
            return WORK / e["dst"], e
    raise KeyError((model, role_prefix))


def seg_eval(checkpoint: Path, names: list[str], gt_all: dict) -> tuple[dict, list[dict]]:
    gt = subset(gt_all, names)
    preds = ultra_predict(str(checkpoint), gt["images"], "segment", 1280)
    return evaluate_seg(preds, gt), preds


def pose_eval(checkpoint_dir: Path, names: list[str], gt_all: dict) -> tuple[dict, list[dict]]:
    gt = subset(gt_all, names)
    preds = vp_predict({}, str(checkpoint_dir), gt["images"], DETS)
    return evaluate_pose(preds, gt), preds


def tci(vals: list[float]) -> tuple[float, float, float]:
    v = np.asarray(vals, float)
    m, se = float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))
    h = sps.t.ppf(0.975, len(v) - 1) * se
    return m, m - h, m + h


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    seg_gt, pose_gt = load_coco("seg"), load_coco("pose_ignore")
    test_names, dev_names = split_images("refit", "test"), split_images("refit", "train")
    rows, repro = [], {"tolerance_AP": TOL, "refit": {}, "folds": {}}
    # ---- reproduction: refit models on the test folder ---------------------------------------------------------
    seg_ck, seg_e = ckpt("yolo11s-seg", "machinery segmentation (deployed refit)")
    m, _ = seg_eval(seg_ck, test_names, seg_gt)
    repro["refit"]["yolo11s-seg"] = {"v2": seg_e["v2_metrics_test"], "v5": m,
                                     "delta_mask_AP": m["mask_AP"] - seg_e["v2_metrics_test"]["mask_AP"], "pass": abs(m["mask_AP"] - seg_e["v2_metrics_test"]["mask_AP"]) <= TOL}
    rows.append({"model": "yolo11s-seg", "split": "test folder (37 images, 2 sessions shared with dev)", "fold": "refit", "metric": "mask_AP", "v2": seg_e["v2_metrics_test"]["mask_AP"], "v5": m["mask_AP"]})
    pose_ck, pose_e = ckpt("vitpose-plus-base", "person pose")
    m, _ = pose_eval(pose_ck.parent, test_names, pose_gt)
    repro["refit"]["vitpose-plus-base"] = {"v2": pose_e["v2_metrics_test"], "v5": m,
                                           "delta_oks_AP": m["oks_AP"] - pose_e["v2_metrics_test"]["oks_AP"], "pass": abs(m["oks_AP"] - pose_e["v2_metrics_test"]["oks_AP"]) <= TOL}
    rows.append({"model": "vitpose-plus-base", "split": "test folder (37 images, 2 sessions shared with dev)", "fold": "refit", "metric": "oks_AP", "v2": pose_e["v2_metrics_test"]["oks_AP"], "v5": m["oks_AP"]})
    print("refit reproduction:", json.dumps({k: {"delta": v.get("delta_mask_AP", v.get("delta_oks_AP")), "pass": v["pass"]} for k, v in repro["refit"].items()}))
    # ---- grouped re-evaluation: fold checkpoints on their held-out sessions ------------------------------------
    for model, prefix, fn, gt_all, key in (("yolo11s-seg", "fold", seg_eval, seg_gt, "mask_AP"), ("vitpose-plus-base", "fold", pose_eval, pose_gt, "oks_AP")):
        oof_preds, per_fold_val, per_fold_test = [], [], []
        for k in range(5):
            ck, e = ckpt(model, f"fold {k} ")
            ck = ck if model == "yolo11s-seg" else ck.parent
            val_names = split_images(k, "val")
            mv, pv = fn(ck, val_names, gt_all)
            mt, _ = fn(ck, test_names, gt_all)
            oof_preds += pv
            per_fold_val.append(mv[key]); per_fold_test.append(mt[key])
            repro["folds"][f"{model}/fold{k}"] = {"val_v2": e["v2_metrics_val"][key], "val_v5": mv[key], "test_v2": e["v2_metrics_test"][key], "test_v5": mt[key],
                                                 "pass": abs(mv[key] - e["v2_metrics_val"][key]) <= TOL and abs(mt[key] - e["v2_metrics_test"][key]) <= TOL,
                                                 "n_val_images": len(val_names), "val_sessions": sorted({im["group_id"] for im in subset(gt_all, val_names)["images"]})}
            rows.append({"model": model, "split": f"fold {k} validation (held-out sessions)", "fold": k, "metric": key, "v2": e["v2_metrics_val"][key], "v5": mv[key], "n_images": len(val_names)})
            rows.append({"model": model, "split": "test folder, fold model", "fold": k, "metric": key, "v2": e["v2_metrics_test"][key], "v5": mt[key], "n_images": len(test_names)})
            print(f"{model} fold {k}: val v2 {e['v2_metrics_val'][key]:.4f} v5 {mv[key]:.4f}; test v2 {e['v2_metrics_test'][key]:.4f} v5 {mt[key]:.4f}")
        pooled = (evaluate_seg if model == "yolo11s-seg" else evaluate_pose)(oof_preds, subset(gt_all, dev_names))
        mean, lo, hi = tci(per_fold_val)
        tm, tlo, thi = tci(per_fold_test)
        repro["folds"][f"{model}/summary"] = {"val_mean": mean, "val_ci95": [lo, hi], "val_per_fold": per_fold_val, "pooled_oof": pooled,
                                              "test_by_fold_models_mean": tm, "test_by_fold_models_ci95": [tlo, thi]}
        rows.append({"model": model, "split": "grouped CV, mean of 5 folds [95 % t-CI]", "fold": "mean", "metric": key, "v2": None, "v5": mean, "v5_lo": lo, "v5_hi": hi})
        rows.append({"model": model, "split": "grouped CV, pooled out-of-fold (283 dev images)", "fold": "pooled", "metric": key, "v2": None, "v5": pooled[key], "n_images": len(dev_names)})
    # ---- proximity audit: every test image vs the nearest development image of the same session ----------------
    ft = pd.read_parquet(DATA / "interim" / "frame_trace.parquet")
    d1 = ft[ft["dataset"] == "D1"]
    dev, test = d1[d1["split"] == "dev"], d1[d1["split"] == "test"]
    aud = []
    for r in test.itertuples():
        same = dev[dev["group_id"] == r.group_id]
        gap = float((same["abs_t"] - r.abs_t).abs().min()) if len(same) else float("inf")
        aud.append({"image": r.image, "session": r.group_id, "n_dev_same_session": int(len(same)), "min_gap_to_dev_s": gap})
    aud = pd.DataFrame(aud)
    aud.to_csv(OUT / "test_proximity_audit.csv", index=False)
    repro["test_proximity"] = {"n_test": int(len(aud)), "share_with_dev_in_same_session": float((aud["n_dev_same_session"] > 0).mean()),
                               "min_gap_s_quantiles": aud["min_gap_to_dev_s"].quantile([0, 0.25, 0.5, 0.75, 1.0]).round(2).to_dict(),
                               "n_within_2s": int((aud["min_gap_to_dev_s"] <= 2.0).sum()), "n_within_0.2s": int((aud["min_gap_to_dev_s"] <= 0.2).sum())}
    repro["seconds"] = round(time.time() - t0, 1)
    pd.DataFrame(rows).to_csv(OUT / "grouped_reevaluation.csv", index=False)
    (OUT / "reproduction.json").write_text(json.dumps(repro, indent=1, default=float))
    print(json.dumps({k: repro[k] for k in ("refit", "test_proximity", "seconds")}, indent=1, default=float)[:3000])


if __name__ == "__main__":
    main()
