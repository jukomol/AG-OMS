"""Facing-estimate validation and contact κ (definitions fixed before running): facing-estimate
validation and contact κ by segmenter on the 320 perception frames. Read-only on every input; no model is trained or
re-evaluated (stored fold-model predictions only). Writes additional/perception/validation.json under the results root.
Run: python -m cabaccess.analyses.perception_validation"""
from __future__ import annotations

import copy
import json

import cv2
import numpy as np
import pandas as pd
from pycocotools import mask as mask_util
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from cabaccess.features import frame as F
from cabaccess.features.frame import L_HIP, L_SH, R_HIP, R_SH
from cabaccess.features.geometry import CFG, in_poly, seq_geometry
from cabaccess.features.primary import iou
from cabaccess.features.validate_contact import load_frames
from cabaccess.paths import DATA, RESULTS, WORK

OUT = RESULTS / "additional" / "perception" / "validation.json"
SEED = 20261025
POSE = WORK / "models" / "perception_selection" / "pose" / "vitpose-plus-base"
SEG = {"yolo11s-seg": ("lr2", WORK / "models" / "perception_selection" / "segmentation" / "yolo11s-seg"), "yolo26m-seg": ("lr1", WORK / "models" / "perception_selection" / "segmentation" / "yolo26m-seg")}
FOLD_DIR = lambda k, lr: (f"sweep_f0_{lr}" if k == 0 else f"cv_f{k}_{lr}")


def coco_images():
    s = json.loads((DATA / "processed" / "exports" / "coco" / "seg_all.json").read_text())
    return {im["id"]: im for im in s["images"]}


def chest_dir(kp: np.ndarray, kp_min: float):
    """Unit chest normal from the shoulder line (hip line fallback), as Eq. (3); kp [17, 3]. None if not measurable."""
    for a, b in ((L_SH, R_SH), (L_HIP, R_HIP)):
        if kp[a, 2] >= kp_min and kp[b, 2] >= kp_min:
            w = kp[b, :2] - kp[a, :2]; n = np.linalg.norm(w)
            if n > 1e-6:
                return np.array([w[1], -w[0]]) / n
    return None


def ref_from(dirs_in, dirs_out, pooled):
    if len(dirs_in) >= 3 and len(dirs_out) >= 3:
        v = np.mean(dirs_in, 0) - np.mean(dirs_out, 0)
    elif pooled is not None:
        return pooled
    else:
        return None
    return v / np.linalg.norm(v)


def kappa_block(y, p):
    y, p = np.asarray(y, int), np.asarray(p, int)
    k = cohen_kappa_score(y, p) if len(set(y)) > 1 or len(set(p)) > 1 else float("nan")
    return {"n": int(len(y)), "agreement": float((y == p).mean()) if len(y) else float("nan"), "kappa": float(k), "confusion_rows_ref_cols_est": confusion_matrix(y, p, labels=[0, 1]).tolist()}


def main() -> None:
    kp_min = CFG["kp_min"]; tau, minf = CFG["facing"]["torso_tau"], CFG["facing"]["min_frontality"]
    ims = coco_images(); by_name = {im["image"]: im for im in ims.values()}
    d1 = load_frames()                                                                   # image, split, sequence_id, slot_idx, camera, labels, GT primary bbox
    pose = json.loads((DATA / "processed" / "exports" / "coco" / "pose_all.json").read_text())
    pname = {im["id"]: im["image"] for im in pose["images"]}
    gt = pd.DataFrame(pose["annotations"]); gt["image"] = gt["image_id"].map(pname)
    gt = gt.sort_values("num_keypoints", ascending=False).drop_duplicates("image").set_index("image")
    lab = pd.read_parquet(DATA / "interim" / "d1_labels.parquet").set_index("image")
    # ---- predicted keypoints: out-of-fold (dev) and refit (test)
    preds = []
    for k in range(5):
        preds += [dict(r, src="oof") for r in json.loads((POSE / FOLD_DIR(k, "lr0.5") / "pred_val.json").read_text())]
    preds += [dict(r, src="refit_test") for r in json.loads((POSE / "refit_frefit_lr0.5" / "pred_test.json").read_text())]
    P = pd.DataFrame(preds); P["image"] = P["image_id"].map(lambda i: ims[i]["image"])
    rows = []
    for name, g in gt.iterrows():
        im = by_name.get(name)
        if im is None:
            continue
        b = g["bbox"]; gb = np.array([b[0], b[1], b[0] + b[2], b[1] + b[3]], float)
        cand = P[(P["image"] == name) & (P["src"] == ("oof" if im["split"] == "dev" else "refit_test"))]
        best, bi = None, 0.0
        for r in cand.itertuples():
            pb = np.array([r.bbox[0], r.bbox[1], r.bbox[0] + r.bbox[2], r.bbox[1] + r.bbox[3]], float); v = iou(gb, pb)
            if v > bi:
                best, bi = r, v
        gkp = np.array(g["keypoints"], float).reshape(17, 3); gkp[:, 2] = np.where(gkp[:, 2] > 0, 1.0, 0.0)
        orient = lab.at[name, "body_orientation"] if name in lab.index else None
        rows.append({"image": name, "split": im["split"], "camera": im["camera"], "session": im["group_id"], "fold": im.get("fold"), "orientation": orient if orient in ("inward", "outward") else None,
                     "gt_kp": gkp, "gt_box": gb, "pred_kp": None if best is None or bi < 0.3 else np.array(best.keypoints, float).reshape(17, 3), "iou": bi})
    R = pd.DataFrame(rows)
    R = R[R["camera"].isin(["door_A", "door_B2", "mevo_A", "mevo_B", "door_B1"])]
    R["gt_dir"] = R["gt_kp"].map(lambda k: chest_dir(k, 0.5))

    def est_facing(kp, box, ref):
        torso, _ = F.torso_length(kp[None], box[None], kp_min)
        f = F.facing_features(kp[None], torso, ref, CFG)
        return bool(f["facing_readable"][0]), bool(f["facing_out"][0])

    lab_rows = R[R["orientation"].notna()].copy()
    pooled_all = ref_from([d for d, o in zip(lab_rows["gt_dir"], lab_rows["orientation"]) if d is not None and o == "inward"],
                          [d for d, o in zip(lab_rows["gt_dir"], lab_rows["orientation"]) if d is not None and o == "outward"], None)
    out = {"A1_agreement": {}, "A2_swaps": {}, "A3_annotation_count": {}}
    # ---- A1: leave-one-session-out reference within each camera (dev); test frames use all dev frames of the camera
    recs = []
    for r in lab_rows.itertuples():
        dev_cam = lab_rows[(lab_rows["camera"] == r.camera) & (lab_rows["split"] == "dev")]
        train = dev_cam[dev_cam["session"] != r.session] if r.split == "dev" else dev_cam
        dev_all = lab_rows[(lab_rows["split"] == "dev") & ~((lab_rows["split"] == "dev") & (lab_rows["session"] == r.session) & (r.split == "dev"))]
        pooled = ref_from([d for d, o in zip(dev_all["gt_dir"], dev_all["orientation"]) if d is not None and o == "inward"], [d for d, o in zip(dev_all["gt_dir"], dev_all["orientation"]) if d is not None and o == "outward"], None)
        ref = ref_from([d for d, o in zip(train["gt_dir"], train["orientation"]) if d is not None and o == "inward"], [d for d, o in zip(train["gt_dir"], train["orientation"]) if d is not None and o == "outward"], pooled)
        rec = {"image": r.image, "split": r.split, "camera": r.camera, "session": r.session, "ref_y": int(r.orientation == "outward")}
        if r.pred_kp is None or ref is None:
            rec.update({"matched": False}); recs.append(rec); continue
        readable, away = est_facing(r.pred_kp, r.gt_box, ref)
        rec.update({"matched": True, "readable": readable, "est_y": int(away)}); recs.append(rec)
    E = pd.DataFrame(recs)
    for scope, sub in [("all", E)] + [(c, g) for c, g in E.groupby("camera")]:
        for split in ("dev", "test"):
            s = sub[sub["split"] == split]
            if s.empty:
                continue
            m = s[s["matched"] == True]                                                       # noqa: E712
            rd = m[m["readable"] == True]                                                     # noqa: E712
            out["A1_agreement"][f"{scope}/{split}"] = {"frames": int(len(s)), "matched": int(len(m)), "unreadable_share": float(1 - len(rd) / len(m)) if len(m) else float("nan"),
                                                       **(kappa_block(rd["ref_y"], rd["est_y"]) if len(rd) else {})}
    # ---- A2: left-right swaps of predicted vs annotated shoulders and hips
    def swapped(pk, gk, a, b):
        if pk is None or min(gk[a, 2], gk[b, 2]) <= 0 or min(pk[a, 2], pk[b, 2]) < kp_min:
            return None
        da, db = np.linalg.norm(pk[a, :2] - gk[a, :2]), np.linalg.norm(pk[a, :2] - gk[b, :2])
        ea, eb = np.linalg.norm(pk[b, :2] - gk[b, :2]), np.linalg.norm(pk[b, :2] - gk[a, :2])
        return bool(db < da and eb < ea)
    sw = []
    for r in lab_rows.itertuples():
        sw.append({"camera": r.camera, "view": "back (facing away)" if r.orientation == "outward" else "front (facing the machine)",
                   "shoulders": swapped(r.pred_kp, r.gt_kp, L_SH, R_SH), "hips": swapped(r.pred_kp, r.gt_kp, L_HIP, R_HIP)})
    S_ = pd.DataFrame(sw)
    for (cam, view), g in list(S_.groupby(["camera", "view"])) + [(("all", v), g) for v, g in S_.groupby("view")]:
        out["A2_swaps"][f"{cam}/{view}"] = {k: {"n": int(g[k].notna().sum()), "swap_rate": float(g[k].dropna().mean()) if g[k].notna().any() else float("nan")} for k in ("shoulders", "hips")}
    # ---- A3: annotation count (dev frames of each camera; agreement on the frames not used for r_c)
    rng = np.random.default_rng(SEED)
    devl = E.merge(lab_rows[["image", "gt_dir", "orientation", "pred_kp", "gt_box"]], on="image")
    for cam, g in devl[devl["split"] == "dev"].groupby("camera"):
        ins = [i for i, (d, o) in enumerate(zip(g["gt_dir"], g["orientation"])) if d is not None and o == "inward"]
        outs = [i for i, (d, o) in enumerate(zip(g["gt_dir"], g["orientation"])) if d is not None and o == "outward"]
        res = {}
        for k in (5, 10, 20, "all"):
            ag = []
            for draw in range(50 if k != "all" else 1):
                if k == "all":
                    pick_i, pick_o = ins, outs
                else:
                    ki = min(len(ins), k // 2 + k % 2); ko = min(len(outs), k - ki)
                    pick_i = list(rng.choice(ins, ki, replace=False)) if ki else []; pick_o = list(rng.choice(outs, ko, replace=False)) if ko else []
                ref = ref_from([g["gt_dir"].iloc[i] for i in pick_i], [g["gt_dir"].iloc[i] for i in pick_o], pooled_all)
                used = set(pick_i) | set(pick_o)
                test_idx = [i for i in range(len(g)) if (i not in used or k == "all") and g["pred_kp"].iloc[i] is not None]
                ys, es = [], []
                for i in test_idx:
                    rd, aw = est_facing(g["pred_kp"].iloc[i], g["gt_box"].iloc[i], ref)
                    if rd:
                        ys.append(int(g["orientation"].iloc[i] == "outward")); es.append(int(aw))
                if ys:
                    ag.append(float(np.mean(np.array(ys) == np.array(es))))
            res[str(k)] = {"mean_agreement": float(np.mean(ag)) if ag else float("nan"), "lo": float(np.quantile(ag, 0.025)) if ag else float("nan"), "hi": float(np.quantile(ag, 0.975)) if ag else float("nan"),
                           "draws": len(ag), "inward_available": len(ins), "outward_available": len(outs), "note": "k = all evaluates in-sample (reference and test frames overlap)" if k == "all" else ""}
        out["A3_annotation_count"][cam] = res
    # ---- B1 audit and B2 contact by segmenter (out-of-fold per-frame masks)
    out["B1_audit"] = {"keypoints": "frozen ViTPose++-B refitted on all 283 development frames, run on the exact frames (in-sample for development frames; see the note of cabaccess.features.validate_contact)",
                       "masks": "sequence consensus masks of the frozen YOLO11-s refitted on all 283 development frames (majority vote over every 10th slot of the sequence; cabaccess.features.geometry), i.e. partly in-sample"}
    cv = pd.read_csv(RESULTS / "reports" / "phase3" / "contact_validation_frames.csv").set_index("image")
    hf, ff = CFG["contact"]["hand_frac"], CFG["contact"]["foot_frac"]
    persons = pd.read_parquet(DATA / "derived" / "perception" / "d1_fill" / "persons.parquet")
    d1["gt_count"] = pd.to_numeric(d1["contact_points_count"], errors="coerce")
    seg_preds, seg_test = {}, {}
    for cand, (lr, root) in SEG.items():
        pr = []
        for k in range(5):
            pr += json.loads((root / FOLD_DIR(k, lr) / "pred_val.json").read_text())
            seg_test[(cand, k)] = pd.DataFrame(json.loads((root / FOLD_DIR(k, lr) / "pred_test.json").read_text()))
        seg_preds[cand] = pd.DataFrame(pr)
    cats = {1: "stairs", 2: "left_railing", 3: "right_railing"}
    rowsB = []
    for r in d1.itertuples():
        if not np.isfinite(r.gt_count) or r.image not in cv.index or not bool(cv.at[r.image, "matched"]):
            continue
        g = persons[(persons["sequence_id"] == r.sequence_id) & (persons["slot_idx"] == r.slot_idx)]
        gb = np.array([r.bbox[0], r.bbox[1], r.bbox[0] + r.bbox[2], r.bbox[1] + r.bbox[3]], float)
        j = int(np.argmax([iou(gb, np.array([p.x0, p.y0, p.x1, p.y1])) for p in g.itertuples()])); p = g.iloc[j]
        kp = np.array([[[p[f"kx{q}"], p[f"ky{q}"], p[f"kc{q}"]] for q in range(17)]], float); box = np.array([[p.x0, p.y0, p.x1, p.y1]], float)
        torso, _ = F.torso_length(kp, box, kp_min); height = np.maximum(box[:, 3] - box[:, 1], 1.0)
        geom = seq_geometry(r.sequence_id, r.camera)
        im = by_name[r.image]; rec = {"image": r.image, "split": r.split, "camera": r.camera, "session": im["group_id"], "gt_ge3": int(r.gt_count >= 3), "paper_ge3": int(cv.at[r.image, f"count@{hf}/{ff}"] >= 3)}
        sources = [(cand, df, cand) for cand, df in seg_preds.items()] if r.split == "dev" else [(cand, seg_test[(cand, k)], f"{cand}@fold{k}") for cand in SEG for k in range(5)]
        for cand, df, col in sources:
            sub = df[(df["image_id"] == im["id"]) & (df["score"] >= 0.25)]
            H, W = im["height"], im["width"]; masks = {"stairs": np.zeros((H, W), bool), "rails": np.zeros((H, W), bool)}
            for s in sub.itertuples():
                m = mask_util.decode(s.segmentation).astype(bool)
                masks["stairs" if cats[s.category_id] == "stairs" else "rails"] |= m
            dist = {c: (cv2.distanceTransform((~m_).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32) if m_.any() else np.full((H, W), np.inf, np.float32)) for c, m_ in masks.items()}

            def dfun(c):
                def f(q):
                    q = np.asarray(q, float).reshape(-1, 2); o = np.full(len(q), np.inf); ok = np.isfinite(q).all(1)
                    x = np.clip(q[ok, 0].round().astype(int), 0, W - 1); y = np.clip(q[ok, 1].round().astype(int), 0, H - 1); o[ok] = dist[c][y, x]; return o
                return f
            cfg = copy.deepcopy(CFG)
            c = F.contact_features(kp, torso, height, dfun("rails"), dfun("stairs"), lambda q: in_poly(geom.ground_poly, q), cfg, float(CFG["fps"]), footprint=geom.footprint)
            rec[f"{col}_ge3"] = int(c["contact_count"][0] >= 3)
        rowsB.append(rec)
    BB = pd.DataFrame(rowsB); T_ = BB[BB["split"] == "test"]; B = BB[BB["split"] == "dev"]
    out["B2_contact_test"] = {"n_frames": int(len(T_)), "paper_pipeline": kappa_block(T_["gt_ge3"], T_["paper_ge3"]),
                              **{cand: {"per_fold_model": [kappa_block(T_["gt_ge3"], T_[f"{cand}@fold{k}_ge3"]) for k in range(5)]} for cand in SEG}}
    for cand in SEG:
        pf = out["B2_contact_test"][cand]["per_fold_model"]
        out["B2_contact_test"][cand]["mean_agreement"] = float(np.mean([x["agreement"] for x in pf])); out["B2_contact_test"][cand]["mean_kappa"] = float(np.nanmean([x["kappa"] for x in pf]))
    out["B2_contact"] = {"n_frames": int(len(B)), "thresholds": {"hand_frac": hf, "foot_frac": ff}, "mask_score_min": 0.25}
    for scope, sub in [("all", B)] + [(c, g) for c, g in B.groupby("camera")]:
        out["B2_contact"][scope] = {"paper_pipeline": kappa_block(sub["gt_ge3"], sub["paper_ge3"]), "yolo11s_oof": kappa_block(sub["gt_ge3"], sub["yolo11s-seg_ge3"]), "yolo26m_oof": kappa_block(sub["gt_ge3"], sub["yolo26m-seg_ge3"])}
    rng = np.random.default_rng(SEED); sess = B["session"].unique(); diffs = []
    for _ in range(2000):
        bs = pd.concat([B[B["session"] == s] for s in rng.choice(sess, len(sess))])
        ka = kappa_block(bs["gt_ge3"], bs["yolo11s-seg_ge3"])["kappa"]; kb = kappa_block(bs["gt_ge3"], bs["yolo26m-seg_ge3"])["kappa"]
        if np.isfinite(ka) and np.isfinite(kb):
            diffs.append(kb - ka)
    d0 = out["B2_contact"]["all"]["yolo26m_oof"]["kappa"] - out["B2_contact"]["all"]["yolo11s_oof"]["kappa"]
    out["B2_contact"]["kappa_diff_yolo26m_minus_yolo11s"] = {"diff": float(d0), "lo": float(np.quantile(diffs, 0.025)), "hi": float(np.quantile(diffs, 0.975)), "B": len(diffs), "sessions": int(len(sess))}
    lo = out["B2_contact"]["kappa_diff_yolo26m_minus_yolo11s"]["lo"]
    out["B2_contact"]["interpretation_rule"] = "segmenter-dependent" if lo > 0 else "with the evaluated segmenters"
    out["note"] = "definitions fixed before running; test-folder frames scored with each of the five fold models (mean reported) and with the paper pipeline"
    OUT.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "A3_annotation_count"}, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
