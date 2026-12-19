"""Contact-state accuracy against the hand-marked contacts of the perception training frames (the only per-frame hand
counts), and facing against their ``body_orientation``.

The perception training frames (320, 319 traceable to a slot) carries per image: ``contact_points_count`` (0–4), ``hands_engaged``
(0–2) and ``body_orientation`` (inward / outward) for the primary person. Their slots were filled by running the frozen
perception on the exact frames (``d1_fill``), so the comparison is frame-exact. The detected person is matched
to the annotated primary person (the GT person with the most keypoints) by box IoU ≥ 0.3. Thresholds ``hand_frac`` ×
``foot_frac`` are chosen on the 283 development frames and reported on the 37 test frames (never used to choose), and
``--apply`` writes the chosen pair into ``configs/features.yaml``. The stationarity check is inactive on single frames.
Run: ``python -m cabaccess.features.validate_contact [--apply]``
"""

from __future__ import annotations

import argparse
import copy
import json
import time

import numpy as np
import pandas as pd

from cabaccess.features import frame as F
from cabaccess.features.geometry import CFG, in_poly, seq_geometry
from cabaccess.features.primary import iou
from cabaccess.paths import CONFIGS, DATA, RESULTS

CACHE = DATA / "derived" / "perception"
OUT = RESULTS / "reports" / "phase3"
GRID_H = (0.4, 0.6, 0.8, 1.0, 1.2, 1.5)
GRID_F = (0.25, 0.4, 0.6, 0.8, 1.0, 1.2)


def load_frames() -> pd.DataFrame:
    ft = pd.read_parquet(DATA / "interim" / "frame_trace.parquet")
    d1 = ft[(ft["dataset"] == "D1") & ft["slot_idx"].notna()][["image", "split", "sequence_id", "slot_idx", "camera"]].copy()
    d1["slot_idx"] = d1["slot_idx"].astype(int)
    lab = pd.read_parquet(DATA / "interim" / "d1_labels.parquet")[["image", "contact_points_count", "hands_engaged", "body_orientation", "action_state"]]
    d1 = d1.merge(lab, on="image", how="left")
    pose = json.loads((DATA / "processed" / "exports" / "coco" / "pose_all.json").read_text())
    name = {im["id"]: im["image"] for im in pose["images"]}
    ann = pd.DataFrame(pose["annotations"])
    ann["image"] = ann["image_id"].map(name)
    prim = ann.sort_values("num_keypoints", ascending=False).drop_duplicates("image")
    d1 = d1.merge(prim[["image", "bbox", "num_keypoints"]], on="image", how="left")
    return d1


def to_int(v) -> float:
    try:
        return float(int(str(v)))
    except (ValueError, TypeError):
        return np.nan


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    d1 = load_frames()
    persons = pd.read_parquet(CACHE / "d1_fill" / "persons.parquet")
    rows = []
    for r in d1.itertuples():
        g = persons[(persons["sequence_id"] == r.sequence_id) & (persons["slot_idx"] == r.slot_idx)]
        gt_box = r.bbox if isinstance(r.bbox, (list, np.ndarray)) else None
        if g.empty or gt_box is None:
            rows.append({"image": r.image, "split": r.split, "camera": r.camera, "matched": False, "reason": "no detection" if g.empty else "no GT person box"}); continue
        gb = np.array([gt_box[0], gt_box[1], gt_box[0] + gt_box[2], gt_box[1] + gt_box[3]], float)
        ious = [iou(gb, np.array([p.x0, p.y0, p.x1, p.y1])) for p in g.itertuples()]
        j = int(np.argmax(ious))
        if ious[j] < 0.3:
            rows.append({"image": r.image, "split": r.split, "camera": r.camera, "matched": False, "reason": f"best IoU {ious[j]:.2f} < 0.3"}); continue
        p = g.iloc[j]
        geom = seq_geometry(r.sequence_id, r.camera)
        kp = np.array([[[p[f"kx{k}"], p[f"ky{k}"], p[f"kc{k}"]] for k in range(17)]], float)
        box = np.array([[p.x0, p.y0, p.x1, p.y1]], float)
        torso, _ = F.torso_length(kp, box, CFG["kp_min"])
        height = np.maximum(box[:, 3] - box[:, 1], 1.0)
        facing = F.facing_features(kp, torso, geom.ref, CFG)
        base = {"image": r.image, "split": r.split, "camera": r.camera, "matched": True, "iou": ious[j], "gt_count": to_int(r.contact_points_count), "gt_hands": to_int(r.hands_engaged),
                "gt_orientation": r.body_orientation if r.body_orientation in ("inward", "outward") else None, "chest_cos": float(facing["chest_cos"][0]),
                "facing_readable": bool(facing["facing_readable"][0]), "facing_out": bool(facing["facing_out"][0]), "masks_reliable": geom.masks_reliable}
        for hf in GRID_H:
            for ff in GRID_F:
                cfg = copy.deepcopy(CFG); cfg["contact"]["hand_frac"], cfg["contact"]["foot_frac"] = hf, ff
                c = F.contact_features(kp, torso, height, lambda q: geom.dist_to("rails", q), lambda q: geom.dist_to("stairs", q), lambda q: in_poly(geom.ground_poly, q), cfg, float(CFG["fps"]), footprint=geom.footprint)
                base[f"count@{hf}/{ff}"] = float(c["contact_count"][0]); base[f"upper@{hf}/{ff}"] = float(c["contact_upper"][0]); base[f"hands@{hf}/{ff}"] = float(c["hands_count"][0])
        rows.append(base)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "contact_validation_frames.csv", index=False)
    m = df[df["matched"] & df["gt_count"].notna()]

    def metrics(sub: pd.DataFrame, hf: float, ff: float) -> dict:
        c, u, h = sub[f"count@{hf}/{ff}"], sub[f"upper@{hf}/{ff}"], sub[f"hands@{hf}/{ff}"]
        g = sub["gt_count"]
        hs = sub[sub["gt_hands"].notna()]
        return {"n": int(len(sub)), "exact": float((c == g).mean()), "mae": float((c - g).abs().mean()), "ge3_agreement": float(((c >= 3) == (g >= 3)).mean()),
                "ge3_agreement_upper": float(((u >= 3) == (g >= 3)).mean()), "within1": float(((c - g).abs() <= 1).mean()),
                "hands_exact": float((hs[f"hands@{hf}/{ff}"] == hs["gt_hands"]).mean()) if len(hs) else np.nan,
                "pred_mean": float(c.mean()), "gt_mean": float(g.mean())}
    grid = []
    for hf in GRID_H:
        for ff in GRID_F:
            dev, test = metrics(m[m["split"] == "dev"], hf, ff), metrics(m[m["split"] == "test"], hf, ff)
            grid.append({"hand_frac": hf, "foot_frac": ff, **{f"dev_{k}": v for k, v in dev.items()}, **{f"test_{k}": v for k, v in test.items()}})
    grid = pd.DataFrame(grid)
    grid["dev_objective"] = (grid["dev_ge3_agreement"] + grid["dev_exact"]) / 2
    grid = grid.sort_values(["dev_objective", "hand_frac", "foot_frac"], ascending=[False, True, True]).reset_index(drop=True)
    grid.to_csv(OUT / "contact_grid.csv", index=False)
    best = grid.iloc[0]
    hf, ff = float(best["hand_frac"]), float(best["foot_frac"])
    per_cam = {cam: metrics(g, hf, ff) for cam, g in m[m["split"] == "dev"].groupby("camera")}
    fac = df[df["matched"] & df["gt_orientation"].notna() & df["facing_readable"]]
    fac_dev = fac[fac["split"] == "dev"]
    sign_ok = ((fac["chest_cos"] > 0) == (fac["gt_orientation"] == "inward"))
    facing_res = {"n_readable": int(len(fac)), "n_with_orientation": int(df["gt_orientation"].notna().sum()), "sign_agreement": float(sign_ok.mean()) if len(fac) else np.nan,
                  "sign_agreement_dev": float(((fac_dev["chest_cos"] > 0) == (fac_dev["gt_orientation"] == "inward")).mean()) if len(fac_dev) else np.nan,
                  "facing_out_recall_on_outward": float(fac[fac["gt_orientation"] == "outward"]["facing_out"].mean()) if (fac["gt_orientation"] == "outward").any() else np.nan,
                  "facing_out_false_alarm_on_inward": float(fac[fac["gt_orientation"] == "inward"]["facing_out"].mean()) if (fac["gt_orientation"] == "inward").any() else np.nan,
                  "per_camera_sign_agreement": {cam: float(((g["chest_cos"] > 0) == (g["gt_orientation"] == "inward")).mean()) for cam, g in fac.groupby("camera")}}
    res = {"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "seconds": round(time.time() - t0, 1), "n_frames": int(len(df)), "n_matched": int(df["matched"].sum()),
           "unmatched_reasons": df[~df["matched"]]["reason"].value_counts().to_dict(), "n_with_gt_count": int(len(m)), "n_dev": int((m["split"] == "dev").sum()), "n_test": int((m["split"] == "test").sum()),
           "chosen": {"hand_frac": hf, "foot_frac": ff, "dev": metrics(m[m["split"] == "dev"], hf, ff), "test": metrics(m[m["split"] == "test"], hf, ff), "per_camera_dev": per_cam},
           "v2_thresholds_0.6_0.4": {"dev": metrics(m[m["split"] == "dev"], 0.6, 0.4), "test": metrics(m[m["split"] == "test"], 0.6, 0.4)},
           "v4_thresholds_1.0_1.0": {"dev": metrics(m[m["split"] == "dev"], 1.0, 1.0), "test": metrics(m[m["split"] == "test"], 1.0, 1.0)},
           "gt_count_distribution": m["gt_count"].value_counts().sort_index().to_dict(), "facing": facing_res,
           "note": "The perception training frames trained the frozen perception (in-sample keypoints), so these agreements are optimistic for perception; the stationarity check is inactive on single frames; the clip labelling stage measured 0.73 (dev) / 0.78 (test) for the ≥ 3 decision and 0.39 exact with the same proxy."}
    (OUT / "contact_validation.json").write_text(json.dumps(res, indent=1, default=float))
    L = ["# Contact-state and facing accuracy against the hand marks of the perception training frames", "",
         f"Generated {res['at']} by `cabaccess.features.validate_contact`. {res['n_frames']} perception training frames with a slot; {res['n_matched']} matched to the annotated primary person (IoU ≥ 0.3); unmatched: {res['unmatched_reasons']}. "
         f"{res['n_with_gt_count']} frames carry a contact count ({res['n_dev']} dev / {res['n_test']} test). GT count distribution: {res['gt_count_distribution']}.", "",
         "## Threshold choice (dev frames; objective = mean of ≥ 3 / < 3 agreement and exact agreement)", "",
         "| hand_frac | foot_frac | dev exact | dev MAE | dev ≥3 agreement | dev ≥3 agreement (upper bound) | dev hands exact | test exact | test ≥3 agreement | test hands exact |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for _, r in grid.head(8).iterrows():
        L.append(f"| {r['hand_frac']} | {r['foot_frac']} | {r['dev_exact']:.3f} | {r['dev_mae']:.2f} | {r['dev_ge3_agreement']:.3f} | {r['dev_ge3_agreement_upper']:.3f} | {r['dev_hands_exact']:.3f} | {r['test_exact']:.3f} | {r['test_ge3_agreement']:.3f} | {r['test_hands_exact']:.3f} |")
    for name, key in (("rule-engine thresholds (0.6 / 0.4)", "v2_thresholds_0.6_0.4"), ("recalibrated thresholds (1.0 / 1.0)", "v4_thresholds_1.0_1.0")):
        d, t = res[key]["dev"], res[key]["test"]
        L.append(f"| {name} | | {d['exact']:.3f} | {d['mae']:.2f} | {d['ge3_agreement']:.3f} | {d['ge3_agreement_upper']:.3f} | {d['hands_exact']:.3f} | {t['exact']:.3f} | {t['ge3_agreement']:.3f} | {t['hands_exact']:.3f} |")
    L += ["", f"**Chosen: hand_frac {hf}, foot_frac {ff}** (dev ≥ 3 agreement {res['chosen']['dev']['ge3_agreement']:.3f}, exact {res['chosen']['dev']['exact']:.3f}; test ≥ 3 agreement {res['chosen']['test']['ge3_agreement']:.3f}, exact {res['chosen']['test']['exact']:.3f}).", "",
          "Per camera (dev, chosen thresholds): " + "; ".join(f"{c}: n {v['n']}, ≥3 agreement {v['ge3_agreement']:.2f}, exact {v['exact']:.2f}" for c, v in per_cam.items()) + ".", "",
          "## Facing (chest direction vs `body_orientation`)", "",
          f"- {facing_res['n_readable']} frames with a readable chest direction and an inward/outward mark (of {facing_res['n_with_orientation']} marked): sign agreement {facing_res['sign_agreement']:.3f} (dev {facing_res['sign_agreement_dev']:.3f}); "
          f"facing-out flag recall on outward frames {facing_res['facing_out_recall_on_outward']:.3f}, false-alarm rate on inward frames {facing_res['facing_out_false_alarm_on_inward']:.3f}; per camera {facing_res['per_camera_sign_agreement']}.", "",
          f"Caveat: {res['note']}"]
    (OUT / "contact_validation.md").write_text("\n".join(L) + "\n")
    if a.apply:
        cfgp = CONFIGS / "features.yaml"
        txt = cfgp.read_text()
        import re
        txt = re.sub(r"hand_frac: [0-9.]+", f"hand_frac: {hf}", txt); txt = re.sub(r"foot_frac: [0-9.]+", f"foot_frac: {ff}", txt)
        cfgp.write_text(txt)
    print(json.dumps({k: res[k] for k in ("n_frames", "n_matched", "unmatched_reasons", "chosen", "v2_thresholds_0.6_0.4", "v4_thresholds_1.0_1.0", "facing", "seconds")}, indent=1, default=float)[:4000])


if __name__ == "__main__":
    main()
