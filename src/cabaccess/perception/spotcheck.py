"""(a) Spot-check that the copied weights, run in this study's environment, reproduce the raw-pass cache on
the 742 frames of the earlier frame-level dataset (persons matched by box IoU; keypoint deviation in box heights; mask IoU per class; door score);
(b) ``--fill-d1``: run the copied weights on the 319 perception training frames whose slots the raw pass skipped (status ``d1``)
and add them to the cache under ``d1_fill/`` with ``source = v5_pipeline_d1frame`` (no tracker ids; these frames
trained the perception models, so they stay flagged).
Run: ``python -m cabaccess.perception.spotcheck [--fill-d1] [--limit N]``
"""

from __future__ import annotations

import argparse
import json
import time

import cv2
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pycocotools import mask as mask_utils

from cabaccess.paths import DATA, RESULTS, WORK

MP = WORK / "models" / "perception"
CACHE = DATA / "derived" / "perception"
OUT = RESULTS / "reports" / "phase2"
D2_DIR = DATA / "raw" / "dataset2"
D1_DIRS = (DATA / "raw" / "dataset1" / "trainData", DATA / "raw" / "dataset1" / "testData")


def pipeline():
    from cabaccess.perception.pipeline import PerceptionPipeline
    return PerceptionPipeline(seg_weights=str(MP / "yolo11s-seg" / "refit" / "last.pt"), pose_weights=str(MP / "vitpose-plus-base" / "refit"),
                              det_weights=str(MP / "yolo11m-person" / "yolo11m.pt"), door_weights=str(MP / "door_classifier_frame" / "foldrefit.pt"))


def iou(a, b) -> float:
    ix0, iy0, ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def class_mask(entries, cls: str, h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), bool)
    for e in entries:
        if e["cls"] == cls:
            m |= mask_utils.decode({"size": [e["h"], e["w"]], "counts": e["counts"]}).astype(bool)
    return m


def spotcheck(pipe, limit: int | None) -> dict:
    ft = pd.read_parquet(DATA / "interim" / "frame_trace.parquet")
    d2 = ft[(ft["dataset"] == "D2") & ft["slot_idx"].notna()].copy()
    d2["slot_idx"] = d2["slot_idx"].astype(int)
    if limit:
        d2 = d2.sample(n=min(limit, len(d2)), random_state=20261013)
    rows = []
    for sid, g in d2.groupby("sequence_id"):
        per = pd.read_parquet(CACHE / "persons" / f"{sid}.parquet")
        msk = pd.read_parquet(CACHE / "masks" / f"{sid}.parquet")
        slt = pd.read_parquet(CACHE / "slots" / f"{sid}.parquet").set_index("slot_idx")
        for r in g.itertuples():
            img = cv2.imread(str(D2_DIR / f"{r.image}.jpg"))
            if img is None:
                rows.append({"image": r.image, "sequence_id": sid, "slot_idx": r.slot_idx, "error": "image not found"}); continue
            out = pipe(img, frame_id=r.image, camera_id=str(r.camera))
            cp = per[per["slot_idx"] == r.slot_idx]
            cm = msk[msk["slot_idx"] == r.slot_idx]
            cache_boxes = cp[["x0", "y0", "x1", "y1"]].to_numpy(float)
            pipe_boxes = np.array([p.box.xyxy for p in out.persons], float).reshape(-1, 4)
            matched, kp_dev, conf_dev = 0, [], []
            used = set()
            for i, pb in enumerate(pipe_boxes):
                best, bj = 0.5, -1
                for j, cb in enumerate(cache_boxes):
                    if j in used:
                        continue
                    v = iou(pb, cb)
                    if v > best:
                        best, bj = v, j
                if bj >= 0:
                    used.add(bj); matched += 1
                    ck = cp.iloc[bj]
                    kc = np.array([[ck[f"kx{j}"], ck[f"ky{j}"], ck[f"kc{j}"]] for j in range(17)], float)
                    kpp = np.array(out.persons[i].keypoints.xyc, float)
                    h = max(1.0, cache_boxes[bj][3] - cache_boxes[bj][1])
                    kp_dev.append(float(np.linalg.norm(kpp[:, :2] - kc[:, :2], axis=1).mean() / h))
                    conf_dev.append(float(np.abs(kpp[:, 2] - kc[:, 2]).mean()))
            H, W = img.shape[:2]
            mious = {}
            pipe_entries = [{"cls": m.cls, "h": m.rle["size"][0], "w": m.rle["size"][1], "counts": m.rle["counts"]} for m in out.machinery]
            cache_entries = [{"cls": m.cls, "h": int(m.rle_h), "w": int(m.rle_w), "counts": m.rle_counts} for m in cm.itertuples()]
            for cls in ("stairs", "left_railing", "right_railing"):
                a, b = class_mask(pipe_entries, cls, H, W), class_mask(cache_entries, cls, H, W)
                u = (a | b).sum()
                mious[f"mask_iou_{cls}"] = float((a & b).sum() / u) if u else np.nan
            door_cache = slt.loc[r.slot_idx, "door_open_score"] if r.slot_idx in slt.index else np.nan
            rows.append({"image": r.image, "sequence_id": sid, "slot_idx": int(r.slot_idx), "camera": str(r.camera), "cache_status": slt.loc[r.slot_idx, "status"] if r.slot_idx in slt.index else None,
                         "n_persons_pipe": len(pipe_boxes), "n_persons_cache": len(cache_boxes), "n_matched": matched,
                         "kp_dev_box_heights": float(np.mean(kp_dev)) if kp_dev else np.nan, "kp_conf_absdiff": float(np.mean(conf_dev)) if conf_dev else np.nan,
                         **mious, "door_pipe": out.door_open_score, "door_cache": door_cache, "door_absdiff": abs(out.door_open_score - door_cache) if pd.notna(door_cache) and out.door_open_score is not None else np.nan})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "spotcheck_d2.csv", index=False)
    ok = df[df["cache_status"] == "ok"]
    summ = {"n_frames": int(len(df)), "n_cache_ok": int(len(ok)), "persons_pipe": int(ok["n_persons_pipe"].sum()), "persons_cache": int(ok["n_persons_cache"].sum()), "matched_iou50": int(ok["n_matched"].sum()),
            "match_rate_vs_cache": float(ok["n_matched"].sum() / max(1, ok["n_persons_cache"].sum())), "match_rate_vs_pipe": float(ok["n_matched"].sum() / max(1, ok["n_persons_pipe"].sum())),
            "kp_dev_box_heights": {"mean": float(ok["kp_dev_box_heights"].mean()), "median": float(ok["kp_dev_box_heights"].median()), "p95": float(ok["kp_dev_box_heights"].quantile(0.95))},
            "kp_conf_absdiff_mean": float(ok["kp_conf_absdiff"].mean()),
            "mask_iou_mean": {c: float(ok[f"mask_iou_{c}"].mean()) for c in ("stairs", "left_railing", "right_railing")},
            "mask_iou_frac_ge_0.9": {c: float((ok[f"mask_iou_{c}"] >= 0.9).mean()) for c in ("stairs", "left_railing", "right_railing")},
            "door_absdiff": {"mean": float(ok["door_absdiff"].mean()), "p95": float(ok["door_absdiff"].quantile(0.95))},
            "per_camera_kp_dev": ok.groupby("camera")["kp_dev_box_heights"].mean().round(4).to_dict(),
            "note": "cache boxes come from ByteTrack (Kalman-filtered) and video decoding; the pipeline here runs on the JPEGs of the earlier frame-level dataset without tracking, so small keypoint shifts are expected (the last development stage measured 0.058 box heights the same way)"}
    return summ


def fill_d1(pipe) -> dict:
    ft = pd.read_parquet(DATA / "interim" / "frame_trace.parquet")
    d1 = ft[(ft["dataset"] == "D1") & ft["slot_idx"].notna()].copy()
    d1["slot_idx"] = d1["slot_idx"].astype(int)
    persons, masks, slots = [], [], []
    for r in d1.itertuples():
        path = next((d / f"{r.image}.jpg" for d in D1_DIRS if (d / f"{r.image}.jpg").exists()), None)
        if path is None:
            slots.append({"sequence_id": r.sequence_id, "slot_idx": int(r.slot_idx), "status": "missing", "image": r.image, "error": "file not found"}); continue
        img = cv2.imread(str(path))
        out = pipe(img, frame_id=r.image, camera_id=str(r.camera))
        slots.append({"sequence_id": r.sequence_id, "slot_idx": int(r.slot_idx), "status": "d1_filled", "image": r.image, "d1_split": r.split, "n_persons": len(out.persons),
                      "door_open_score": out.door_open_score, "image_h": img.shape[0], "image_w": img.shape[1], "source": "v5_pipeline_d1frame"})
        for i, p in enumerate(out.persons):
            row = {"sequence_id": r.sequence_id, "slot_idx": int(r.slot_idx), "person_idx": i, "track_id": None, "x0": p.box.xyxy[0], "y0": p.box.xyxy[1], "x1": p.box.xyxy[2], "y1": p.box.xyxy[3],
                   "det_score": p.box.score, "grip_LH": None, "grip_RH": None, "source": "v5_pipeline_d1frame"}
            for j, (x, y, c) in enumerate(p.keypoints.xyc):
                row[f"kx{j}"], row[f"ky{j}"], row[f"kc{j}"] = x, y, c
            persons.append(row)
        for m in out.machinery:
            masks.append({"sequence_id": r.sequence_id, "slot_idx": int(r.slot_idx), "cls": m.cls, "score": m.score, "rle_h": m.rle["size"][0], "rle_w": m.rle["size"][1], "rle_counts": m.rle["counts"], "source": "v5_pipeline_d1frame"})
    d = CACHE / "d1_fill"
    d.mkdir(parents=True, exist_ok=True)
    for name, rows in (("slots", slots), ("persons", persons), ("masks", masks)):
        pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False), d / f"{name}.parquet", compression="zstd")
    return {"n_d1_frames": int(len(d1)), "n_filled": int(sum(s["status"] == "d1_filled" for s in slots)), "person_rows": len(persons), "mask_rows": len(masks)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fill-d1", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pipe = pipeline()
    res = {"at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    res["spotcheck_d2"] = spotcheck(pipe, a.limit)
    print(json.dumps(res["spotcheck_d2"], indent=1, default=float))
    if a.fill_d1:
        res["d1_fill"] = fill_d1(pipe)
        print(json.dumps(res["d1_fill"], indent=1))
    res["seconds"] = round(time.time() - t0, 1)
    (OUT / "spotcheck.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
