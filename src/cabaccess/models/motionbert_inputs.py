"""Inputs for the MotionBERT pilots (pretrained motion encoder; 3D lifting): per unit, the selected person's COCO-17
keypoints from the perception cache converted to MotionBERT's H36M-17 order and normalised with MotionBERT's
``crop_scale`` (the clip's motion bounding box → [−1, 1]; confidence kept as the third channel), ``[T, 17, 3]``.
Frames without the person are zeros (confidence 0), as MotionBERT treats missing detections.
Output: ``data/derived/features/mb_inputs.npz`` (uid → array). Run: ``python -m cabaccess.models.motionbert_inputs``
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from cabaccess.paths import DATA

CACHE = DATA / "derived" / "perception"
FEAT = DATA / "derived" / "features"
NOSE, L_EYE, R_EYE, L_EAR, R_EAR, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = range(17)


def coco2h36m(x: np.ndarray) -> np.ndarray:
    """[T, 17, 3] COCO → [T, 17, 3] H36M (MotionBERT order): 0 hip centre, 1–3 right leg, 4–6 left leg, 7 spine,
    8 neck (shoulder centre), 9 nose, 10 head (ear centre), 11–13 left arm, 14–16 right arm. Confidence of a derived
    joint = min of its parents."""
    T = x.shape[0]; y = np.zeros((T, 17, 3), np.float32)
    def mid(a, b):
        m = (x[:, a] + x[:, b]) / 2; m[:, 2] = np.minimum(x[:, a, 2], x[:, b, 2]); return m
    y[:, 0] = mid(L_HIP, R_HIP); y[:, 1] = x[:, R_HIP]; y[:, 2] = x[:, R_KN]; y[:, 3] = x[:, R_AN]; y[:, 4] = x[:, L_HIP]; y[:, 5] = x[:, L_KN]; y[:, 6] = x[:, L_AN]
    y[:, 8] = mid(L_SH, R_SH); y[:, 7] = (y[:, 0] + y[:, 8]) / 2; y[:, 7, 2] = np.minimum(y[:, 0, 2], y[:, 8, 2]); y[:, 9] = x[:, NOSE]; y[:, 10] = mid(L_EAR, R_EAR)
    y[:, 11] = x[:, L_SH]; y[:, 12] = x[:, L_EL]; y[:, 13] = x[:, L_WR]; y[:, 14] = x[:, R_SH]; y[:, 15] = x[:, R_EL]; y[:, 16] = x[:, R_WR]
    y[y[:, :, 2] <= 0] = 0.0
    return y


def crop_scale(motion: np.ndarray) -> np.ndarray:
    """MotionBERT ``crop_scale`` with scale_range [1, 1]: normalise the valid coordinates' bounding square to [−1, 1]."""
    res = motion.copy()
    valid = motion[motion[..., 2] != 0][:, :2]
    if len(valid) < 4:
        return np.zeros_like(motion)
    xmin, xmax, ymin, ymax = valid[:, 0].min(), valid[:, 0].max(), valid[:, 1].min(), valid[:, 1].max()
    scale = max(xmax - xmin, ymax - ymin)
    if scale == 0:
        return np.zeros_like(motion)
    xs, ys = (xmin + xmax - scale) / 2, (ymin + ymax - scale) / 2
    res[..., :2] = (motion[..., :2] - [xs, ys]) / scale
    res[..., :2] = (res[..., :2] - 0.5) * 2
    res[motion[..., 2] == 0] = 0.0
    return np.clip(res, -1, 1)


def main() -> None:
    t0 = time.time()
    sel = pd.read_parquet(FEAT / "primary_selection.parquet")
    lab = pd.read_parquet(DATA / "consolidated" / "labels.parquet")
    lab = lab[lab["unit"].isin(["clip", "episode"])][["uid", "sequence_id", "start_slot", "end_slot"]]
    out = {}
    kx = [f"kx{j}" for j in range(17)]; ky = [f"ky{j}" for j in range(17)]; kc = [f"kc{j}" for j in range(17)]
    for sid, g in lab.groupby("sequence_id"):
        per = pd.read_parquet(CACHE / "persons" / f"{sid}.parquet")
        fill = CACHE / "d1_fill" / "persons.parquet"
        if fill.exists():
            fp = pd.read_parquet(fill); fp = fp[fp["sequence_id"] == sid].drop_duplicates(["slot_idx", "person_idx"])
            if len(fp):
                per = pd.concat([per, fp[per.columns.intersection(fp.columns)]], ignore_index=True)
        per = per.set_index(["slot_idx", "person_idx"])
        for u in g.itertuples():
            s = sel[sel["uid"] == u.uid]
            slots = np.arange(int(u.start_slot), int(u.end_slot) + 1)
            arr = np.zeros((len(slots), 17, 3), np.float32)
            pos = {sl: i for i, sl in enumerate(slots)}
            for r in s.itertuples():
                key = (int(r.slot_idx), int(r.person_idx))
                if key in per.index and r.slot_idx in pos:
                    row = per.loc[key]
                    row = row.iloc[0] if isinstance(row, pd.DataFrame) else row
                    arr[pos[r.slot_idx], :, 0] = row[kx].to_numpy(float); arr[pos[r.slot_idx], :, 1] = row[ky].to_numpy(float); arr[pos[r.slot_idx], :, 2] = np.nan_to_num(row[kc].to_numpy(float))
            arr[arr[:, :, 2] < 0.3] = 0.0
            out[u.uid] = crop_scale(coco2h36m(arr))
    np.savez_compressed(FEAT / "mb_inputs.npz", **out)
    print(f"wrote {len(out)} units to mb_inputs.npz in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
