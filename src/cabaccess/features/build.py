"""Feature layer driver: per-frame feature arrays ``[T, D]`` (164 channels, Eqs. 1-6 plus the rule engine's outputs)
and a per-unit summary for every labelled clip and episode of ``data/consolidated/labels.parquet``, from the
perception cache, the per-sequence geometry and the rule engine's per-frame pass.

Outputs (``data/derived/features/``): ``frames.npz`` (per uid: ``X`` float32 [T, D], ``valid`` bool [T], ``slots`` int [T]),
``channels.json`` (ordered channel names with groups), ``frame_features.parquet`` (long table, one row per unit and slot),
``clip_summary.parquet``, ``primary_selection.parquet``, ``build_info.json``.
Run: ``python -m cabaccess.features.build [--workers 6] [--only-core]``
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd

from cabaccess.features import frame as F
from cabaccess.features.clip_summary import summarise
from cabaccess.features.engine_block import CHANNELS as ENG_CHANNELS
from cabaccess.features.engine_block import engine_channels, load_engine
from cabaccess.features.geometry import CFG, in_poly, seq_geometry
from cabaccess.features.primary import select_primary
from cabaccess.paths import DATA

CACHE = DATA / "derived" / "perception"
OUT = DATA / "derived" / "features"
FPS = float(CFG["fps"])
GROUPS = {
    "keypoints": [f"kp_{n}_{a}" for n in F.JOINT_NAMES for a in ("x", "y")] + [f"kpc_{n}" for n in F.JOINT_NAMES],
    "contact": [f"{l}_{k}" for l in ("LH", "RH") for k in ("dist", "speed", "contact", "hidden", "conf")] + [f"{l}_{k}" for l in ("LF", "RF") for k in ("dist", "speed", "contact", "hidden", "conf", "on_stairs", "footprint")]
               + ["contact_count", "contact_upper", "n_hidden_limbs", "hands_count", "feet_count"],
    "facing": ["chest_cos", "head_cos", "frontality", "facing_readable", "facing_out", "head_away"],
    "kinematics": ["t_hip", "t_feet", "lat_feet", "feet_from_kp", "v_axis_bh", "a_axis_bh", "v_img_bh", "a_img_bh", "descent_speed_bh", "v_known", "box_h_frac", "log_box_h", "airborne"],
    "context": ["on_structure", "on_steps", "at_door", "in_cab", "on_ground", "in_descent_band"],
    "quality": ["detected", "det_score", "kp_conf_mean", "kp_conf_min", "n_persons", "track_switch", "masks_reliable", "torso_measured"],
    "engine": ENG_CHANNELS,
}
CHANNELS = [c for g in GROUPS.values() for c in g]


def unit_arrays(persons: pd.DataFrame, assign: pd.DataFrame, slots: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """kp [T,17,3] (NaN where no person), box [T,4], det_score [T], valid [T]."""
    T = len(slots)
    kp = np.full((T, 17, 3), np.nan); box = np.full((T, 4), np.nan); det = np.zeros(T); valid = np.zeros(T, bool)
    if assign.empty:
        return kp, box, det, valid
    pos = {s: i for i, s in enumerate(slots)}
    a = assign.merge(persons, on=["slot_idx", "person_idx"], how="left")
    kx = [f"kx{j}" for j in range(17)]; ky = [f"ky{j}" for j in range(17)]; kc = [f"kc{j}" for j in range(17)]
    a = a.drop_duplicates("slot_idx")
    KX, KY, KC = a[kx].to_numpy(float), a[ky].to_numpy(float), a[kc].to_numpy(float)
    for n, r in enumerate(a.itertuples(index=False)):
        i = pos.get(int(r.slot_idx))
        if i is None or not np.isfinite(r.x0):
            continue
        kp[i, :, 0], kp[i, :, 1], kp[i, :, 2] = KX[n], KY[n], KC[n]
        box[i] = [r.x0, r.y0, r.x1, r.y1]; det[i] = r.det_score; valid[i] = True
    kp[:, :, 2] = np.where(np.isfinite(kp[:, :, 2]), kp[:, :, 2], 0.0)
    return kp, box, det, valid


def features_for_unit(geom, kp, box, det, valid, n_persons, switch, engine, assign, slots) -> tuple[np.ndarray, dict]:
    T = len(slots)
    if not valid.any():
        X = np.zeros((T, len(CHANNELS)), np.float32)
        return X, {}
    boxf = np.where(np.isfinite(box), box, 0.0)
    torso, measured = F.torso_length(kp, boxf, CFG["kp_min"])
    height = np.maximum(boxf[:, 3] - boxf[:, 1], 1.0)
    xy, conf = F.normalised_keypoints(kp, boxf, torso, CFG["kp_min"])
    contact = F.contact_features(kp, torso, height, lambda p: geom.dist_to("rails", p), lambda p: geom.dist_to("stairs", p), lambda p: in_poly(geom.ground_poly, p), CFG, FPS, footprint=geom.footprint)
    facing = F.facing_features(kp, torso, geom.ref, CFG)
    kin = F.kinematic_features(kp, boxf, torso, geom, CFG, FPS)
    kin["airborne"] = F.airborne(contact, kin, CFG)
    ctx = F.context_features(kin, contact, geom, CFG)
    key8 = conf[:, [F.L_WR, F.R_WR, F.L_AN, F.R_AN, F.L_HIP, F.R_HIP, F.L_SH, F.R_SH]]
    qual = {"detected": valid.astype(float), "det_score": det, "kp_conf_mean": key8.mean(1), "kp_conf_min": key8.min(1), "n_persons": n_persons.astype(float),
            "track_switch": switch.astype(float), "masks_reliable": np.full(T, float(geom.masks_reliable)), "torso_measured": measured.astype(float)}
    eng = engine_channels(engine, assign, slots)
    f = {**contact, **facing, **kin, **ctx, **qual}
    f.update({c: eng[:, i] for i, c in enumerate(ENG_CHANNELS)})
    cols = [xy, conf] + [np.asarray(f[c], np.float32).reshape(T, 1) for g in list(GROUPS)[1:] for c in GROUPS[g]]
    X = np.concatenate(cols, axis=1).astype(np.float32)
    X[~valid] = 0.0
    X = np.nan_to_num(X, nan=0.0, posinf=CFG["contact"]["dist_clip"], neginf=-CFG["contact"]["dist_clip"])
    for c in GROUPS["kinematics"]:
        f[c] = np.where(valid, np.nan_to_num(f[c]), 0.0)
    f["kp_conf_mean"], f["kp_conf_min"] = qual["kp_conf_mean"], qual["kp_conf_min"]
    return X, f


def track_direction(persons: pd.DataFrame, track_id, s0: int, s1: int, geom, camera: str, context_slots: int = 50) -> dict:
    """Direction of travel of the primary track over the unit extended by ±5 s: ingress if the feet (box bottom on
    hidden ankles) travel ≥ 0.15 axis units toward the cab, egress if away, else unclear; on the in-cab mounts the
    log box height (≥ 0.25) stands in for the axis. Overrides the within-unit proxy where the track is long enough."""
    if track_id is None:
        return {"direction_ctx": "unclear", "delta_t_ctx": np.nan, "delta_log_h_ctx": np.nan, "n_slots_ctx": 0}
    tr = persons[(persons["track_id"] == track_id) & (persons["slot_idx"] >= s0 - context_slots) & (persons["slot_idx"] <= s1 + context_slots)].sort_values("slot_idx")
    if len(tr) < 5:
        return {"direction_ctx": "unclear", "delta_t_ctx": np.nan, "delta_log_h_ctx": np.nan, "n_slots_ctx": int(len(tr))}
    ank = tr[["kx15", "ky15", "kc15", "kx16", "ky16", "kc16"]].to_numpy(float)
    feet = np.where((ank[:, 2:3] >= CFG["kp_min"]) & (ank[:, 5:6] >= CFG["kp_min"]), (ank[:, 0:2] + ank[:, 3:5]) / 2,
                    np.where(ank[:, 2:3] >= CFG["kp_min"], ank[:, 0:2], np.where(ank[:, 5:6] >= CFG["kp_min"], ank[:, 3:5], np.stack([(tr["x0"] + tr["x1"]) / 2, tr["y1"]], 1))))
    t, _ = geom.t_lat(feet)
    h = np.log(np.maximum(tr["y1"].to_numpy(float) - tr["y0"].to_numpy(float), 1.0))
    k = max(3, len(tr) // 5)
    dt, dh = float(np.median(t[-k:]) - np.median(t[:k])), float(np.median(h[-k:]) - np.median(h[:k]))
    if camera.startswith("mevo"):
        d = "ingress" if dh >= 0.25 else "egress" if dh <= -0.25 else "unclear"
    else:
        d = "ingress" if dt >= 0.15 else "egress" if dt <= -0.15 else "unclear"
    return {"direction_ctx": d, "delta_t_ctx": dt, "delta_log_h_ctx": dh, "n_slots_ctx": int(len(tr))}


def process_sequence(sid: str, units: list[dict]) -> dict:
    cv2.setNumThreads(1)
    camera = units[0]["camera"]
    geom = seq_geometry(sid, camera)
    slots_tab = pd.read_parquet(CACHE / "slots" / f"{sid}.parquet").set_index("slot_idx")
    persons = pd.read_parquet(CACHE / "persons" / f"{sid}.parquet")
    fill = CACHE / "d1_fill" / "persons.parquet"
    if fill.exists():
        fp = pd.read_parquet(fill)
        fp = fp[fp["sequence_id"] == sid].drop_duplicates(["slot_idx", "person_idx"])      # two perception training images can share a slot (near-duplicate frames)
        if len(fp):
            persons = pd.concat([persons, fp[persons.columns.intersection(fp.columns)]], ignore_index=True)
    fill_slots = pd.read_parquet(CACHE / "d1_fill" / "slots.parquet") if (CACHE / "d1_fill" / "slots.parquet").exists() else pd.DataFrame(columns=["sequence_id", "slot_idx", "n_persons"])
    fill_slots = fill_slots[fill_slots["sequence_id"] == sid].drop_duplicates("slot_idx").set_index("slot_idx")
    engine = load_engine(sid)
    out = {"arrays": {}, "frames": [], "summary": [], "primary": []}
    for u in units:
        s0, s1 = int(u["start_slot"]), int(u["end_slot"])
        slots = np.arange(s0, s1 + 1)
        pref = set(int(x) for x in str(u.get("track_ids") or "").split(",") if x.strip().isdigit()) if u["unit"] == "episode" else None
        assign, ps = select_primary(persons, engine, s0, s1, pref)
        kp, box, det, valid = unit_arrays(persons, assign, slots)
        n_pers = slots_tab["n_persons"].reindex(slots).fillna(0).to_numpy(float)
        if len(fill_slots):
            fs = fill_slots["n_persons"].reindex(slots)
            n_pers = np.where(fs.notna(), fs.fillna(0).to_numpy(float), n_pers)
        switch = np.zeros(len(slots), bool)
        if len(assign):
            sw = assign.set_index("slot_idx")["track_switch"].reindex(slots).fillna(False).to_numpy(bool)
            switch = sw
        X, f = features_for_unit(geom, kp, box, det, valid, n_pers, switch, engine, assign, slots)
        out["arrays"][u["uid"]] = (X, valid, slots)
        ctx = track_direction(persons, ps.get("primary_track_id"), s0, s1, geom, camera)
        summ = summarise({c: X[:, i] for i, c in enumerate(CHANNELS)} | ({} if not f else {k: v for k, v in f.items() if k in ("kp_conf_mean", "kp_conf_min")}), valid, FPS, n_pers, geom.masks_reliable, camera) if valid.any() else \
            {"n_slots": len(slots), "n_valid": 0, "frac_detected": 0.0, "n_persons_max": int(n_pers.max()) if len(n_pers) else 0, "direction_proxy": "unclear", "masks_reliable": bool(geom.masks_reliable)}
        summ.update(ctx)
        out["summary"].append({"uid": u["uid"], "sequence_id": sid, "camera": camera, **summ, **{f"primary_{k}": v for k, v in ps.items()}})
        out["primary"] += [{"uid": u["uid"], **r} for r in assign.to_dict("records")]
        df = pd.DataFrame(X, columns=CHANNELS); df.insert(0, "slot_idx", slots); df.insert(0, "uid", u["uid"]); df["valid"] = valid
        out["frames"].append(df)
    return out


def pseudo_units(window: int = 31, stride: int = 15, min_person_slots: int = 16) -> pd.DataFrame:
    """Unlabelled windows over every cached sequence (B6 pretraining pool): ``window`` slots, ``stride`` apart, kept when at
    least ``min_person_slots`` slots hold a detected person. Absolute time from the sequence offset of the labelled units
    (t_abs_start − start_slot / 10), or from the sequence name plus the median offset for sequences without units."""
    lab = pd.read_parquet(DATA / "consolidated" / "labels.parquet")
    lab = lab[lab["unit"].isin(["clip", "episode"])]
    off = (lab["t_abs_start"] - lab["start_slot"] / FPS).groupby(lab["sequence_id"]).median()
    name_t = {sid: pd.Timestamp(sid.rsplit("_", 2)[1] + sid.rsplit("_", 2)[2]).timestamp() for sid in off.index}
    delta = float(np.median([off[s] - name_t[s] for s in off.index]))
    rows = []
    for f in sorted((CACHE / "persons").glob("*.parquet")):
        sid = f.stem; camera = sid.rsplit("_", 2)[0]
        slots = np.sort(pd.read_parquet(f, columns=["slot_idx"])["slot_idx"].unique())
        if len(slots) < min_person_slots:
            continue
        t0 = float(off[sid]) if sid in off.index else pd.Timestamp(sid.rsplit("_", 2)[1] + sid.rsplit("_", 2)[2]).timestamp() + delta
        has = np.zeros(int(slots.max()) + 1, bool); has[slots] = True
        for s0 in range(int(slots.min()), int(slots.max()) - window + 2, stride):
            if has[s0:s0 + window].sum() >= min_person_slots:
                rows.append({"uid": f"pseudo:{sid}:{s0}", "unit": "clip", "sequence_id": sid, "camera": camera, "start_slot": s0, "end_slot": s0 + window - 1,
                             "t_abs_start": t0 + s0 / FPS, "t_abs_end": t0 + (s0 + window - 1) / FPS, "track_ids": None})
    return pd.DataFrame(rows)


def build(lab: pd.DataFrame, workers: int = 6, pseudo: bool = False) -> dict:
    """Features for the units in ``lab`` (columns uid, unit, sequence_id, camera, start_slot, end_slot, track_ids)."""
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    by_seq = {sid: g.to_dict("records") for sid, g in lab.groupby("sequence_id")}
    order = sorted(by_seq, key=lambda s: -len(by_seq[s]))
    arrays, frames, summary, primary = {}, [], [], []
    if workers <= 1:
        results = [process_sequence(sid, by_seq[sid]) for sid in order]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(process_sequence, order, [by_seq[sid] for sid in order]))
    for sid, r in zip(order, results):
        arrays.update(r["arrays"]); frames += r["frames"]; summary += r["summary"]; primary += r["primary"]
        print(f"{sid}: {len(r['summary'])} units", flush=True)
    if pseudo:
        np.savez_compressed(OUT / "pseudo_frames.npz", **{f"{uid}|X": X for uid, (X, v, s) in arrays.items()}, **{f"{uid}|valid": v for uid, (X, v, s) in arrays.items()}, **{f"{uid}|slots": s for uid, (X, v, s) in arrays.items()})
        nv = {uid: int(v.sum()) for uid, (X, v, s) in arrays.items()}
        lab.assign(n_valid=lab["uid"].map(nv)).drop(columns=["track_ids"]).to_parquet(OUT / "pseudo_units.parquet", index=False)
        pd.DataFrame(summary).to_parquet(OUT / "pseudo_summary.parquet", index=False)
        info = {"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "seconds": round(time.time() - t0, 1), "windows": len(arrays), "window": 31, "stride": 15, "min_person_slots": 16, "config": CFG}
        (OUT / "pseudo_build_info.json").write_text(json.dumps(info, indent=1))
        return info
    np.savez_compressed(OUT / "frames.npz", **{f"{uid}|X": X for uid, (X, v, s) in arrays.items()}, **{f"{uid}|valid": v for uid, (X, v, s) in arrays.items()}, **{f"{uid}|slots": s for uid, (X, v, s) in arrays.items()})
    pd.concat(frames, ignore_index=True).to_parquet(OUT / "frame_features.parquet", index=False)
    pd.DataFrame(summary).to_parquet(OUT / "clip_summary.parquet", index=False)
    pd.DataFrame(primary).to_parquet(OUT / "primary_selection.parquet", index=False)
    (OUT / "channels.json").write_text(json.dumps({"channels": CHANNELS, "groups": {g: c for g, c in GROUPS.items()}, "D": len(CHANNELS), "config": CFG}, indent=1))
    info = {"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "seconds": round(time.time() - t0, 1), "units": len(arrays), "D": len(CHANNELS), "frames": int(sum(len(f) for f in frames)), "config": CFG}
    (OUT / "build_info.json").write_text(json.dumps(info, indent=1))
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the feature layer for the labelled units.")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only-core", action="store_true")
    ap.add_argument("--pseudo", action="store_true", help="build the unlabelled pseudo-unit windows for self-supervised pretraining")
    a = ap.parse_args()
    if a.pseudo:
        lab = pseudo_units()
        print(f"pseudo-units: {len(lab)} windows over {lab['sequence_id'].nunique()} sequences", flush=True)
    else:
        lab = pd.read_parquet(DATA / "consolidated" / "labels.parquet")
        lab = lab[lab["unit"].isin(["clip", "episode"])]
        if a.only_core:
            lab = lab[lab["in_core"]]
        tracks = DATA / "consolidated" / "episode_tracks.parquet"                         # episode_id, track_ids
        if tracks.exists():
            ep = pd.read_parquet(tracks)[["episode_id", "track_ids"]]
            lab = lab.merge(ep.rename(columns={"episode_id": "native_id"}), on="native_id", how="left")
        else:
            lab = lab.assign(track_ids=None)
    info = build(lab, a.workers, a.pseudo)
    print(json.dumps({k: v for k, v in info.items() if k != "config"}, indent=1))


if __name__ == "__main__":
    main()
