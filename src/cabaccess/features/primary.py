"""Primary-person selection for one labelled unit: which detected person in each slot is the operator.

Rule: the candidate track is the ByteTrack id (or the episode's ``track_ids``) that the rule engine marks as the primary
operator (``is_primary``: the person whose box overlaps stairs / railings / door most) in the most slots of the unit,
ties broken by slots on the structure and box size. Per slot: that track's person if present; otherwise the person
with the best engine score at that slot or, for slots without engine rows (filled frames), the person whose box
overlaps the track's last box best (IoU ≥ 0.3); such slots are flagged ``track_switch``. No person → empty slot.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def iou(a: np.ndarray, b: np.ndarray) -> float:
    ix0, iy0, ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def select_primary(persons: pd.DataFrame, engine: pd.DataFrame, start: int, end: int, preferred_tracks: set | None = None) -> tuple[pd.DataFrame, dict]:
    """``persons``: cache rows of the sequence (slot_idx, person_idx, track_id, x0..y1, det_score, …);
    ``engine``: rule-engine rows (slot_idx, person_index, is_primary, ctx_ON_STEPS, ctx_AT_DOOR, ctx_APPROACHING).
    Returns (per-slot assignment with columns slot_idx, person_idx, track_id, track_switch, score) and a summary."""
    p = persons[(persons["slot_idx"] >= start) & (persons["slot_idx"] <= end)].copy()
    if p.empty:
        return pd.DataFrame(columns=["slot_idx", "person_idx", "track_id", "track_switch", "score"]), {"primary_track_id": None, "n_slots_primary_track": 0, "n_track_switches": 0, "n_persons_max": 0, "n_candidate_tracks": 0}
    e = engine[(engine["slot_idx"] >= start) & (engine["slot_idx"] <= end)]
    if len(e):
        e = e[["slot_idx", "person_index", "is_primary", "ctx_ON_STEPS", "ctx_AT_DOOR", "ctx_APPROACHING"]].rename(columns={"person_index": "person_idx"})
        e["score"] = e["is_primary"].fillna(False).astype(float) + 0.5 * (e["ctx_ON_STEPS"].fillna(0) + e["ctx_AT_DOOR"].fillna(0)).astype(float) + 0.25 * e["ctx_APPROACHING"].fillna(0).astype(float)
        p = p.merge(e[["slot_idx", "person_idx", "score"]], on=["slot_idx", "person_idx"], how="left")
    else:
        p["score"] = np.nan
    p["score"] = p["score"].fillna(0.0) + 1e-3 * ((p["x1"] - p["x0"]) * (p["y1"] - p["y0"])) / 1e6
    tracks = p[p["track_id"].notna()].groupby("track_id")["score"].agg(["sum", "size"])
    if preferred_tracks:
        pref = tracks[tracks.index.isin(preferred_tracks)]
        if len(pref):
            tracks = pref
    if len(tracks):
        best = tracks.sort_values(["sum", "size"], ascending=False).index[0]
    else:
        best = None
    rows, last_box, switches = [], None, 0
    for s, g in p.groupby("slot_idx", sort=True):
        hit = g[g["track_id"] == best] if best is not None else g.iloc[0:0]
        if len(hit):
            r = hit.iloc[0]; sw = False
        else:
            if last_box is not None and g["track_id"].isna().any():
                g2 = g.assign(_iou=[iou(last_box, np.array([a, b, c, d])) for a, b, c, d in zip(g["x0"], g["y0"], g["x1"], g["y1"])])
                g2 = g2[g2["_iou"] >= 0.3]
                r = (g2.sort_values("_iou", ascending=False).iloc[0] if len(g2) else g.sort_values("score", ascending=False).iloc[0])
            else:
                r = g.sort_values("score", ascending=False).iloc[0]
            sw = True; switches += 1
        last_box = np.array([r["x0"], r["y0"], r["x1"], r["y1"]], float)
        rows.append({"slot_idx": int(s), "person_idx": int(r["person_idx"]), "track_id": r["track_id"], "track_switch": sw, "score": float(r["score"])})
    out = pd.DataFrame(rows)
    summ = {"primary_track_id": None if best is None else int(best), "n_slots_primary_track": int((~out["track_switch"]).sum()), "n_track_switches": int(switches),
            "n_persons_max": int(p.groupby("slot_idx").size().max()), "n_candidate_tracks": int(len(tracks))}
    return out, summ
