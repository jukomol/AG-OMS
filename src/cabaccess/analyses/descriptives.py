"""Third-amendment post hoc descriptive analyses that need no new model runs:
A1 event counts, A4 composition of the high-risk labels (rule-engine-derived, labels untouched), A5 contact estimate
vs hand count with Cohen's kappa, the 55 gradient-boosting summary features with gain and SHAP importances, and the
frontend facts (where the door-state and hand-held-object outputs enter; how often they fire).
Output: results/descriptives/descriptives.json (+ csv tables). Run: python -m cabaccess.analyses.descriptives"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from cabaccess.models.baselines import summary_matrix
from cabaccess.paths import DATA, RESULTS
from cabaccess.training.cv import fold_sets, load_units
from cabaccess.training.data import channels, frames

OUT = RESULTS / "descriptives"
ORIG = RESULTS / "original_analysis"


def a1(lab: pd.DataFrame, a: pd.DataFrame) -> dict:
    core = lab[lab["in_core"]].copy(); dev_uids = set(a[(a["in_core"]) & (a["pool"] == "dev")]["uid"])
    ev = core[core["event_id"].notna()]
    hi_ev = ev.groupby("event_id")["y_high"].max()
    seq = pd.read_parquet(DATA / "interim" / "sequences.parquet")
    blocks = a[a["in_core"]].groupby("pool")["block"].nunique().to_dict()
    return {"units": int(len(core)), "clips": int((core["unit"] == "clip").sum()), "whole_climbs": int((core["unit"] == "episode").sum()),
            "units_with_climb_event": int(len(ev)), "distinct_climb_events_with_a_unit": int(ev["event_id"].nunique()),
            "distinct_high_risk_climb_events": int((hi_ev > 0).sum()), "units_without_climb_event": int(core["event_id"].isna().sum()),
            "overlap_groups_core": int(core["overlap_group"].nunique()), "overlap_groups_with_high_risk_unit": int((core.groupby("overlap_group")["y_high"].max() > 0).sum()),
            "camera_sequences": int(len(seq)), "sequences_with_a_unit": int(core["sequence_id"].nunique()), "sessions_with_a_unit": int(core["session"].nunique()),
            "units_per_session": core.groupby("session").size().sort_values(ascending=False).to_dict(), "high_per_session": core.groupby("session")["y_high"].sum().astype(int).to_dict(),
            "time_blocks_by_pool": {k: int(v) for k, v in blocks.items()}, "dev_pool_units": len(dev_uids),
            "note": "climb events = the earlier episode pipeline's events (both camera views of one climb share an event); clips outside every event have no climb identity; overlap groups link units that overlap in time on one camera or share an event"}


def a4(lab: pd.DataFrame, a: pd.DataFrame) -> dict:
    ch = channels()["channels"]; i = {c: ch.index(c) for c in ("facing_out", "contact_upper", "on_steps", "airborne", "detected", "kp_conf_mean", "masks_reliable")}
    dev = a[(a["in_core"]) & (a["pool"] == "dev")].set_index("uid")
    hi = dev[dev["y_high"] == 1]; rows = []
    for u in hi.index:
        X, v = frames()[u]
        if v.any():
            fo = X[v, i["facing_out"]] > 0.5; lt3 = (X[v, i["contact_upper"]] < 3) & (X[v, i["on_steps"]] > 0.5); air = X[v, i["airborne"]] > 0.5
            fo_any, lt3_any, air_any = bool(fo.any()), bool(lt3.any()), bool(air.any())
        else:
            fo_any = lt3_any = air_any = False
        rows.append({"uid": u, "facing_away": fo_any, "below3_on_steps": lt3_any, "airborne": air_any, "valid_frames": int(v.sum()), "frames": len(v),
                     "frac_valid": float(v.mean()), "kp_conf_mean": float(X[v, i["kp_conf_mean"]].mean()) if v.any() else 0.0, "on_steps_frames": int((X[v, i["on_steps"]] > 0.5).sum()) if v.any() else 0,
                     "camera": dev.at[u, "camera"], "direction": lab.set_index("uid").at[u, "direction"], "stratum": lab.set_index("uid").at[u, "v3_kind"], "unit": dev.at[u, "unit"],
                     "label3": lab.set_index("uid").at[u, "label3"], "masks_reliable": bool(X[0, i["masks_reliable"]] > 0.5)})
    df = pd.DataFrame(rows); df["combination"] = df.apply(lambda r: " + ".join([n for n, k in (("facing away", "facing_away"), ("< 3 contacts on steps", "below3_on_steps"), ("airborne", "airborne")) if r[k]]) or "no rule evidence", axis=1)
    df.to_csv(OUT / "a4_high_risk_rule_evidence.csv", index=False)
    none = df[df["combination"] == "no rule evidence"]
    reasons = lab[lab["in_core"] & lab["v4_reasons"].notna()][["uid", "y_high", "v4_reasons"]]
    rx = reasons[reasons["y_high"] == 1]["v4_reasons"].apply(json.loads).explode().value_counts().to_dict()
    return {"n_high_dev_pool": int(len(df)), "combinations": df["combination"].value_counts().to_dict(),
            "any_facing_away": int(df["facing_away"].sum()), "any_below3_on_steps": int(df["below3_on_steps"].sum()), "any_airborne": int(df["airborne"].sum()),
            "no_rule_evidence": {"n": int(len(none)), "no_valid_frame": int((none["valid_frames"] == 0).sum()), "never_on_steps": int((none["on_steps_frames"] == 0).sum()),
                                 "median_frac_valid": float(none["frac_valid"].median()), "median_kp_conf": float(none["kp_conf_mean"].median()),
                                 "median_frac_valid_other_high": float(df[df["combination"] != "no rule evidence"]["frac_valid"].median()),
                                 "median_kp_conf_other_high": float(df[df["combination"] != "no rule evidence"]["kp_conf_mean"].median()),
                                 "by_camera": none["camera"].value_counts().to_dict(), "by_direction": none["direction"].value_counts().to_dict(),
                                 "by_stratum": none["stratum"].fillna("whole climb").value_counts().to_dict(), "by_label3": none["label3"].value_counts().to_dict(),
                                 "masks_unreliable": int((~none["masks_reliable"]).sum())},
            "rater_reasons_available": {"n_whole_climbs_with_reasons": int(len(reasons)), "high_risk_reason_counts": rx,
                                        "note": "reason codes exist only for whole climbs labelled on the episode dashboard; clips carry no reasons"},
            "label_note": "rule-engine-derived description from the feature layer; no label was changed"}


def a5() -> dict:
    df = pd.read_csv(RESULTS / "reports" / "phase3" / "contact_validation_frames.csv")
    m = df[df["matched"] & df["gt_count"].notna()].copy(); col = "count@0.8/1.2"
    m["pred3"], m["gt3"] = (m[col] >= 3).astype(int), (m["gt_count"] >= 3).astype(int)
    out = {"definition": "decision three or more contacts vs fewer; single-view estimate at hand 0.8 / foot 1.2 torso lengths vs the hand count of the original frame annotators"}
    for split in ("dev", "test"):
        s = m[m["split"] == split]; res = {}
        for cam, g in list(s.groupby("camera")) + [("all", s)]:
            cm = confusion_matrix(g["gt3"], g["pred3"], labels=[0, 1])
            k = cohen_kappa_score(g["gt3"], g["pred3"]) if g["gt3"].nunique() > 1 or g["pred3"].nunique() > 1 else float("nan")
            res[cam] = {"n": int(len(g)), "agreement": float((g["gt3"] == g["pred3"]).mean()), "kappa": float(k), "prevalence_ge3_hand_count": float(g["gt3"].mean()),
                        "prevalence_ge3_estimate": float(g["pred3"].mean()), "confusion_rows_hand_cols_estimate": cm.tolist()}
        out[split] = res
    return out


def a11(a: pd.DataFrame, meta: dict) -> dict:
    import lightgbm as lgb
    _, cols = summary_matrix(a["uid"].head(2).tolist())
    gain, shap = pd.Series(0.0, index=cols), pd.Series(0.0, index=cols)
    for k in range(5):
        itr, iva, ev, _ = fold_sets(a, meta, "P1", k)
        bst = lgb.Booster(model_file=str(ORIG / "cv" / "main" / "P1" / "B3" / "seed0" / f"fold{k}" / "model.txt"))
        g = pd.Series(bst.feature_importance("gain"), index=cols); gain += g / g.sum()
        X, _ = summary_matrix(ev["uid"].tolist()); contrib = bst.predict(np.nan_to_num(X), num_iteration=bst.best_iteration, pred_contrib=True)[:, :-1]
        shap += pd.Series(np.abs(contrib).mean(0), index=cols)
    gain, shap = gain / 5, shap / 5
    src = {"frac_detected": "quality", "n_persons_max": "quality", "frac_on_steps": "context", "frac_on_structure": "context", "on_steps_s": "context", "frac_below3": "contact", "time_below3_s": "contact",
           "longest_below3_s": "contact", "longest_below3_upper_s": "contact", "longest_below2_s": "contact", "time_below3_upper_s": "contact", "min_contacts": "contact", "min_contacts_upper": "contact",
           "mean_contacts": "contact", "frac_zero_upper": "contact", "mean_hidden_limbs": "contact", "facing_out_time_s": "facing", "facing_out_descent_s": "facing + kinematics", "facing_out_frac_readable": "facing",
           "head_away_time_s": "facing", "frac_facing_readable": "facing", "peak_descent_speed_bh": "kinematics", "peak_ascent_speed_bh": "kinematics", "mean_abs_v_bh": "kinematics", "descending_s": "kinematics",
           "airborne_events": "kinematics", "airborne_time_s": "kinematics", "kp_conf_mean": "quality", "kp_conf_min_mean": "quality", "frac_hidden_ankles": "keypoints (confidence)", "frac_hidden_wrists": "keypoints (confidence)",
           "mean_det_score": "quality", "eng_available_frac": "rule engine", "eng_high_frac": "rule engine", "eng_medium_frac": "rule engine", "eng_max_risk": "rule engine", "eng_R3_frac": "rule engine",
           "eng_R4_frac": "rule engine", "eng_R5_frac": "rule engine", "t_feet_first": "kinematics", "t_feet_last": "kinematics", "delta_t_feet": "kinematics", "delta_log_box_h": "kinematics", "t_feet_min": "kinematics",
           "t_feet_max": "kinematics", "lat_feet_mean": "kinematics", "box_h_frac_mean": "kinematics", "delta_t_ctx": "kinematics (context track)", "delta_log_h_ctx": "kinematics (context track)",
           "n_slots_ctx": "kinematics (context track)", "primary_n_slots_primary_track": "quality (tracking)", "primary_n_track_switches": "quality (tracking)", "primary_n_persons_max": "quality (tracking)",
           "primary_n_candidate_tracks": "quality (tracking)", "masks_reliable": "quality"}
    t = pd.DataFrame({"feature": cols, "source_group": [src.get(c, "?") for c in cols], "gain_share": gain.values, "mean_abs_shap": shap.values}).sort_values("mean_abs_shap", ascending=False)
    t.to_csv(OUT / "a11_summary_features.csv", index=False)
    return {"n_features": len(cols), "unmapped": [c for c in cols if c not in src], "top15_shap": t.head(15)[["feature", "source_group", "mean_abs_shap", "gain_share"]].to_dict("records"),
            "top15_gain": t.sort_values("gain_share", ascending=False).head(15)[["feature", "source_group", "gain_share"]].to_dict("records"),
            "note": "seed-0 boosters of the five P1 folds (unchanged by the third amendment: gradient boosting does not use the input coding); gain shares normalised per fold and averaged; SHAP = mean |TreeSHAP contribution| on each fold's held-out units, averaged"}


def frontend(a: pd.DataFrame) -> dict:
    ch = channels()["channels"]; core = a[a["in_core"]]["uid"].tolist()
    cols = {c: ch.index(c) for c in ("eng_grip_L", "eng_grip_R", "eng_door_open_score", "eng_hand_in_door_zone", "eng_available") if c in ch}
    X = np.concatenate([frames()[u][0][frames()[u][1]] for u in core if frames()[u][1].any()], 0)
    av = X[:, cols["eng_available"]] > 0.5
    return {"unit_frames": int(len(X)), "engine_available_frames": int(av.sum()),
            "grip_any_hand_frames": int(((X[:, cols["eng_grip_L"]] > 0.5) | (X[:, cols["eng_grip_R"]] > 0.5))[av].sum()) if "eng_grip_L" in cols else None,
            "door_open_score_mean": float(X[av, cols["eng_door_open_score"]].mean()), "hand_in_door_zone_frames": int((X[av, cols["eng_hand_in_door_zone"]] > 0.5).sum()),
            "mapping": {"door-state classifier": ["eng_door_open_score", "eng_door_zone_cover", "eng_hand_in_door_zone", "eng_overlap_door_zone"], "hand-held-object detector (grip)": ["eng_grip_L", "eng_grip_R"],
                        "note": "both enter only through the rule-engine channel group; a gripping hand does not count as a hand contact in the rule engine"},
            "contact_distance": "Euclidean pixel distance from the wrist (or ankle) keypoint to the nearest railing (or step) mask pixel, from a distance transform of the mask, divided by the torso length; torso length = distance from the shoulder midpoint to the hip midpoint in pixels (fallback 0.3 x person-box height, flagged by torso_measured)"}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lab = pd.read_parquet(DATA / "consolidated" / "labels.parquet"); a, meta = load_units()
    a = a.merge(lab[["uid", "event_id", "overlap_group"]], on="uid", how="left") if "event_id" not in a.columns else a
    res = {"A1": a1(lab, a), "A4": a4(lab, a), "A5": a5(), "A11": a11(a, meta), "item22_frontend": frontend(a)}
    (OUT / "descriptives.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: (v if k != "A1" else {kk: vv for kk, vv in v.items() if kk not in ("units_per_session", "high_per_session")}) for k, v in res.items() if k != "A11"}, indent=1, default=float)[:6000])
    print("A11 top15 by SHAP:", [(r["feature"], round(r["mean_abs_shap"], 3)) for r in res["A11"]["top15_shap"]])


if __name__ == "__main__":
    main()
