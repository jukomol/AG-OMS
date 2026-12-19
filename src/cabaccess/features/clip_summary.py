"""Per-unit summary features from the per-frame table of the selected person (used by the gradient-boosting
baseline B3 and reported in the data card of features)."""

from __future__ import annotations

import numpy as np


def longest_run(mask: np.ndarray) -> int:
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return int(best)


def rising_edges(mask: np.ndarray) -> int:
    m = mask.astype(int)
    return int(np.sum(np.diff(np.r_[0, m]) == 1))


def summarise(f: dict[str, np.ndarray], valid: np.ndarray, fps: float, n_persons: np.ndarray, masks_reliable: bool, camera: str) -> dict:
    """``f``: per-frame channel dict over the unit's T slots (zeros where invalid); ``valid``: person present."""
    T = len(valid)
    v = valid.astype(bool)
    steps = v & (f["on_steps"] > 0)
    struct = v & (f["on_structure"] > 0)
    cc, cu = f["contact_count"], f["contact_upper"]
    below3, below3_u, below2 = steps & (cc < 3), steps & (cu < 3), steps & (cc < 2)
    desc = f["descent_speed_bh"]; vk = f["v_known"] > 0
    descending = steps & vk & (desc > 0.2)
    fo = f["facing_out"] > 0
    air = f["airborne"] > 0
    conf8 = f["kp_conf_mean"]
    def frac(m, base): return float(m.sum() / base.sum()) if base.sum() else np.nan
    first_t = f["t_feet"][v][:5] if v.sum() else np.array([])
    last_t = f["t_feet"][v][-5:] if v.sum() else np.array([])
    dt = float(np.median(last_t) - np.median(first_t)) if len(first_t) and len(last_t) else np.nan
    first_h = f["log_box_h"][v][:5] if v.sum() else np.array([]); last_h = f["log_box_h"][v][-5:] if v.sum() else np.array([])
    dh = float(np.median(last_h) - np.median(first_h)) if len(first_h) and len(last_h) else np.nan
    scale_mode = camera.startswith("mevo")
    if scale_mode:
        direction = "ingress" if (np.isfinite(dh) and dh >= 0.25) else "egress" if (np.isfinite(dh) and dh <= -0.25) else "unclear"
    else:
        direction = "ingress" if (np.isfinite(dt) and dt >= 0.15) else "egress" if (np.isfinite(dt) and dt <= -0.15) else "unclear"
    return {
        "n_slots": int(T), "n_valid": int(v.sum()), "frac_detected": float(v.mean()), "n_persons_max": int(np.max(n_persons)) if len(n_persons) else 0,
        "frac_on_steps": frac(steps, v), "frac_on_structure": frac(struct, v), "on_steps_s": float(steps.sum() / fps),
        "frac_below3": frac(below3, steps), "time_below3_s": float(below3.sum() / fps), "longest_below3_s": longest_run(below3) / fps,
        "longest_below3_upper_s": longest_run(below3_u) / fps, "longest_below2_s": longest_run(below2) / fps, "time_below3_upper_s": float(below3_u.sum() / fps),
        "min_contacts": int(cc[steps].min()) if steps.any() else -1, "min_contacts_upper": int(cu[steps].min()) if steps.any() else -1,
        "mean_contacts": float(cc[steps].mean()) if steps.any() else np.nan, "frac_zero_upper": frac(steps & (cu == 0), steps),
        "mean_hidden_limbs": float(f["n_hidden_limbs"][steps].mean()) if steps.any() else np.nan,
        "facing_out_time_s": float((fo & struct).sum() / fps), "facing_out_descent_s": float((fo & descending).sum() / fps),
        "facing_out_frac_readable": frac(fo & struct & (f["facing_readable"] > 0), struct & (f["facing_readable"] > 0)),
        "head_away_time_s": float(((f["head_away"] > 0) & struct).sum() / fps), "frac_facing_readable": frac(struct & (f["facing_readable"] > 0), struct),
        "peak_descent_speed_bh": float(desc[struct & vk].max()) if (struct & vk).any() else np.nan,
        "peak_ascent_speed_bh": float((-desc)[struct & vk].max()) if (struct & vk).any() else np.nan,
        "mean_abs_v_bh": float(np.abs(f["v_axis_bh"][struct & vk]).mean()) if (struct & vk).any() else np.nan,
        "descending_s": float(descending.sum() / fps), "airborne_events": rising_edges(air & v), "airborne_time_s": float((air & v).sum() / fps),
        "kp_conf_mean": float(conf8[v].mean()) if v.any() else np.nan, "kp_conf_min_mean": float(f["kp_conf_min"][v].mean()) if v.any() else np.nan,
        "frac_hidden_ankles": frac(v & ((f["LF_hidden"] > 0) | (f["RF_hidden"] > 0)), v), "frac_hidden_wrists": frac(v & ((f["LH_hidden"] > 0) | (f["RH_hidden"] > 0)), v),
        "masks_reliable": bool(masks_reliable), "mean_det_score": float(f["det_score"][v].mean()) if v.any() else np.nan,
        "eng_available_frac": frac(v & (f["eng_available"] > 0), v), "eng_high_frac": frac(v & (f["eng_risk_HIGH"] > 0), v), "eng_any_high": bool((v & (f["eng_risk_HIGH"] > 0)).any()),
        "eng_medium_frac": frac(v & (f["eng_risk_MEDIUM"] > 0), v), "eng_max_risk": int(f["eng_risk_ordinal"][v].max()) if v.any() else -1,
        "eng_R3_frac": frac(v & (f["eng_rule_R3_torso_away"] > 0), v), "eng_R4_frac": frac(v & (f["eng_rule_R4_head_away"] > 0), v), "eng_R5_frac": frac(v & (f["eng_rule_R5_lt3_contacts"] > 0), v),
        "t_feet_first": float(np.median(first_t)) if len(first_t) else np.nan, "t_feet_last": float(np.median(last_t)) if len(last_t) else np.nan, "delta_t_feet": dt,
        "delta_log_box_h": dh, "direction_proxy": direction, "t_feet_min": float(f["t_feet"][v].min()) if v.any() else np.nan, "t_feet_max": float(f["t_feet"][v].max()) if v.any() else np.nan,
        "lat_feet_mean": float(f["lat_feet"][v].mean()) if v.any() else np.nan, "box_h_frac_mean": float(f["box_h_frac"][v].mean()) if v.any() else np.nan,
    }
