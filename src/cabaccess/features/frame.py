"""Pure per-frame feature functions on NumPy arrays (one person track over T slots), unit-tested in ``tests/test_features.py``.

Inputs per track: ``kp[T, 17, 3]`` (x, y, conf; NaN where absent), ``box[T, 4]`` (xyxy), geometry callbacks.
Outputs: a dict of named [T] arrays (``channels()`` lists them with groups and units).
"""

from __future__ import annotations

import numpy as np

NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 5, 6, 7, 8, 9, 10
L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = 11, 12, 13, 14, 15, 16
HANDS = (("LH", L_WR, L_EL, L_SH), ("RH", R_WR, R_EL, R_SH))
FEET = (("LF", L_AN, L_KN, L_HIP), ("RF", R_AN, R_KN, R_HIP))
JOINT_NAMES = ("nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_sh", "r_sh", "l_el", "r_el", "l_wr", "r_wr", "l_hip", "r_hip", "l_kn", "r_kn", "l_an", "r_an")


def usable(kp: np.ndarray, j: int, kp_min: float) -> np.ndarray:
    """[T] bool: joint present with confidence ≥ kp_min."""
    return np.isfinite(kp[:, j, 0]) & (kp[:, j, 2] >= kp_min)


def midpoint(kp: np.ndarray, a: int, b: int, kp_min: float) -> np.ndarray:
    """[T, 2]: midpoint of two joints, the one usable joint, or NaN."""
    ua, ub = usable(kp, a, kp_min), usable(kp, b, kp_min)
    out = np.full((len(kp), 2), np.nan)
    both = ua & ub
    out[both] = (kp[both, a, :2] + kp[both, b, :2]) / 2
    out[ua & ~ub] = kp[ua & ~ub, a, :2]
    out[ub & ~ua] = kp[ub & ~ua, b, :2]
    return out


def torso_length(kp: np.ndarray, box: np.ndarray, kp_min: float) -> tuple[np.ndarray, np.ndarray]:
    """[T] torso length in px (shoulder-mid to hip-mid; fallback 0.3 × box height, flagged) and [T] measured flag."""
    sh, hp = midpoint(kp, L_SH, R_SH, kp_min), midpoint(kp, L_HIP, R_HIP, kp_min)
    d = np.linalg.norm(sh - hp, axis=1)
    fallback = np.maximum(0.3 * (box[:, 3] - box[:, 1]), 1.0)
    measured = np.isfinite(d) & (d > 1.0)
    return np.where(measured, d, fallback), measured


def normalised_keypoints(kp: np.ndarray, box: np.ndarray, torso: np.ndarray, kp_min: float) -> tuple[np.ndarray, np.ndarray]:
    """[T, 34] hip-centred, torso-scaled (x, y) per joint (0 where the joint is hidden) and [T, 17] confidences (0 where hidden).
    The box centre stands in for the hip centre when both hips are hidden."""
    hip = midpoint(kp, L_HIP, R_HIP, kp_min)
    centre = np.stack([(box[:, 0] + box[:, 2]) / 2, (box[:, 1] + box[:, 3]) / 2], 1)
    hip = np.where(np.isfinite(hip), hip, centre)
    xy = (kp[:, :, :2] - hip[:, None, :]) / torso[:, None, None]
    present = np.isfinite(kp[:, :, 0]) & (kp[:, :, 2] >= kp_min) & np.isfinite(hip[:, None, 0])
    xy = np.where(present[:, :, None], xy, 0.0)
    conf = np.where(np.isfinite(kp[:, :, 2]) & np.isfinite(kp[:, :, 0]), kp[:, :, 2], 0.0)
    return xy.reshape(len(kp), 34), conf


def velocity(x: np.ndarray, fps: float, win: int = 3) -> np.ndarray:
    """[T] central-difference derivative per second (NaN-aware; window ``win`` slots)."""
    T = len(x)
    v = np.full(T, np.nan)
    h = max(1, win // 2)
    for t in range(T):
        a, b = max(0, t - h), min(T - 1, t + h)
        if b > a and np.isfinite(x[a]) and np.isfinite(x[b]):
            v[t] = (x[b] - x[a]) / ((b - a) / fps)
    return v


def limb_speed_bh(p: np.ndarray, height: np.ndarray, fps: float, win: int) -> np.ndarray:
    """[T] speed of a joint in body heights per second (NaN where unknown)."""
    vx, vy = velocity(p[:, 0], fps, win), velocity(p[:, 1], fps, win)
    return np.sqrt(vx ** 2 + vy ** 2) / np.maximum(height, 1.0)


def contact_features(kp: np.ndarray, torso: np.ndarray, height: np.ndarray, dist_rails, dist_stairs, in_ground, cfg: dict, fps: float, footprint=None) -> dict[str, np.ndarray]:
    """Hand and foot contact states with a stationarity check.

    hand contact  = wrist usable & dist(wrist → rails) ≤ hand_frac × torso & wrist speed ≤ stationary_bh_s
    foot contact  = ankle (or, when hidden, knee + thigh vector) & (dist(→ stairs) ≤ foot_frac × torso, or inside the stairs
                    footprint band (``footprint`` callback), or inside the ground polygon) & still
    hidden limb   = end joint not usable; ``contact_upper`` counts hidden limbs as if in contact (occlusion-aware upper bound).
    """
    c = cfg["contact"]; kp_min = cfg["kp_min"]; win = cfg["kinematics"]["smooth_slots"]; clip = c["dist_clip"]
    out: dict[str, np.ndarray] = {}
    T = len(kp)
    for name, end, mid, root in HANDS:
        p = kp[:, end, :2].copy()
        present = usable(kp, end, kp_min)
        p[~present] = np.nan
        d = dist_rails(p) / torso
        speed = limb_speed_bh(p, height, fps, win)
        still = ~(speed > c["stationary_bh_s"])
        near = present & (d <= c["hand_frac"])
        out[f"{name}_dist"] = np.where(present, np.minimum(d, clip), clip)
        out[f"{name}_speed"] = np.where(np.isfinite(speed), speed, 0.0)
        out[f"{name}_contact"] = (near & still).astype(float)
        out[f"{name}_hidden"] = (~present).astype(float)
        out[f"{name}_conf"] = np.where(present, kp[:, end, 2] * np.clip(1 - d / max(c["hand_frac"], 1e-6), 0, 1), 0.0)
    for name, end, mid, root in FEET:
        p = kp[:, end, :2].copy()
        present = usable(kp, end, kp_min)
        p[~present] = np.nan
        knee, hip = kp[:, mid, :2], kp[:, root, :2]
        kn_ok = usable(kp, mid, kp_min) & usable(kp, root, kp_min)
        inferred = np.where(kn_ok[:, None], knee + (knee - hip), np.nan)
        use = np.where(present[:, None], p, inferred)
        have = np.isfinite(use[:, 0])
        d = dist_stairs(use) / torso
        on_ground = in_ground(use)
        speed = limb_speed_bh(use, height, fps, win)
        still = ~(speed > c["stationary_bh_s"])
        in_fp = footprint(use) if footprint is not None else np.zeros(T, bool)
        on_stairs = have & ((d <= c["foot_frac"]) | in_fp)
        out[f"{name}_dist"] = np.where(have, np.minimum(d, clip), clip)
        out[f"{name}_footprint"] = (have & in_fp).astype(float)
        out[f"{name}_speed"] = np.where(np.isfinite(speed), speed, 0.0)
        out[f"{name}_contact"] = ((on_stairs | (have & on_ground)) & still).astype(float)
        out[f"{name}_hidden"] = (~present).astype(float)
        out[f"{name}_conf"] = np.where(present, kp[:, end, 2], np.where(have, 0.5 * np.minimum(np.nan_to_num(kp[:, mid, 2]), np.nan_to_num(kp[:, root, 2])), 0.0))
        out[f"{name}_on_stairs"] = (on_stairs & still).astype(float)
    contacts = np.stack([out[f"{n}_contact"] for n in ("LH", "RH", "LF", "RF")], 1)
    hidden = np.stack([out["LH_hidden"], out["RH_hidden"], out["LF_hidden"] * (out["LF_dist"] >= clip), out["RF_hidden"] * (out["RF_dist"] >= clip)], 1)
    out["contact_count"] = contacts.sum(1)
    out["contact_upper"] = contacts.sum(1) + ((hidden > 0) & (contacts == 0)).sum(1)
    out["n_hidden_limbs"] = hidden.sum(1)
    out["hands_count"] = contacts[:, :2].sum(1)
    out["feet_count"] = contacts[:, 2:].sum(1)
    return out


def facing_features(kp: np.ndarray, torso: np.ndarray, ref: np.ndarray, cfg: dict) -> dict[str, np.ndarray]:
    """Chest and head direction against the per-camera machine reference (Eqs. 3 and 4)."""
    kp_min, tau, minf = cfg["kp_min"], cfg["facing"]["torso_tau"], cfg["facing"]["min_frontality"]
    T = len(kp)
    chest_cos, frontality, head_cos = np.full(T, np.nan), np.zeros(T), np.full(T, np.nan)
    for a, b in ((L_SH, R_SH), (L_HIP, R_HIP)):
        ok = usable(kp, a, kp_min) & usable(kp, b, kp_min) & ~np.isfinite(chest_cos)
        if ok.any():
            w = kp[ok, b, :2] - kp[ok, a, :2]
            n = np.linalg.norm(w, axis=1)
            good = n > 1e-6
            idx = np.flatnonzero(ok)[good]
            dirn = np.stack([w[good, 1], -w[good, 0]], 1) / n[good, None]
            chest_cos[idx] = np.clip(dirn @ ref, -1, 1)
            frontality[idx] = np.minimum(n[good] / np.maximum(torso[idx], 1e-6), 1.0)
    for a, b in ((L_EAR, R_EAR), (L_EYE, R_EYE)):
        ok = usable(kp, a, kp_min) & usable(kp, b, kp_min) & ~np.isfinite(head_cos)
        if ok.any():
            w = kp[ok, b, :2] - kp[ok, a, :2]
            n = np.linalg.norm(w, axis=1)
            good = n > 1e-6
            idx = np.flatnonzero(ok)[good]
            head_cos[idx] = np.clip((np.stack([w[good, 1], -w[good, 0]], 1) / n[good, None]) @ ref, -1, 1)
    nose_ok = usable(kp, NOSE, kp_min) & ~np.isfinite(head_cos)
    for e in (L_EAR, R_EAR):
        ok = nose_ok & usable(kp, e, kp_min) & ~np.isfinite(head_cos)
        if ok.any():
            v = kp[ok, NOSE, :2] - kp[ok, e, :2]
            n = np.linalg.norm(v, axis=1)
            good = n > 1e-6
            idx = np.flatnonzero(ok)[good]
            head_cos[idx] = np.clip((v[good] / n[good, None]) @ ref, -1, 1)
    readable = np.isfinite(chest_cos) & (frontality >= minf)
    facing_out = readable & (chest_cos < -tau)
    head_away = np.isfinite(head_cos) & (head_cos < -tau) & ~facing_out
    return {"chest_cos": np.where(np.isfinite(chest_cos), chest_cos, 0.0), "head_cos": np.where(np.isfinite(head_cos), head_cos, 0.0), "frontality": frontality,
            "facing_readable": readable.astype(float), "facing_out": facing_out.astype(float), "head_away": head_away.astype(float)}


def kinematic_features(kp: np.ndarray, box: np.ndarray, torso: np.ndarray, geom, cfg: dict, fps: float) -> dict[str, np.ndarray]:
    """Climbing-axis position of hips and feet, vertical velocity / acceleration in body heights per second (axis and
    image), descent speed, airborne flag (needs the contact features), progress scale from the box height."""
    kp_min, win = cfg["kp_min"], cfg["kinematics"]["smooth_slots"]
    height = np.maximum(box[:, 3] - box[:, 1], 1.0)
    hip = midpoint(kp, L_HIP, R_HIP, kp_min)
    hip = np.where(np.isfinite(hip), hip, np.stack([(box[:, 0] + box[:, 2]) / 2, (box[:, 1] + box[:, 3]) / 2], 1))
    ank = np.stack([kp[:, L_AN, :2], kp[:, R_AN, :2]], 1)
    ank_ok = np.stack([usable(kp, L_AN, kp_min), usable(kp, R_AN, kp_min)], 1)
    feet = np.full((len(kp), 2), np.nan)
    both = ank_ok.all(1); one = ank_ok.any(1) & ~both
    feet[both] = ank[both].mean(1)
    feet[one] = np.where(ank_ok[one, 0, None], ank[one, 0], ank[one, 1])
    feet_from_kp = np.isfinite(feet[:, 0])
    feet = np.where(feet_from_kp[:, None], feet, np.stack([(box[:, 0] + box[:, 2]) / 2, box[:, 3]], 1))
    t_hip, lat_hip = geom.t_lat(hip)
    t_feet, lat_feet = geom.t_lat(feet)
    v_t = velocity(t_hip, fps, win)
    a_t = velocity(v_t, fps, win)
    v_bh = v_t * geom.axis_len / height
    a_bh = a_t * geom.axis_len / height
    v_img = velocity(hip[:, 1], fps, win) / height
    a_img = velocity(v_img * height, fps, win) / height
    descent = -v_bh
    log_h = np.log(height)
    return {"t_hip": t_hip, "t_feet": t_feet, "lat_feet": np.minimum(lat_feet, 10.0), "feet_from_kp": feet_from_kp.astype(float),
            "v_axis_bh": np.nan_to_num(v_bh), "a_axis_bh": np.nan_to_num(a_bh), "v_img_bh": np.nan_to_num(v_img), "a_img_bh": np.nan_to_num(a_img),
            "descent_speed_bh": np.nan_to_num(descent), "v_known": np.isfinite(v_bh).astype(float), "box_h_frac": height / geom.hw[0], "log_box_h": log_h,
            "hip_x": hip[:, 0], "hip_y": hip[:, 1], "feet_x": feet[:, 0], "feet_y": feet[:, 1]}


def airborne(contact: dict[str, np.ndarray], kin: dict[str, np.ndarray], cfg: dict) -> np.ndarray:
    """Both feet off support (ankles seen, feet_count 0) while descending faster than airborne_speed_bh_s."""
    seen = (contact["LF_hidden"] == 0) & (contact["RF_hidden"] == 0)
    return (seen & (contact["feet_count"] == 0) & (kin["v_known"] > 0) & (kin["descent_speed_bh"] > cfg["kinematics"]["airborne_speed_bh_s"])).astype(float)


def context_features(kin: dict[str, np.ndarray], contact: dict[str, np.ndarray], geom, cfg: dict) -> dict[str, np.ndarray]:
    """Where the person is along the structure (climbing-axis bands): on_structure, on_steps, at_door, in_cab, on_ground."""
    c = cfg["context"]
    t, lat = kin["t_feet"], kin["lat_feet"]
    in_band = lat <= c["lat_max"]
    foot_on = (contact["LF_on_stairs"] > 0) | (contact["RF_on_stairs"] > 0)
    in_cab = (t > c["t_cab"]) & ~foot_on
    at_door = (t >= c["t_door"]) & ~in_cab & (foot_on | in_band)
    on_steps = ~in_cab & ~at_door & (foot_on | ((t >= c["t_ground"]) & (t < c["t_door"]) & in_band))
    on_ground = ~(in_cab | at_door | on_steps)
    lo, hi = cfg["kinematics"]["descent_band"]
    return {"on_structure": ((t >= c["t_ground"]) & (t <= c["t_cab"]) & in_band).astype(float), "on_steps": on_steps.astype(float), "at_door": at_door.astype(float),
            "in_cab": in_cab.astype(float), "on_ground": on_ground.astype(float), "in_descent_band": ((t >= lo) & (t <= hi)).astype(float)}
