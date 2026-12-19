"""Feature-layer unit tests on synthetic inputs: torso scale, keypoint normalisation, velocities, contact states with the
stationarity check and the occlusion-aware upper bound, facing sign convention, climbing-axis kinematics, airborne flag,
context bands, summary runs, primary-person selection and the engine block layout."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cabaccess.features import frame as F
from cabaccess.features.clip_summary import longest_run, rising_edges
from cabaccess.features.engine_block import CHANNELS as ENG
from cabaccess.features.engine_block import engine_channels
from cabaccess.features.geometry import CFG
from cabaccess.features.primary import select_primary

KP_MIN = 0.3


def person(T: int = 1, torso: float = 100.0, x: float = 1000.0, y: float = 500.0, flip: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Upright person: shoulders at y, hips at y + torso, wrists beside hips, ankles below; all joints confident."""
    kp = np.full((T, 17, 3), np.nan)
    sx = 20.0 if not flip else -20.0
    joints = {F.NOSE: (x, y - 20), F.L_EYE: (x - 5, y - 25), F.R_EYE: (x + 5, y - 25), F.L_EAR: (x - sx / 2, y - 22), F.R_EAR: (x + sx / 2, y - 22),
              F.L_SH: (x - sx, y), F.R_SH: (x + sx, y), F.L_EL: (x - 30, y + 50), F.R_EL: (x + 30, y + 50), F.L_WR: (x - 35, y + torso), F.R_WR: (x + 35, y + torso),
              F.L_HIP: (x - 15, y + torso), F.R_HIP: (x + 15, y + torso), F.L_KN: (x - 15, y + torso + 80), F.R_KN: (x + 15, y + torso + 80),
              F.L_AN: (x - 15, y + torso + 160), F.R_AN: (x + 15, y + torso + 160)}
    for j, (jx, jy) in joints.items():
        kp[:, j, 0], kp[:, j, 1], kp[:, j, 2] = jx, jy, 0.9
    box = np.tile([x - 60, y - 40, x + 60, y + torso + 180], (T, 1)).astype(float)
    return kp, box


class Geom:
    """Axis along +y: t = (y − 0) / 100; rails at x = 1030 (vertical line); stairs = everything below y = 600; ground polygon = y > 900."""
    hw = (2000, 2000)
    axis_len = 100.0
    ref = np.array([0.0, 1.0])
    ground_poly = np.array([[0, 900], [2000, 900], [2000, 2000], [0, 2000]], float)
    masks_reliable = True

    def t_lat(self, pts):
        pts = np.asarray(pts, float)
        return pts[:, 1] / 100.0, np.abs(pts[:, 0] - 1000.0) / 200.0

    def dist_to(self, cls, pts):
        pts = np.asarray(pts, float).reshape(-1, 2)
        out = np.full(len(pts), np.inf)
        ok = np.isfinite(pts).all(1)
        if cls == "rails":
            out[ok] = np.abs(pts[ok, 0] - 1030.0)
        elif cls == "stairs":
            out[ok] = np.maximum(0.0, 600.0 - pts[ok, 1])
        return out


def contacts(kp, box, cfg=CFG):
    torso, _ = F.torso_length(kp, box, KP_MIN)
    h = box[:, 3] - box[:, 1]
    g = Geom()
    return F.contact_features(kp, torso, h, lambda p: g.dist_to("rails", p), lambda p: g.dist_to("stairs", p), lambda p: F.np.zeros(len(p), bool), cfg, 10.0)


def test_torso_length_and_fallback():
    kp, box = person(T=2, torso=100)
    t, meas = F.torso_length(kp, box, KP_MIN)
    assert np.allclose(t, 100.0) and meas.all()
    kp[1, [F.L_HIP, F.R_HIP], 2] = 0.0
    t, meas = F.torso_length(kp, box, KP_MIN)
    assert t[1] == pytest.approx(0.3 * (box[1, 3] - box[1, 1])) and not meas[1]


def test_normalised_keypoints_invariant_to_translation_and_scale():
    kp, box = person(T=1, torso=100, x=1000)
    kp2, box2 = person(T=1, torso=200, x=1500, y=700)
    kp2[:, :, :2] = (kp[:, :, :2] - [1000, 500]) * 2 + [1500, 700]
    t1, _ = F.torso_length(kp, box, KP_MIN); t2, _ = F.torso_length(kp2, box2, KP_MIN)
    a, ca = F.normalised_keypoints(kp, box, t1, KP_MIN); b, cb = F.normalised_keypoints(kp2, box2, t2, KP_MIN)
    assert np.allclose(a, b, atol=1e-6) and np.allclose(ca, 0.9)
    kp[0, F.L_WR, 2] = 0.1
    a, ca = F.normalised_keypoints(kp, box, t1, KP_MIN)
    assert a[0, 2 * F.L_WR] == 0.0 and ca[0, F.L_WR] == pytest.approx(0.1)


def test_velocity_linear_motion():
    x = 5.0 * np.arange(10)
    v = F.velocity(x, fps=10.0, win=3)
    assert np.allclose(v[1:-1], 50.0) and np.isfinite(v).all()


def test_contact_states_distance_stationarity_and_upper_bound():
    kp, box = person(T=5, torso=100)
    kp[:, F.R_WR, 0] = 1030.0          # right wrist on the rail; left wrist 35 px off → 0.35 torso → contact at hand_frac 1.0, not at 0.3
    kp[:, [F.L_AN, F.R_AN], 1] = 700.0 # ankles below the stairs edge → on stairs (distance 0)
    c = contacts(kp, box)
    assert c["RH_contact"].all() and c["LF_contact"].all() and c["RF_contact"].all()
    assert c["contact_count"].max() == 4 and c["contact_upper"].max() == 4
    cfg = {**CFG, "contact": {**CFG["contact"], "hand_frac": 0.3}}
    c2 = contacts(kp, box, cfg)
    assert c2["LH_contact"].sum() == 0 and c2["contact_count"].max() == 3
    kp[:, F.R_WR, 1] = 600 + 200 * np.arange(5)          # right wrist moving 2,000 px/s = 6.25 body heights/s → not stationary
    c3 = contacts(kp, box)
    assert c3["RH_contact"][1:-1].sum() == 0 and c3["RH_speed"][2] > CFG["contact"]["stationary_bh_s"]
    kp[:, F.L_WR, 2] = 0.0                                 # hidden left wrist: counted in the upper bound only
    c4 = contacts(kp, box)
    assert c4["LH_hidden"].all() and (c4["contact_upper"] - c4["contact_count"] >= 1).all()


def test_facing_sign_convention():
    kp, box = person(T=1)
    torso, _ = F.torso_length(kp, box, KP_MIN)
    f = F.facing_features(kp, torso, np.array([0.0, 1.0]), CFG)        # shoulders L=(980,500) R=(1020,500): chest = (0, −1) → cos −1 vs ref (0, 1)
    assert f["chest_cos"][0] == pytest.approx(-1.0) and f["facing_out"][0] == 1.0 and f["facing_readable"][0] == 1.0
    kp2, _ = person(T=1, flip=True)
    f2 = F.facing_features(kp2, torso, np.array([0.0, 1.0]), CFG)
    assert f2["chest_cos"][0] == pytest.approx(1.0) and f2["facing_out"][0] == 0.0
    kp3, _ = person(T=1)
    kp3[0, [F.L_SH, R_SH := F.R_SH], 2] = 0.0; kp3[0, [F.L_HIP, F.R_HIP], 2] = 0.0
    f3 = F.facing_features(kp3, torso, np.array([0.0, 1.0]), CFG)
    assert f3["facing_readable"][0] == 0.0 and f3["chest_cos"][0] == 0.0


def test_kinematics_along_axis_and_airborne():
    T = 11
    kp, box = person(T=T, torso=100)
    dy = 10.0 * np.arange(T)                                           # hips move +100 px along the axis in 1 s = 1 axis unit/s
    kp[:, :, 1] += dy[:, None]; box[:, [1, 3]] += dy[:, None]
    torso, _ = F.torso_length(kp, box, KP_MIN)
    k = F.kinematic_features(kp, box, torso, Geom(), CFG, 10.0)
    h = box[0, 3] - box[0, 1]
    assert np.allclose(k["v_axis_bh"][2:-2], 100.0 / h, atol=1e-6) and np.allclose(k["descent_speed_bh"][2:-2], -100.0 / h, atol=1e-6)
    assert np.allclose(k["t_hip"], (600.0 + dy) / 100.0)
    c = contacts(kp, box)
    kin = {**k, "descent_speed_bh": np.full(T, 1.0), "v_known": np.ones(T)}
    c["feet_count"] = np.zeros(T); c["LF_hidden"] = np.zeros(T); c["RF_hidden"] = np.zeros(T)
    assert F.airborne(c, kin, CFG).all()
    c["RF_hidden"] = np.ones(T)
    assert not F.airborne(c, kin, CFG).any()


def test_context_bands():
    T = 4
    kin = {"t_feet": np.array([-0.5, 0.5, 0.9, 1.5]), "lat_feet": np.zeros(T)}
    contact = {"LF_on_stairs": np.zeros(T), "RF_on_stairs": np.zeros(T)}
    c = F.context_features(kin, contact, Geom(), CFG)
    assert c["on_ground"].tolist() == [1, 0, 0, 0] and c["on_steps"].tolist() == [0, 1, 0, 0] and c["at_door"].tolist() == [0, 0, 1, 0] and c["in_cab"].tolist() == [0, 0, 0, 1]


def test_summary_runs():
    assert longest_run(np.array([1, 1, 0, 1, 1, 1, 0])) == 3 and rising_edges(np.array([0, 1, 1, 0, 1])) == 2


def test_primary_selection_prefers_engine_primary_track():
    rows = []
    for s in range(10):
        rows.append({"slot_idx": s, "person_idx": 0, "track_id": 7, "x0": 0, "y0": 0, "x1": 100, "y1": 300, "det_score": 0.9})
        rows.append({"slot_idx": s, "person_idx": 1, "track_id": 3, "x0": 500, "y0": 0, "x1": 650, "y1": 400, "det_score": 0.9})
    persons = pd.DataFrame(rows)
    eng = pd.DataFrame([{"slot_idx": s, "person_index": 0, "is_primary": True, "ctx_ON_STEPS": 1, "ctx_AT_DOOR": 0, "ctx_APPROACHING": 0} for s in range(10)] +
                       [{"slot_idx": s, "person_index": 1, "is_primary": False, "ctx_ON_STEPS": 0, "ctx_AT_DOOR": 0, "ctx_APPROACHING": 0} for s in range(10)])
    assign, summ = select_primary(persons, eng, 0, 9)
    assert summ["primary_track_id"] == 7 and (assign["person_idx"] == 0).all() and summ["n_track_switches"] == 0 and summ["n_persons_max"] == 2
    assign2, summ2 = select_primary(persons, eng, 0, 9, preferred_tracks={3})
    assert summ2["primary_track_id"] == 3 and (assign2["person_idx"] == 1).all()
    persons2 = persons[~((persons["slot_idx"] == 5) & (persons["track_id"] == 7))]      # primary track missing at slot 5 → fallback + switch flag
    assign3, summ3 = select_primary(persons2, eng, 0, 9)
    assert summ3["n_track_switches"] == 1 and bool(assign3.loc[assign3["slot_idx"] == 5, "track_switch"].iloc[0])


def test_engine_block_layout():
    eng = pd.DataFrame([{"slot_idx": 1, "person_index": 0, "is_primary": True, "engine_risk": "HIGH", "rule_fired": "R3_torso_away", "ctx_ON_STEPS": 1.0, "contact_LH": 1.0, "contact_RH": 0.0, "contact_LF": 1.0, "contact_RF": 1.0}])
    assign = pd.DataFrame([{"slot_idx": 1, "person_idx": 0}])
    X = engine_channels(eng, assign, np.array([0, 1, 2]))
    ci = {c: i for i, c in enumerate(ENG)}
    assert X.shape == (3, len(ENG)) and X[1, ci["eng_available"]] == 1 and X[0].sum() == 0 and X[2].sum() == 0
    assert X[1, ci["eng_risk_HIGH"]] == 1 and X[1, ci["eng_risk_ordinal"]] == 2 and X[1, ci["eng_rule_R3_torso_away"]] == 1 and X[1, ci["eng_n_contacts"]] == 3
