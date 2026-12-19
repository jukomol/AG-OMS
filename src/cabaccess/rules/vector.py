"""``FeatureVectorBuilder``: the 41-dim static vector (fixed layout).

All values in [0, 1], never NaN. Sentinels when a value cannot be computed: distance 1, angle 0.5, contact
confidence 0, occlusion flag 1; facing components and other continuous values without a defined sentinel use 0.5
(neutral), recorded in the schema.
"""

from __future__ import annotations

import math

import numpy as np

from cabaccess.rules.evaluators import PersonDecision
from cabaccess.rules.measure import HANDS, LIMBS, PersonMeasure
from cabaccess.schemas.verdict import ContextState

FEATURE_NAMES: tuple[str, ...] = (
    "contact_LH", "contact_RH", "contact_LF", "contact_RF",                                  # 0–3
    "facing_x", "facing_y", "cab_alignment",                                                   # 4–6
    "support_dist_LH", "support_dist_RH", "support_dist_LF", "support_dist_RF",               # 7–10
    "flex_L_elbow", "flex_R_elbow", "flex_L_knee", "flex_R_knee",                             # 11–14
    "occluded_LH", "occluded_RH", "occluded_LF", "occluded_RF",                               # 15–18
    "overlap_stairs", "overlap_railings", "overlap_door_zone", "overlap_ground_zone",         # 19–22
    "grip_L", "grip_R",                                                                        # 23–24
    "contact_conf_LH", "contact_conf_RH", "contact_conf_LF", "contact_conf_RF",               # 25–28 †
    "ctx_ON_GROUND", "ctx_APPROACHING", "ctx_ON_STEPS", "ctx_AT_DOOR", "ctx_IN_CAB",          # 29–33
    "door_open_score", "door_zone_cover", "hand_in_door_zone",                                # 34–36
    "com_support_margin", "height_above_lowest_step", "head_torso_agreement", "heuristic_confidence",  # 37–40
)
assert len(FEATURE_NAMES) == 41
CTX_ORDER = (ContextState.ON_GROUND, ContextState.APPROACHING, ContextState.ON_STEPS, ContextState.AT_DOOR,
             ContextState.IN_CAB)


def _c01(x: float) -> float:
    return float(min(max(x, 0.0), 1.0))


class FeatureVectorBuilder:
    @staticmethod
    def build(m: PersonMeasure, d: PersonDecision, ref: np.ndarray, door_open: float | None) -> np.ndarray:
        """(41,) float32 vector for one person."""
        v = np.zeros(41, np.float32)
        con = {c.limb.value: c for c in d.contacts}
        for i, limb in enumerate(LIMBS):
            c = con[limb]
            v[i] = float(c.in_contact)
            v[7 + i] = _c01(c.distance_norm)
            v[15 + i] = float(c.occluded)
            v[25 + i] = _c01(c.confidence)
        # facing in the reference frame: x = along the reference (toward the machine), y = across it
        if m.chest is not None and m.frontality > 0:
            across = np.array([-ref[1], ref[0]])
            v[4], v[5] = (float(m.chest @ ref) + 1) / 2, (float(m.chest @ across) + 1) / 2
            v[6] = math.acos(float(np.clip(m.chest @ ref, -1, 1))) / math.pi
        else:
            v[4] = v[5] = v[6] = 0.5
        for i, limb in enumerate(("LH", "RH", "LF", "RF")):
            f = m.limbs[limb].flex
            v[11 + i] = 0.5 if math.isnan(f) else _c01(f / math.pi)
        v[19], v[20], v[21], v[22] = (_c01(m.overlap[k]) for k in ("stairs", "railings", "door", "ground"))
        v[23], v[24] = _c01(m.grip.get("LH", 0.0)), _c01(m.grip.get("RH", 0.0))
        for i, s in enumerate(CTX_ORDER):
            v[29 + i] = float(d.context is s)
        v[34] = 0.5 if door_open is None else _c01(door_open)
        v[35] = _c01(m.door_cover)
        v[36] = float(any(m.limbs[h].in_door for h in HANDS))
        v[37] = _com_margin(m, d)
        v[38] = 0.5 if (m.t_feet is None or not m.axis_len) else _c01(max(m.t_feet, 0.0) * m.axis_len / m.height)
        if m.head is not None and m.chest is not None:
            v[39] = (float(np.clip(m.head @ m.chest, -1, 1)) + 1) / 2
        else:
            v[39] = 0.5
        v[40] = _c01(d.heuristic_confidence)
        assert np.all(np.isfinite(v)) and v.min() >= 0 and v.max() <= 1, "vector out of bounds"
        return v


def _com_margin(m: PersonMeasure, d: PersonDecision) -> float:
    """Signed distance of the hip midpoint to the support polygon of the in-contact limbs ÷ torso → [0, 1]
    ((clip(margin, −1, 1) + 1) / 2; inside = positive). 0.5 when undefined (no hip midpoint or no contact)."""
    pts = [m.limbs[c.limb.value].end_xy for c in d.contacts if c.in_contact and m.limbs[c.limb.value].end_xy]
    if m.com is None or not pts:
        return 0.5
    P = np.asarray(pts, float)
    if len(P) >= 3:
        import cv2

        hull = cv2.convexHull(P.astype(np.float32))
        signed = cv2.pointPolygonTest(hull, (float(m.com[0]), float(m.com[1])), True)
    else:
        if len(P) == 1:
            dist = float(np.linalg.norm(m.com - P[0]))
        else:
            a, b = P[0], P[1]
            t = np.clip(np.dot(m.com - a, b - a) / max(np.dot(b - a, b - a), 1e-9), 0, 1)
            dist = float(np.linalg.norm(m.com - (a + t * (b - a))))
        signed = -dist
    return _c01((max(min(signed / m.torso, 1.0), -1.0) + 1) / 2)
