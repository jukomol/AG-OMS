"""Threshold-independent measurements of one frame.

``measure_frame`` turns a ``FramePerceptionInput`` into one ``PersonMeasure`` per person: torso scale, per-limb
support distances (direct and via the occlusion fallback), joint flexions, chest / head directions, structure
overlaps and the position along the climbing axis. Decisions (contacts, context, risk) are made from these numbers
by the evaluators with the configured thresholds, so a threshold grid search re-uses one measurement pass.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from cabaccess.rules.kinematics import L_AN, L_HIP, L_SH, LIMB_JOINTS, R_AN, R_HIP, R_SH, MaskField, flexion, head_facing, midpoint, polygon_mask, segment_samples, torso_facing, torso_length, usable
from cabaccess.schemas.perception import DerivedZones, FramePerceptionInput

HANDS, FEET = ("LH", "RH"), ("LF", "RF")
LIMBS = HANDS + FEET


@dataclass
class LimbMeasure:
    kp_conf: float                       # confidence of the end joint (wrist / ankle)
    end_xy: tuple[float, float] | None   # end joint position when usable
    dist: float                          # direct distance to the nearest valid support ÷ torso (inf if unknown)
    support: str | None                  # name of that support
    dist_stairs: float = math.inf        # feet: distance to stairs only ÷ torso
    fb_dist: float = math.inf            # occlusion fallback: inferred contact point → support ÷ torso
    fb_support: str | None = None
    fb_flex_deg: float = math.nan        # feet fallback: knee (or hip) flexion in degrees
    fb_conf: float = 0.0                 # confidence of the joints the fallback used
    hidden_dist: float = math.inf        # feet, leg fully hidden (no ankle, no knee): box-bottom point → stairs ÷ torso
    flex: float = math.nan               # elbow / knee flexion (rad), NaN if not computable
    in_door: bool = False                # hands: wrist inside the door/cab zone


@dataclass
class PersonMeasure:
    index: int
    box: tuple[float, float, float, float]
    torso: float
    torso_measured: bool
    limbs: dict[str, LimbMeasure]
    chest: np.ndarray | None             # unit chest direction (image)
    frontality: float
    head: np.ndarray | None
    overlap: dict[str, float]            # box fraction over stairs / railings / door / ground
    door_cover: float                    # fraction of the door zone covered by the box
    t_feet: float | None                 # feet position along the climbing axis (0 ground end, 1 cab end)
    lat_feet: float | None               # feet lateral offset from the axis ÷ stairs half-width (per-camera footprint)
    feet_from_kp: bool
    com: np.ndarray | None               # hip midpoint (centre-of-mass proxy)
    grip: dict[str, float] = field(default_factory=dict)
    camera_id: str = ""
    axis_len: float | None = None        # stairs length along the climbing axis (px), for "height above lowest step"

    @property
    def height(self) -> float:
        return max(self.box[3] - self.box[1], 1.0)


def _class_masks(frame: FramePerceptionInput) -> dict[str, np.ndarray]:
    """Union mask per machinery class, each instance decoded once (RLE / polygon → bool)."""
    H, W = frame.image_size
    out: dict[str, np.ndarray] = {}
    for s in frame.machinery:
        b = s.to_binary(H, W)
        out[s.cls] = b if s.cls not in out else (out[s.cls] | b)
    return out


def _union(masks: dict[str, np.ndarray], classes: tuple[str, ...]) -> np.ndarray | None:
    m = None
    for c in classes:
        if c in masks:
            m = masks[c] if m is None else (m | masks[c])
    return m


def climb_t(z: DerivedZones | None, p: np.ndarray) -> float | None:
    if z is None or z.climb_axis is None or z.s_cab is None or z.s_ground is None:
        return None
    s = float((p - np.asarray(z.climb_center)) @ np.asarray(z.climb_axis))
    return (s - z.s_ground) / max(z.s_cab - z.s_ground, 1e-6)


def climb_lat(z: DerivedZones | None, p: np.ndarray) -> float | None:
    if z is None or z.climb_axis is None or not z.half_width:
        return None
    u = np.asarray(z.climb_axis, float)
    return float(abs((p - np.asarray(z.climb_center)) @ np.array([-u[1], u[0]]))) / z.half_width


def measure_frame(frame: FramePerceptionInput, kp_min: float = 0.3, reach_tolerance: float = 1.2) -> list[PersonMeasure]:
    H, W = frame.image_size
    cm = _class_masks(frame)
    stairs = cm.get("stairs")
    rails = {c: cm.get(c) for c in ("left_railing", "right_railing")}
    rail_any = _union(cm, ("left_railing", "right_railing"))
    z = frame.zones
    door = polygon_mask(z.door_zone, (H, W)) if z else None
    ground = polygon_mask(z.ground_zone, (H, W)) if z else None
    door_area = float(door.sum()) if door is not None else 0.0
    out = []
    for i, p in enumerate(frame.persons):
        kp = p.keypoints.array                       # (17, 3)
        box = p.box.xyxy
        torso, measured = torso_length(kp, box, kp_min)
        margin = 2.5 * torso + 50
        f_st = MaskField.build(stairs, box, margin)
        f_rl = {c: MaskField.build(m, box, margin) for c, m in rails.items()}
        f_ra = MaskField.build(rail_any, box, margin)
        f_dr = MaskField.build(door, box, margin)
        f_gr = MaskField.build(ground, box, margin)
        limbs = {}
        for limb in LIMBS:
            end, mid, root = LIMB_JOINTS[limb]
            lm = LimbMeasure(kp_conf=float(kp[end, 2]), end_xy=None, dist=math.inf, support=None,
                             flex=flexion(kp, end, mid, root, kp_min))
            if limb in HANDS:
                fields = {c: f for c, f in f_rl.items()}
            else:
                fields = {"stairs": f_st, "ground_zone": f_gr}
            if usable(kp, end, kp_min):
                pt = kp[end, :2]
                lm.end_xy = (float(pt[0]), float(pt[1]))
                ds = {c: float(f.at(pt)[0]) / torso for c, f in fields.items()}
                lm.support = min(ds, key=ds.get)
                lm.dist = ds[lm.support]
                if limb in FEET:
                    lm.dist_stairs = ds["stairs"]
                else:
                    lm.in_door = bool(np.isfinite(f_dr.at(pt)[0]) and f_dr.at(pt)[0] == 0)
            _fallback(lm, limb, kp, kp_min, torso, fields, reach_tolerance)
            if limb in FEET and not usable(kp, end, kp_min) and not usable(kp, mid, kp_min):
                bottom = np.array([(box[0] + box[2]) / 2, box[3]])
                lm.hidden_dist = float(f_st.at(bottom)[0]) / torso
            limbs[limb] = lm
        chest, front = torso_facing(kp, torso, kp_min)
        ank = [kp[j, :2] for j in (L_AN, R_AN) if usable(kp, j, kp_min)]
        feet = np.mean(ank, axis=0) if ank else np.array([(box[0] + box[2]) / 2, box[3]])
        out.append(PersonMeasure(
            index=i, box=box, torso=torso, torso_measured=measured, limbs=limbs, chest=chest, frontality=front,
            head=head_facing(kp, kp_min),
            overlap={"stairs": f_st.box_overlap(box), "railings": f_ra.box_overlap(box),
                     "door": f_dr.box_overlap(box), "ground": f_gr.box_overlap(box)},
            door_cover=(f_dr.box_overlap(box) * (box[2] - box[0]) * (box[3] - box[1]) / door_area) if door_area else 0.0,
            t_feet=climb_t(z, feet), lat_feet=climb_lat(z, feet), feet_from_kp=bool(ank), com=midpoint(kp, L_HIP, R_HIP, kp_min),
            grip=dict(p.grip or {}), camera_id=frame.camera_id,
            axis_len=(z.s_cab - z.s_ground) if (z and z.s_cab is not None and z.s_ground is not None) else None))
    return out


def _fallback(lm: LimbMeasure, limb: str, kp: np.ndarray, kp_min: float, torso: float,
              fields: dict[str, MaskField], reach_tolerance: float) -> None:
    """Kinematic fallback when the end joint is not usable (used by ``ContactPointEvaluator``).

    Foot: needs a usable knee and hip. The ankle is placed one thigh length beyond the knee along the hip→knee
    direction bent toward the torso axis (or at the low-confidence ankle if it has coordinates); flexion = knee
    flexion if the ankle has coordinates, else the angle between thigh and torso axis (hip flexion).
    Hand: needs a usable elbow. Direction = elbow→(low-confidence) wrist if the wrist has coordinates, else the upper
    arm continued (shoulder→elbow); reach = tolerance × forearm (or upper-arm) length. ``fb_dist`` = closest
    approach of that segment to a railing.
    """
    end, mid, root = LIMB_JOINTS[limb]
    if usable(kp, end, kp_min) or not usable(kp, mid, kp_min) or not usable(kp, root, kp_min):
        return
    pm, pr = kp[mid, :2], kp[root, :2]
    has_end_xy = kp[end, 2] > 0 or (kp[end, 0] != 0 or kp[end, 1] != 0)
    seg = float(np.linalg.norm(pm - pr))
    if seg < 1e-6:
        return
    if limb in FEET:
        sh = midpoint(kp, L_SH, R_SH, kp_min)
        hp = midpoint(kp, L_HIP, R_HIP, kp_min)
        down = (hp - sh) / max(np.linalg.norm(hp - sh), 1e-6) if (sh is not None and hp is not None) else np.array([0.0, 1.0])
        thigh = (pm - pr) / seg
        if has_end_xy and kp[end, 2] > 0:
            ankle = kp[end, :2]
            lm.fb_flex_deg = math.degrees(math.pi - _angle(pr - pm, ankle - pm))
        else:
            ankle = pm + seg * down
            lm.fb_flex_deg = math.degrees(_angle(thigh, down))
        ds = {c: float(f.at(ankle)[0]) / torso for c, f in fields.items()}
        lm.fb_support = min(ds, key=ds.get)
        lm.fb_dist = ds[lm.fb_support]
        lm.fb_conf = float(min(kp[mid, 2], kp[root, 2]))
    else:
        if kp[end, 2] > 0:
            d = kp[end, :2] - pm
            reach = float(np.linalg.norm(d))
        else:
            d, reach = pm - pr, seg
        n = float(np.linalg.norm(d))
        if n < 1e-6:
            return
        pts = segment_samples(pm, d / n, reach_tolerance * max(reach, 1.0))
        ds = {c: float(f.at(pts).min()) / torso for c, f in fields.items()}
        lm.fb_support = min(ds, key=ds.get)
        lm.fb_dist = ds[lm.fb_support]
        lm.fb_conf = float(min(kp[mid, 2], kp[root, 2]))


def _angle(u: np.ndarray, v: np.ndarray) -> float:
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-6 or nv < 1e-6:
        return 0.0
    return float(math.acos(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0)))
