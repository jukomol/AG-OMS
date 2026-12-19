"""Decision modules of the static engine: contacts, context state, facing, risk.

Every function is pure: the same ``PersonMeasure`` and thresholds give the same decision.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from cabaccess.rules.config import EngineConfig
from cabaccess.rules.measure import FEET, HANDS, LIMBS, PersonMeasure
from cabaccess.schemas.verdict import ContextState, Limb, LimbContact, RiskLevel

OFF_STRUCTURE = (ContextState.ON_GROUND, ContextState.APPROACHING, ContextState.IN_CAB)


@dataclass(frozen=True)
class Thresholds:
    """The tunable subset of ``EngineConfig`` (flat, hashable; one grid point)."""

    hand_frac: float
    foot_frac: float
    torso_tau: float
    head_tau: float
    t_door: float
    t_cab: float
    approach_frac: float
    grip_conf: float
    t_ground: float = 0.0
    lat_max: float = 1.5
    foot_hidden: str = "none"          # none | box_bottom (leg fully hidden and box bottom on the stairs → contact)
    kp_min: float = 0.3
    min_frontality: float = 0.2
    knee_flex_min_deg: float = 20.0
    fallback: bool = True
    grip_enabled: bool = True

    @classmethod
    def from_config(cls, c: EngineConfig) -> Thresholds:
        return cls(hand_frac=c.contact.hand_frac, foot_frac=c.contact.foot_frac, torso_tau=c.facing.torso_tau,
                   head_tau=c.facing.head_tau, t_door=c.context.t_door, t_cab=c.context.t_cab,
                   approach_frac=c.context.approach_frac, grip_conf=c.grip.conf, t_ground=c.context.t_ground,
                   lat_max=c.context.lat_max,
                   foot_hidden=c.contact.foot_hidden, kp_min=c.kp_min,
                   min_frontality=c.facing.min_frontality, knee_flex_min_deg=c.contact.knee_flex_min_deg,
                   fallback=c.contact.fallback, grip_enabled=c.grip.enabled)


class ContactPointEvaluator:
    """Four candidate contacts. Direct: end joint within frac × torso of a valid support. Fallback (end joint below
    ``kp_min``): foot = knee flexed and the inferred ankle on a support; hand = forearm pointing at a railing within
    reach. A gripping hand is never a contact."""

    @staticmethod
    def evaluate(m: PersonMeasure, th: Thresholds) -> list[LimbContact]:
        out = []
        for limb in LIMBS:
            lm = m.limbs[limb]
            frac = th.hand_frac if limb in HANDS else th.foot_frac
            grip = th.grip_enabled and m.grip.get(limb, 0.0) >= th.grip_conf if limb in HANDS else False
            if lm.kp_conf >= th.kp_min and math.isfinite(lm.dist):
                ok = lm.dist <= frac
                conf = lm.kp_conf * min(abs(lm.dist - frac) / frac, 1.0)
                c = LimbContact(limb=Limb(limb), in_contact=ok and not grip, occluded=False, confidence=conf,
                                support=lm.support, distance_norm=min(lm.dist, 1.0), gripping_object=grip)
            elif lm.kp_conf >= th.kp_min:                     # visible but no support anywhere near
                c = LimbContact(limb=Limb(limb), in_contact=False, occluded=False, confidence=lm.kp_conf,
                                support=None, distance_norm=1.0, gripping_object=grip)
            elif th.fallback and math.isfinite(lm.fb_dist):
                ok = lm.fb_dist <= frac
                if limb in FEET:
                    ok = ok and (lm.fb_flex_deg >= th.knee_flex_min_deg)
                conf = 0.5 * lm.fb_conf * min(abs(lm.fb_dist - frac) / frac, 1.0)
                c = LimbContact(limb=Limb(limb), in_contact=ok and not grip, occluded=True, confidence=conf,
                                support=lm.fb_support, distance_norm=min(lm.fb_dist, 1.0), gripping_object=grip)
            elif limb in FEET and th.foot_hidden == "box_bottom" and math.isfinite(lm.hidden_dist):
                ok = lm.hidden_dist <= frac                   # whole leg hidden, person's lowest point on the stairs
                c = LimbContact(limb=Limb(limb), in_contact=ok, occluded=True, confidence=0.0 if not ok else 0.25,
                                support="stairs", distance_norm=min(lm.hidden_dist, 1.0), gripping_object=False)
            else:                                             # sentinels: distance 1, confidence 0, flag 1
                c = LimbContact(limb=Limb(limb), in_contact=False, occluded=True, confidence=0.0, support=None,
                                distance_norm=1.0, gripping_object=grip)
            out.append(c)
        return out


def facing_cos(direction: np.ndarray | None, ref: np.ndarray) -> float | None:
    return None if direction is None else float(np.clip(direction @ ref, -1.0, 1.0))


class ContextStateClassifier:
    """Observable state from the feet position along the climbing axis (t: 0 = ground end, 1 = cab end of the stairs)
    and the structure distances.

    IN_CAB: feet beyond ``t_cab`` and not on the stairs. AT_DOOR: feet beyond ``t_door`` on/over the structure.
    ON_STEPS: a foot on the stairs (direct or fallback), or the feet point inside the per-camera stairs footprint
    (``t_ground`` ≤ t < ``t_door`` and lateral offset ≤ ``lat_max`` half-widths; the per-image stairs masks
    are modal, cut where a body covers the step, so a person standing on it barely overlaps them). APPROACHING: off the stairs but a hand or foot within ``approach_frac`` × torso of the structure.
    ON_GROUND otherwise. Never ascending vs descending."""

    @staticmethod
    def classify(m: PersonMeasure, contacts: list[LimbContact], th: Thresholds) -> ContextState:
        feet_on_stairs = any(c.in_contact and c.support == "stairs" for c in contacts if c.limb.value in FEET)
        t = m.t_feet
        in_band = m.lat_feet is not None and m.lat_feet <= th.lat_max
        if t is not None and t > th.t_cab and not feet_on_stairs:
            return ContextState.IN_CAB
        if t is not None and t >= th.t_door and (feet_on_stairs or in_band or m.overlap["door"] > 0):
            return ContextState.AT_DOOR
        if feet_on_stairs:
            return ContextState.ON_STEPS
        if t is not None and th.t_ground <= t < th.t_door and (in_band or m.overlap["stairs"] > 0.02):
            return ContextState.ON_STEPS
        near = [m.limbs[h].dist for h in HANDS] + [m.limbs[f].dist_stairs for f in FEET]
        near += [m.limbs[x].fb_dist for x in HANDS]
        if min(near) <= th.approach_frac:
            return ContextState.APPROACHING
        return ContextState.ON_GROUND


@dataclass
class PersonDecision:
    risk: RiskLevel
    context: ContextState
    rule: str
    contacts: list[LimbContact]
    n_contacts: int
    torso_cos: float | None
    head_cos: float | None
    heuristic_confidence: float


class RiskEvaluator:
    """Risk rules, first match wins."""

    @staticmethod
    def evaluate(m: PersonMeasure, ref: np.ndarray, th: Thresholds, off_structure_risk: RiskLevel = RiskLevel.LOW
                 ) -> PersonDecision:
        contacts = ContactPointEvaluator.evaluate(m, th)
        n = sum(c.in_contact for c in contacts)
        ctx = ContextStateClassifier.classify(m, contacts, th)
        tc = facing_cos(m.chest, ref) if m.frontality >= th.min_frontality else None
        hc = facing_cos(m.head, ref)
        fac_cert = abs(tc) * m.frontality if tc is not None else 0.0
        hconf = float(np.clip(0.5 * fac_cert + 0.5 * np.mean([c.confidence for c in contacts]), 0.0, 1.0))
        if ctx in OFF_STRUCTURE:
            risk, rule = off_structure_risk, "R2_off_structure"
        elif tc is not None and tc < -th.torso_tau:
            risk, rule = RiskLevel.HIGH, "R3_torso_away"
        elif tc is not None and tc > th.torso_tau and hc is not None and hc < -th.head_tau:
            risk, rule = RiskLevel.MEDIUM, "R4_head_away"
        elif n < 3:
            risk, rule = RiskLevel.MEDIUM, "R5_lt3_contacts"
        else:
            risk, rule = RiskLevel.LOW, "R6_compliant"
        return PersonDecision(risk, ctx, rule, contacts, n, tc, hc, hconf)


def primary_operator(measures: list[PersonMeasure]) -> int | None:
    """Index of the person whose box overlaps stairs, railings and the door/cab zone most (ties: larger box)."""
    if not measures:
        return None
    key = [(m.overlap["stairs"] + m.overlap["railings"] + m.overlap["door"], m.height) for m in measures]
    return int(max(range(len(measures)), key=lambda i: key[i]))
