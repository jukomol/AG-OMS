"""The rule engine's per-frame outputs as input features (never as a gate), read from its per-frame pass
``data/processed/raw_engine/<sequence>.parquet`` (frozen engine on the same perception output) for the selected
person of each slot. Slots without an engine row (frames filled from the perception training images, undecoded
frames) get zeros and ``engine_available = 0``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cabaccess.paths import DATA

SRC = DATA / "processed" / "raw_engine"
RISKS = ("LOW", "MEDIUM", "HIGH")
RULES = ("R1_no_person", "R2_off_structure", "R3_torso_away", "R4_head_away", "R5_lt3_contacts", "R6_compliant")
CTX = ("ctx_ON_GROUND", "ctx_APPROACHING", "ctx_ON_STEPS", "ctx_AT_DOOR", "ctx_IN_CAB")
NUMERIC = ("heuristic_confidence", "visible_limb_fraction", "contact_LH", "contact_RH", "contact_LF", "contact_RF", "facing_x", "facing_y", "cab_alignment",
           "support_dist_LH", "support_dist_RH", "support_dist_LF", "support_dist_RF", "occluded_LH", "occluded_RH", "occluded_LF", "occluded_RF",
           "overlap_stairs", "overlap_railings", "overlap_door_zone", "overlap_ground_zone", "grip_L", "grip_R", "contact_conf_LH", "contact_conf_RH",
           "contact_conf_LF", "contact_conf_RF", "door_open_score", "door_zone_cover", "hand_in_door_zone", "com_support_margin", "height_above_lowest_step", "head_torso_agreement")
CHANNELS = ["eng_available", "eng_is_primary", "eng_n_contacts", "eng_risk_ordinal"] + [f"eng_risk_{r}" for r in RISKS] + [f"eng_rule_{r}" for r in RULES] + [f"eng_{c}" for c in CTX] + [f"eng_{c}" for c in NUMERIC]


def load_engine(sequence_id: str) -> pd.DataFrame:
    f = SRC / f"{sequence_id}.parquet"
    return pd.read_parquet(f) if f.exists() else pd.DataFrame(columns=["slot_idx", "person_index"])


def engine_channels(engine: pd.DataFrame, assign: pd.DataFrame, slots: np.ndarray) -> np.ndarray:
    """[T, len(CHANNELS)] for the unit's slots given the per-slot person assignment."""
    T = len(slots)
    out = np.zeros((T, len(CHANNELS)), np.float32)
    if engine.empty or assign.empty:
        return out
    e = engine.merge(assign[["slot_idx", "person_idx"]].rename(columns={"person_idx": "person_index"}), on=["slot_idx", "person_index"], how="inner").set_index("slot_idx")
    pos = {s: i for i, s in enumerate(slots)}
    ci = {c: i for i, c in enumerate(CHANNELS)}
    for s, r in e.iterrows():
        if s not in pos:
            continue
        i = pos[s]
        out[i, ci["eng_available"]] = 1.0
        out[i, ci["eng_is_primary"]] = float(bool(r.get("is_primary", False)))
        risk = str(r.get("engine_risk", ""))
        if risk in RISKS:
            out[i, ci[f"eng_risk_{risk}"]] = 1.0
            out[i, ci["eng_risk_ordinal"]] = float(RISKS.index(risk))
        rule = str(r.get("rule_fired", ""))
        if rule in RULES:
            out[i, ci[f"eng_rule_{rule}"]] = 1.0
        for c in CTX:
            v = r.get(c, 0.0)
            out[i, ci[f"eng_{c}"]] = float(v) if pd.notna(v) else 0.0
        nc = 0.0
        for c in NUMERIC:
            v = r.get(c, np.nan)
            out[i, ci[f"eng_{c}"]] = float(v) if pd.notna(v) else 0.0
            if c.startswith("contact_") and not c.startswith("contact_conf") and pd.notna(v):
                nc += float(v)
        out[i, ci["eng_n_contacts"]] = nc
    return out
