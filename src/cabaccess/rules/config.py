"""Pydantic schema of the frozen rule-engine configuration (``configs/rule_engine.yaml``)."""

from __future__ import annotations

from pydantic import Field

from cabaccess.config import StrictModel


class ContactCfg(StrictModel):
    hand_frac: float = Field(gt=0)
    foot_frac: float = Field(gt=0)
    fallback: bool = True
    knee_flex_min_deg: float = Field(20.0, ge=0, le=180)
    reach_tolerance: float = Field(1.2, gt=0)
    foot_hidden: str = Field("none", pattern="^(none|box_bottom)$")


class FacingCfg(StrictModel):
    torso_tau: float = Field(ge=-1, le=1.5)
    head_tau: float = Field(ge=-1, le=1.5)
    min_frontality: float = Field(0.2, ge=0, le=1)
    reference: str = Field("calibrated", pattern="^(calibrated|zones)$")


class ContextCfg(StrictModel):
    t_door: float
    t_cab: float
    t_ground: float = 0.0
    lat_max: float = 1.5
    approach_frac: float = Field(gt=0)


class GripCfg(StrictModel):
    enabled: bool = True
    conf: float = Field(ge=0, le=1.5)
    crop_frac: float = 0.25
    crop_min: int = 96
    prompts: list[str]
    weights: str


class RulesCfg(StrictModel):
    person_off_structure_risk: str = "LOW"
    d1_no_person_as: str = "LOW"


class EngineConfig(StrictModel):
    kp_min: float = Field(0.3, gt=0, le=1)
    contact: ContactCfg
    facing: FacingCfg
    context: ContextCfg
    grip: GripCfg
    rules: RulesCfg
    grid: dict[str, list[float | str]] = Field(default_factory=dict)
    seed: int = 20261007
    # per-camera facing reference (unit vectors), filled by calibration and frozen with the thresholds
    facing_reference: dict[str, tuple[float, float]] = Field(default_factory=dict)

