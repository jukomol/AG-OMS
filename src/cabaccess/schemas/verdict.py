"""Per-frame verdict payloads: SafetyVerdict, FeatureVector41, FinalVerdict."""

from __future__ import annotations

import math
from enum import Enum

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

FEATURE_DIM = 41


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    NOT_APPLICABLE = "NOT_APPLICABLE"

    @property
    def severity(self) -> int:
        """Ordering used for "frame verdict = highest risk" (NOT_APPLICABLE lowest)."""
        return {"NOT_APPLICABLE": -1, "LOW": 0, "MEDIUM": 1, "HIGH": 2}[self.value]


PERSON_RISKS: tuple[RiskLevel, ...] = (RiskLevel.LOW, RiskLevel.MEDIUM, RiskLevel.HIGH)


class ContextState(str, Enum):
    """Observable engine states (never ascending vs descending)."""

    NO_PERSON = "NO_PERSON"
    ON_GROUND = "ON_GROUND"
    APPROACHING = "APPROACHING"
    ON_STEPS = "ON_STEPS"
    AT_DOOR = "AT_DOOR"
    IN_CAB = "IN_CAB"


class Limb(str, Enum):
    LH = "LH"
    RH = "RH"
    LF = "LF"
    RF = "RF"


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FeatureVector41(_Base):
    """The 41-dim static feature vector (fixed layout)."""

    values: list[float]

    @field_validator("values")
    @classmethod
    def _check(cls, v: list[float]) -> list[float]:
        if len(v) != FEATURE_DIM:
            raise ValueError(f"expected {FEATURE_DIM} values, got {len(v)}")
        for i, x in enumerate(v):
            if not math.isfinite(x):
                raise ValueError(f"index {i} is not finite")
            if not (0.0 <= x <= 1.0):
                raise ValueError(f"index {i}={x} outside [0, 1]")
        return v

    @property
    def array(self) -> np.ndarray:
        return np.asarray(self.values, dtype=np.float32)

    @classmethod
    def from_array(cls, arr: np.ndarray) -> FeatureVector41:
        return cls(values=[float(x) for x in np.asarray(arr).reshape(-1)])


class LimbContact(_Base):
    limb: Limb
    in_contact: bool
    occluded: bool = False            # inferred by the kinematic fallback
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    support: str | None = None        # e.g. "left_railing", "stairs", "ground_zone"
    distance_norm: float = Field(1.0, ge=0.0, le=1.0)  # ÷ torso length, clipped at 1
    gripping_object: bool = False


class PersonVerdict(_Base):
    person_index: int
    track_id: int | None = None
    risk: RiskLevel
    context_state: ContextState
    rule_fired: str
    contacts: list[LimbContact] = Field(default_factory=list)
    grip_scores: dict[str, float] = Field(default_factory=dict)  # {"LH": s, "RH": s}
    vector: FeatureVector41 | None = None
    heuristic_confidence: float = Field(0.0, ge=0.0, le=1.0)


class SafetyVerdict(_Base):
    """Output of ``DeterministicSafetyEngine.evaluate`` for one frame."""

    frame_id: str
    camera_id: str
    risk: RiskLevel
    context_state: ContextState
    rule_fired: str
    persons: list[PersonVerdict] = Field(default_factory=list)
    primary_person_index: int | None = None
    vector: FeatureVector41 | None = None  # primary operator's vector; None without a person
    heuristic_confidence: float = Field(0.0, ge=0.0, le=1.0)
    engine_version: str = "static"

    @model_validator(mode="after")
    def _consistency(self) -> SafetyVerdict:
        if self.risk is RiskLevel.NOT_APPLICABLE and self.context_state is ContextState.NO_PERSON:
            if self.vector is not None:
                raise ValueError("no person -> no vector")
        if self.persons:
            top = max(p.risk.severity for p in self.persons)
            if self.risk.severity != top:
                raise ValueError("frame risk must equal the highest person risk")
        return self


class FinalVerdict(_Base):
    """Per-frame final verdict carried into the temporal layer."""

    camera_id: str
    group_id: str
    sequence_id: str
    track_id: int | None = None
    frame_idx: int
    timestamp: float
    engine_state: ContextState
    final_risk: RiskLevel
    step6_probs: dict[str, float] | None = None   # {"LOW", "MEDIUM", "HIGH"}; None without a person
    engine_risk: RiskLevel
    rule_fired: str
    override: bool
    perception_version: str
    step6_version: str | None = None
    config_version: str

    @model_validator(mode="after")
    def _probs(self) -> FinalVerdict:
        if self.step6_probs is not None:
            if set(self.step6_probs) != {"LOW", "MEDIUM", "HIGH"}:
                raise ValueError("step6_probs keys must be LOW, MEDIUM, HIGH")
            if abs(sum(self.step6_probs.values()) - 1.0) > 1e-6:
                raise ValueError("step6_probs must sum to 1")
            if any(not (0.0 <= p <= 1.0) for p in self.step6_probs.values()):
                raise ValueError("probabilities must lie in [0, 1]")
        if self.engine_state is ContextState.NO_PERSON and self.final_risk is not RiskLevel.NOT_APPLICABLE:
            raise ValueError("no person -> NOT_APPLICABLE")
        return self
