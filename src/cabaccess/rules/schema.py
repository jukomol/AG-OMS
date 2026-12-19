"""The 41-value vector the rule engine writes for each person (``configs/rule_engine_vector.yaml``) and its validators."""

from __future__ import annotations

import numpy as np
from pydantic import Field

from cabaccess.config import StrictModel, load_yaml_validated
from cabaccess.paths import CONFIGS
from cabaccess.schemas.verdict import FeatureVector41

SCHEMA_PATH = CONFIGS / "rule_engine_vector.yaml"
VCOLS = [f"v{i:02d}" for i in range(41)]


class FeatureSpec(StrictModel):
    index: int = Field(ge=0, le=40)
    name: str
    block: str
    range: tuple[float, float]
    kind: str = Field(pattern="^(binary|continuous)$")
    normalization: str
    producing_module: str
    sentinel: float | None
    note: str | None = None


class FeatureSchema(StrictModel):
    version: int
    dim: int = Field(41, ge=41, le=41)
    source: str
    features: list[FeatureSpec]

    def model_post_init(self, _ctx) -> None:
        idx = [f.index for f in self.features]
        if idx != list(range(41)):
            raise ValueError(f"feature indices must be 0..40 in order, got {idx}")
        if len({f.name for f in self.features}) != 41:
            raise ValueError("feature names must be unique")

    @property
    def names(self) -> list[str]:
        return [f.name for f in self.features]


def load_schema() -> tuple[FeatureSchema, str]:
    return load_yaml_validated(SCHEMA_PATH, FeatureSchema)


def validate_matrix(X: np.ndarray) -> None:
    """Every row must pass ``FeatureVector41`` (41 finite values in [0, 1])."""
    X = np.asarray(X, float)
    if X.ndim != 2 or X.shape[1] != 41:
        raise ValueError(f"expected (n, 41), got {X.shape}")
    for row in X:
        FeatureVector41.from_array(row)
