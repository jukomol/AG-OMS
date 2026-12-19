"""Validated configuration: YAML files are checked against Pydantic models and hashed (SHA-256 of canonical JSON)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict

ModelT = TypeVar("ModelT", bound=BaseModel)


class StrictModel(BaseModel):
    """Base for every config schema: unknown keys are errors, values are immutable."""

    model_config = ConfigDict(extra="forbid", frozen=True)


def canonical_json(obj: Any) -> str:
    """Serialize to canonical JSON (sorted keys, no whitespace) for hashing."""
    if isinstance(obj, BaseModel):
        obj = obj.model_dump(mode="json")
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def config_hash(obj: Any) -> str:
    """SHA-256 hex digest of ``canonical_json(obj)``."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def load_yaml_validated(path: Path | str, schema: type[ModelT]) -> tuple[ModelT, str]:
    """Load one YAML file, validate it against ``schema`` and return the model with its hash."""
    model = schema.model_validate(yaml.safe_load(Path(path).read_text()))
    return model, config_hash(model)
