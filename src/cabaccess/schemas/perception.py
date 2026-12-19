"""Perception-layer payloads: detections, masks, COCO-17 keypoints, frame input."""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

COCO_KEYPOINT_NAMES: tuple[str, ...] = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)
# Horizontal-flip partner of each keypoint index.
COCO_FLIP_INDEX: tuple[int, ...] = (0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15)
COCO_SKELETON: tuple[tuple[int, int], ...] = (
    (15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6), (5, 7),
    (6, 8), (7, 9), (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6),
)
# Machinery classes masked in the perception training frames and their horizontal-flip partners.
MACHINERY_CLASSES: tuple[str, ...] = ("stairs", "left_railing", "right_railing")
MACHINERY_FLIP: dict[str, str] = {"stairs": "stairs", "left_railing": "right_railing", "right_railing": "left_railing"}
# GT visibility flag -> (confidence, occluded) mapping used by the rule-engine baseline on the perception training frames.
VISIBILITY_TO_CONFIDENCE: dict[int, tuple[float, bool]] = {2: (1.0, False), 1: (0.5, True), 0: (0.0, False)}

MachineryClass = Literal["stairs", "left_railing", "right_railing"]


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)


class DetectionBox(_Base):
    """Axis-aligned box in pixel coordinates (x1, y1, x2, y2)."""

    xyxy: tuple[float, float, float, float]
    score: float = Field(ge=0.0, le=1.0)
    cls: str

    @field_validator("xyxy")
    @classmethod
    def _ordered(cls, v: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        x1, y1, x2, y2 = v
        if x2 < x1 or y2 < y1:
            raise ValueError(f"box not ordered: {v}")
        if not all(np.isfinite(v)):
            raise ValueError("box has non-finite coordinates")
        return v

    @property
    def width(self) -> float:
        return self.xyxy[2] - self.xyxy[0]

    @property
    def height(self) -> float:
        return self.xyxy[3] - self.xyxy[1]


class SegmentationMask(_Base):
    """One machinery instance. Exactly one of ``mask`` (H×W bool, not serialized), ``rle`` or
    ``polygons`` must be given."""

    cls: MachineryClass
    score: float = Field(1.0, ge=0.0, le=1.0)
    mask: np.ndarray | None = Field(default=None, exclude=True)
    rle: dict | None = None
    polygons: list[list[float]] | None = None

    @model_validator(mode="after")
    def _one_source(self) -> SegmentationMask:
        n = sum(x is not None for x in (self.mask, self.rle, self.polygons))
        if n == 0:
            raise ValueError("SegmentationMask needs mask, rle or polygons")
        if self.mask is not None and self.mask.ndim != 2:
            raise ValueError("mask must be 2-D (H, W)")
        return self

    def to_binary(self, height: int, width: int) -> np.ndarray:
        """Return the instance as an (H, W) bool array."""
        if self.mask is not None:
            return self.mask.astype(bool)
        from pycocotools import mask as mask_utils

        if self.rle is not None:
            return mask_utils.decode(self.rle).astype(bool)
        rles = mask_utils.frPyObjects(self.polygons, height, width)
        return mask_utils.decode(mask_utils.merge(rles)).astype(bool)


class PoseKeypoints17(_Base):
    """COCO-17 keypoints as rows ``(x, y, confidence)``; optional per-joint occlusion flags."""

    xyc: list[tuple[float, float, float]]
    occluded: list[bool] | None = None

    @field_validator("xyc")
    @classmethod
    def _shape(cls, v: list[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
        if len(v) != 17:
            raise ValueError(f"expected 17 keypoints, got {len(v)}")
        for x, y, c in v:
            if not (0.0 <= c <= 1.0):
                raise ValueError(f"keypoint confidence {c} outside [0, 1]")
        return v

    @field_validator("occluded")
    @classmethod
    def _occ_len(cls, v: list[bool] | None) -> list[bool] | None:
        if v is not None and len(v) != 17:
            raise ValueError("occluded must have 17 entries")
        return v

    @property
    def array(self) -> np.ndarray:
        """(17, 3) float array."""
        return np.asarray(self.xyc, dtype=float)

    @classmethod
    def from_array(cls, arr: np.ndarray, occluded: list[bool] | None = None) -> PoseKeypoints17:
        arr = np.asarray(arr, dtype=float)
        if arr.shape != (17, 3):
            raise ValueError(f"expected (17, 3), got {arr.shape}")
        return cls(xyc=[tuple(map(float, r)) for r in arr], occluded=occluded)

    @classmethod
    def from_coco_visibility(cls, xyv: np.ndarray) -> PoseKeypoints17:
        """Map GT ``(x, y, v)`` with v ∈ {0, 1, 2} to confidences 0 / 0.5 / 1 and occlusion flags."""
        xyv = np.asarray(xyv, dtype=float).reshape(17, 3)
        conf, occ = zip(*(VISIBILITY_TO_CONFIDENCE[int(v)] for v in xyv[:, 2]))
        return cls(xyc=[(float(x), float(y), float(c)) for (x, y, _), c in zip(xyv, conf)], occluded=list(occ))


class PersonInstance(_Base):
    """One detected person: box + keypoints (+ track ID when tracked)."""

    box: DetectionBox
    keypoints: PoseKeypoints17
    track_id: int | None = None
    # Hand-held object scores {"LH": s, "RH": s} from the open-vocabulary grip detector, filled before the
    # engine runs so that the engine stays a pure function of its input; None = detector not run.
    grip: dict[str, float] | None = None


class DerivedZones(_Base):
    """Per-camera zones derived from stairs/railing masks (approximations)."""

    camera_id: str
    ground_zone: list[list[float]] | None = None      # polygon(s), pixel coords
    door_zone: list[list[float]] | None = None
    machine_side_vector: tuple[float, float] | None = None  # unit vector toward the machine
    # Climbing axis: s = (p - climb_center) · climb_axis runs from the ground end (s_ground) to the cab end (s_cab).
    climb_center: tuple[float, float] | None = None
    climb_axis: tuple[float, float] | None = None
    s_ground: float | None = None
    s_cab: float | None = None
    half_width: float | None = None     # lateral half-width of the per-camera stairs footprint (px)
    approximation: bool = True

    @classmethod
    def from_zones_json(cls, entry: dict) -> DerivedZones:
        """Build from one camera entry of ``data/interim/zones.json`` (values may be strings)."""
        import json as _json

        def val(k):
            v = entry.get(k)
            return _json.loads(v) if isinstance(v, str) and v[:1] in "[{" else v

        return cls(camera_id=str(entry["camera"]), ground_zone=val("ground_polygon"), door_zone=val("door_polygon"),
                   machine_side_vector=tuple(val("machine_side_vector")), climb_center=tuple(val("center")),
                   climb_axis=tuple(val("axis_u")), s_ground=float(val("s_ground")), s_cab=float(val("s_cab")),
                   half_width=float(val("half_width")) if entry.get("half_width") is not None else None,
                   approximation=str(entry.get("approximation", "True")) == "True")


class FramePerceptionInput(_Base):
    """Everything the static safety engine sees for one frame."""

    frame_id: str
    camera_id: str
    image_size: tuple[int, int]  # (height, width)
    persons: list[PersonInstance] = Field(default_factory=list)
    machinery: list[SegmentationMask] = Field(default_factory=list)
    door_open_score: float | None = Field(default=None, ge=0.0, le=1.0)
    zones: DerivedZones | None = None
