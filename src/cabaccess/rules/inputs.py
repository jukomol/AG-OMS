"""Rule-engine inputs from the annotated perception frames: per-camera zones and the annotated masks, keypoints and
door state of each frame (``data/interim/``, ``data/processed/exports/coco/``). Annotated keypoints carry no
visibility flags: present -> confidence 1.0, absent -> 0.0."""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from cabaccess.paths import data_dir
from cabaccess.schemas.perception import DerivedZones, DetectionBox, FramePerceptionInput, PersonInstance, PoseKeypoints17, SegmentationMask

CAT_NAMES = {1: "stairs", 2: "left_railing", 3: "right_railing"}


@lru_cache(maxsize=1)
def load_zones() -> dict[str, DerivedZones]:
    z = json.loads((data_dir("interim") / "zones.json").read_text())
    return {k: DerivedZones.from_zones_json(v) for k, v in z.items()}


@lru_cache(maxsize=1)
def d1_labels() -> pd.DataFrame:
    return pd.read_parquet(data_dir("interim") / "d1_labels.parquet").set_index("image")


@lru_cache(maxsize=1)
def _coco():
    from cabaccess.perception.coco_io import load_coco

    seg, pose = load_coco("seg"), load_coco("pose")
    segs, poses = {}, {}
    for a in seg["annotations"]:
        segs.setdefault(a["image_id"], []).append(a)
    for a in pose["annotations"]:
        if not a.get("iscrowd", 0):
            poses.setdefault(a["image_id"], []).append(a)
    return {i["id"]: i for i in seg["images"]}, segs, poses


def d1_images() -> list[dict]:
    """COCO image records (``image``, ``split``, ``camera``, ``fold``, ``group_id``, size, path)."""
    ims, _, _ = _coco()
    return sorted(ims.values(), key=lambda r: r["image"])


def d1_frame(im: dict, grip: list[dict[str, float]] | None = None) -> FramePerceptionInput:
    """Annotated ``FramePerceptionInput`` for one perception-frame record."""
    _, segs, poses = _coco()
    H, W = int(im["height"]), int(im["width"])
    persons = []
    for k, a in enumerate(sorted(poses.get(im["id"], []), key=lambda a: a["id"])):
        x, y, w, h = map(float, a["bbox"])
        x0, y0, x1, y1 = max(x, 0.0), max(y, 0.0), min(x + w, W), min(y + h, H)
        kp = PoseKeypoints17.from_coco_visibility(np.asarray(a["keypoints"], float).reshape(17, 3))
        persons.append(PersonInstance(box=DetectionBox(xyxy=(x0, y0, max(x1, x0), max(y1, y0)), score=1.0, cls="person"),
                                      keypoints=kp, grip=(grip[k] if grip else None)))
    machinery = [SegmentationMask(cls=CAT_NAMES[int(a["category_id"])], score=1.0,
                                  polygons=a["segmentation"] if isinstance(a["segmentation"], list) else None,
                                  rle=a["segmentation"] if isinstance(a["segmentation"], dict) else None)
                 for a in segs.get(im["id"], [])]
    door = d1_labels().loc[im["image"], "door_state"]
    return FramePerceptionInput(frame_id=im["image"], camera_id=im["camera"], image_size=(H, W), persons=persons,
                                machinery=machinery, door_open_score=1.0 if door == "open" else 0.0 if door == "closed" else None,
                                zones=load_zones().get(im["camera"]))
