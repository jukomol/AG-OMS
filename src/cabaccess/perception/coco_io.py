"""COCO helpers shared by Steps 2, 3 and 3b: GT subsets per fold/split and RLE encoding."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from pycocotools import mask as mask_utils

from cabaccess.paths import data_dir

EXPORTS = data_dir("processed") / "exports"


def load_coco(kind: str) -> dict:
    """``kind`` ∈ {seg, pose, pose_ignore, merged}."""
    name = {"seg": "seg_all", "pose": "pose_all", "pose_ignore": "pose_all_with_ignore", "merged": "merged_all"}[kind]
    return json.loads((EXPORTS / "coco" / f"{name}.json").read_text())


def split_images(fold: int | str, part: str) -> list[str]:
    """Image names of a split. ``fold`` = 0…4 or "refit"; ``part`` ∈ {train, val, test}."""
    folds = pd.read_csv(data_dir("interim") / "perception_folds.csv")
    dev = folds[folds.split == "dev"]
    if part == "test":
        return sorted(folds[folds.split == "test"].image)
    if fold == "refit":
        return sorted(dev.image) if part == "train" else sorted(folds[folds.split == "test"].image)
    fold = int(fold)
    return sorted(dev[dev.fold != fold].image) if part == "train" else sorted(dev[dev.fold == fold].image)


def subset(coco: dict, images: list[str]) -> dict:
    """COCO dict restricted to the given image names (ids preserved)."""
    keep = set(images)
    ims = [im for im in coco["images"] if im["image"] in keep]
    ids = {im["id"] for im in ims}
    return {"images": ims, "annotations": [a for a in coco["annotations"] if a["image_id"] in ids],
            "categories": coco["categories"]}


def encode_mask(mask: np.ndarray) -> dict:
    """Binary (H, W) mask → COCO RLE with a str ``counts`` (JSON-serializable)."""
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


def image_index(coco: dict) -> dict[str, dict]:
    return {im["image"]: im for im in coco["images"]}


def save_json(obj: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))
