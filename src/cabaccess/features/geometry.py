"""Per-sequence geometry for the feature layer: the climbing axis and zone polygons of the camera mount
(``data/interim/zones.json``), per-sequence consensus structure masks (majority vote over every 10th observed slot of
the sequence's cached masks) and their distance transforms, and the per-camera facing reference of the rule engine.

Conventions: climbing-axis coordinate ``t = ((p − center)·u − s_ground) / (s_cab − s_ground)`` (0 = ground end,
1 = cab end), lateral offset ``lat = |(p − center)·u⊥| / half_width``; chest direction = perpendicular of the shoulder
line; facing cosine = chest · reference, where the reference is the calibrated per-camera vector (``_pooled`` for
mounts without one).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
import pandas as pd
import yaml
from pycocotools import mask as mask_utils

from cabaccess.paths import CONFIGS, DATA

CACHE = DATA / "derived" / "perception"
CONS = DATA / "derived" / "features" / "consensus_masks"
CFG = yaml.safe_load((CONFIGS / "features.yaml").read_text())
CLASSES = ("stairs", "left_railing", "right_railing")


@lru_cache(maxsize=1)
def zones() -> dict:
    return json.loads((DATA / "interim" / "zones.json").read_text())


@lru_cache(maxsize=1)
def facing_refs() -> dict[str, np.ndarray]:
    ref = yaml.safe_load((CONFIGS / "rule_engine.yaml").read_text())["facing_reference"]
    return {k: np.asarray(v, float) / np.linalg.norm(v) for k, v in ref.items()}


def poly_mask(poly, hw: tuple[int, int]) -> np.ndarray:
    m = np.zeros(hw, np.uint8)
    cv2.fillPoly(m, [np.asarray(poly, np.float32).round().astype(np.int32).reshape(-1, 1, 2)], 1)
    return m.astype(bool)


def in_poly(poly, pts: np.ndarray) -> np.ndarray:
    cnt = np.asarray(poly, np.float32).reshape(-1, 1, 2)
    out = np.zeros(len(pts), bool)
    for i, (x, y) in enumerate(np.asarray(pts, float)):
        if np.isfinite(x) and np.isfinite(y):
            out[i] = cv2.pointPolygonTest(cnt, (float(x), float(y)), False) >= 0
    return out


def consensus_masks(sequence_id: str) -> dict[str, np.ndarray]:
    """Majority-vote structure masks over every ``consensus_stride``-th observed slot; cached as npz."""
    CONS.mkdir(parents=True, exist_ok=True)
    f = CONS / f"{sequence_id}.npz"
    if f.exists():
        z = np.load(f)
        return {c: z[c].astype(bool) for c in CLASSES}
    masks = pd.read_parquet(CACHE / "masks" / f"{sequence_id}.parquet")
    slots = pd.read_parquet(CACHE / "slots" / f"{sequence_id}.parquet")
    ok = slots[slots["status"] == "ok"]["slot_idx"].to_numpy()
    use = set(ok[:: int(CFG["masks"]["consensus_stride"])].tolist())
    hw = None
    acc = {c: None for c in CLASSES}
    n = 0
    for s, g in masks[masks["slot_idx"].isin(use)].groupby("slot_idx"):
        n += 1
        for c in CLASSES:
            gc = g[g["cls"] == c]
            if hw is None and len(gc):
                hw = (int(gc.iloc[0]["rle_h"]), int(gc.iloc[0]["rle_w"]))
            if hw is None:
                continue
            if acc[c] is None:
                acc[c] = np.zeros(hw, np.uint16)
            m = np.zeros(hw, bool)
            for r in gc.itertuples():
                m |= mask_utils.decode({"size": [int(r.rle_h), int(r.rle_w)], "counts": r.rle_counts}).astype(bool)
            acc[c] += m
    if hw is None:                                                     # no mask anywhere: use the slot image size
        hw = (int(slots["image_h"].dropna().iloc[0]), int(slots["image_w"].dropna().iloc[0])) if slots["image_h"].notna().any() else (1440, 5120)
    out = {c: ((acc[c] / max(n, 1)) >= CFG["masks"]["consensus_vote"]) if acc[c] is not None else np.zeros(hw, bool) for c in CLASSES}
    np.savez_compressed(f, **{c: out[c] for c in CLASSES}, n_slots_voted=n)
    return out


@dataclass
class SeqGeometry:
    sequence_id: str
    camera: str
    hw: tuple[int, int]
    center: np.ndarray
    axis: np.ndarray
    s_ground: float
    s_cab: float
    half_width: float
    ref: np.ndarray                     # facing reference (unit)
    door_poly: np.ndarray
    ground_poly: np.ndarray
    dist: dict[str, np.ndarray]         # px distance transforms: stairs, rails, structure
    structure_px: int
    masks_reliable: bool

    def t_lat(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pts = np.asarray(pts, float)
        d = pts - self.center
        s = d @ self.axis
        perp = d @ np.array([-self.axis[1], self.axis[0]])
        t = (s - self.s_ground) / max(self.s_cab - self.s_ground, 1e-6)
        return t, np.abs(perp) / max(self.half_width, 1e-6)

    def footprint(self, pts: np.ndarray) -> np.ndarray:
        """Bool per point: inside the stairs footprint band of the climbing axis (the modal stair masks are
        cut where a body covers the step, so a foot in the band counts as on the stairs)."""
        pts = np.asarray(pts, float).reshape(-1, 2)
        out = np.zeros(len(pts), bool)
        ok = np.isfinite(pts).all(axis=1)
        if ok.any():
            t, lat = self.t_lat(pts[ok])
            out[ok] = (t >= CFG["context"]["t_ground"]) & (t < CFG["context"]["t_door"]) & (lat <= CFG["contact"]["footprint_lat_max"])
        return out

    def dist_to(self, cls: str, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, float).reshape(-1, 2)
        out = np.full(len(pts), np.inf)
        ok = np.isfinite(pts).all(axis=1)
        if ok.any() and np.isfinite(self.dist[cls]).any():
            x = np.clip(pts[ok, 0].round().astype(int), 0, self.hw[1] - 1)
            y = np.clip(pts[ok, 1].round().astype(int), 0, self.hw[0] - 1)
            out[ok] = self.dist[cls][y, x]
        return out

    @property
    def axis_len(self) -> float:
        return max(self.s_cab - self.s_ground, 1.0)


@lru_cache(maxsize=8)
def mount_masks(camera: str) -> dict[str, np.ndarray]:
    """Union over every sequence of the mount of its consensus masks (the mount is fixed, so a step or railing seen
    consistently in one sequence exists in all of them; the per-sequence majority drops rails the segmenter misses
    in long sequences). Cached as npz."""
    CONS.mkdir(parents=True, exist_ok=True)
    f = CONS / f"mount_{camera}.npz"
    if f.exists():
        z = np.load(f)
        return {c: z[c].astype(bool) for c in CLASSES}
    seqs = pd.read_parquet(DATA / "interim" / "sequences.parquet")
    out: dict[str, np.ndarray] = {}
    for sid in seqs[seqs["camera"] == camera]["sequence_id"]:
        m = consensus_masks(sid)
        for c in CLASSES:
            out[c] = m[c] if c not in out else (out[c] | m[c])
    np.savez_compressed(f, **{c: out[c] for c in CLASSES})
    return out


@lru_cache(maxsize=64)
def seq_geometry(sequence_id: str, camera: str) -> SeqGeometry:
    z = zones()[camera]
    own = consensus_masks(sequence_id)
    mount = mount_masks(camera)
    masks = {c: own[c] | mount[c] for c in CLASSES}            # support geometry = this sequence's consensus ∪ the mount's
    hw = masks["stairs"].shape
    rails = masks["left_railing"] | masks["right_railing"]
    structure = rails | masks["stairs"]
    dist = {}
    for name, m in (("stairs", masks["stairs"]), ("rails", rails), ("structure", structure)):
        dist[name] = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32) if m.any() else np.full(hw, np.inf, np.float32)
    refs = facing_refs()
    return SeqGeometry(sequence_id=sequence_id, camera=camera, hw=hw, center=np.asarray(z["center"], float), axis=np.asarray(z["axis_u"], float),
                       s_ground=float(z["s_ground"]), s_cab=float(z["s_cab"]), half_width=float(z["half_width"]), ref=refs.get(camera, refs["_pooled"]),
                       door_poly=np.asarray(z["door_polygon"], float), ground_poly=np.asarray(z["ground_polygon"], float), dist=dist,
                       structure_px=int(structure.sum()), masks_reliable=bool(structure.sum() >= CFG["masks"]["min_structure_px"]))
