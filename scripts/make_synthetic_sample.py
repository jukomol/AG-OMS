"""Write the synthetic sample in ``data/sample/``: 20 artificial climbs in the pipeline's input format.

No part of the sample comes from the study's recordings. Each camera position gets a schematic access structure
(steps between a left and a right railing, a door zone above and a ground zone below), and each unit an artificial
COCO-17 skeleton that climbs the structure. The skeleton's shoulder line sets its facing (Eq. 3) against the camera's
facing reference in ``configs/rule_engine.yaml``; its wrists rest on the railings or hang free. High-risk units face
away from the machine for most of the climb, some with free hands; a few units add a second person standing on the
ground. Labels follow these settings, so the sample shows the format of the data and lets the pipeline run, but its
scores say nothing about the method's accuracy.

Run: ``uv run python scripts/make_synthetic_sample.py [--out data/sample] [--seed 0]``
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml
from pycocotools import mask as mask_utils

REPO = Path(__file__).resolve().parents[1]
H, W = 1080, 1920
N_SLOTS, FPS = 51, 10.0
CAMERAS = ("door_A", "door_B2", "mevo_A", "mevo_B")
CENTER, HALF, S_CAB, S_GROUND = np.array([960.0, 600.0]), 150.0, -250.0, 250.0      # climbing axis points down the image
TORSO = 110.0

# uid suffix, camera, unit, direction, high risk, facing-away share, hands on railings, bystander, track id
UNITS = [
    (1, "door_A", "clip", "egress", 1, 0.8, True, False, 11), (2, "door_A", "clip", "egress", 1, 0.7, False, True, 12),
    (3, "door_A", "clip", "egress", 0, 0.0, True, False, 13), (4, "door_A", "clip", "ingress", 0, 0.0, True, False, 14),
    (5, "door_A", "episode", "ingress", 0, 0.0, True, False, 15),
    (6, "door_B2", "clip", "egress", 1, 0.9, True, False, 21), (7, "door_B2", "clip", "ingress", 0, 0.0, True, True, 22),
    (8, "door_B2", "clip", "ingress", 0, 0.0, True, False, 23), (9, "door_B2", "clip", "ingress", 0, 0.1, True, False, 24),
    (10, "door_B2", "episode", "egress", 0, 0.0, True, False, 25),
    (11, "mevo_A", "clip", "egress", 1, 0.8, False, False, 31), (12, "mevo_A", "clip", "ingress", 0, 0.0, True, False, 32),
    (13, "mevo_A", "clip", "ingress", 0, 0.0, True, False, 33), (14, "mevo_A", "clip", "ingress", 0, 0.0, True, False, 34),
    (15, "mevo_A", "clip", "egress", 0, 0.0, True, True, 35),
    (16, "mevo_B", "clip", "egress", 1, 0.9, True, False, 41), (17, "mevo_B", "clip", "egress", 0, 0.0, True, False, 42),
    (18, "mevo_B", "clip", "ingress", 0, 0.0, True, False, 43), (19, "mevo_B", "clip", "egress", 1, 0.8, True, False, 44),
    (20, "mevo_B", "clip", "ingress", 0, 0.1, True, False, 45),
]


README = """# Synthetic sample

The 20 units in this folder are artificial. No part of them comes from the study's recordings: there are no real
people, keypoints, masks, frames or labels here. `scripts/make_synthetic_sample.py` writes them, and running it again
gives the same files.

Each of the four camera positions (`door_A`, `door_B2`, `mevo_A`, `mevo_B`) gets the same schematic access structure:
four steps between a left and a right railing, a door zone above and a ground zone below, on a 1920 x 1080 frame. Each
unit is one artificial COCO-17 skeleton climbing that structure for 51 frames at 10 frames per second. Its shoulder
line sets its facing against the camera's facing reference (`configs/rule_engine.yaml`), and its wrists rest on the
railings or hang free. The 6 high-risk units face away from the machine for most of the climb; three units add a second
person standing on the ground. There are 18 three-second clips and 2 whole climbs, 10 ingress and 10 egress.

The sample shows the format of the pipeline's input and lets it run end to end. Its labels follow from how the units
were drawn, so the scores it gives say nothing about the method's accuracy. The article's results are rebuilt from
the aggregate results in `results/`.

| Path | Content |
|---|---|
| `perception/<sequence>.jsonl` | Pipeline input, one line per frame: person boxes, 17 keypoints with confidences, track ids, grip scores, step and railing masks (COCO RLE), door score, camera zones |
| `consensus_masks/` | Sequence-consensus and per-camera mount masks of the feature layer (here equal to the fixed structure masks) |
| `geometry/zones.json`, `geometry/sequences.csv` | Camera zones (climbing axis, door and ground zones) and the sequence list |
| `units.csv` | One row per unit: camera, clip or whole climb, slots, climb direction, label, and the operator's track for whole climbs |
"""


def rect(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def structure() -> dict[str, np.ndarray]:
    """Schematic step and railing masks: four steps along the axis, a railing strip on either side."""
    m = {c: np.zeros((H, W), np.uint8) for c in ("stairs", "left_railing", "right_railing")}
    cx, cy = CENTER
    for k in range(4):
        y = cy + S_GROUND - 40 - k * 120
        cv2.fillPoly(m["stairs"], [np.array(rect(cx - HALF, y - 14, cx + HALF, y + 14), np.int32)], 1)
    cv2.fillPoly(m["left_railing"], [np.array(rect(cx - HALF - 24, cy + S_CAB, cx - HALF - 6, cy + S_GROUND), np.int32)], 1)
    cv2.fillPoly(m["right_railing"], [np.array(rect(cx + HALF + 6, cy + S_CAB, cx + HALF + 24, cy + S_GROUND), np.int32)], 1)
    return {c: v.astype(bool) for c, v in m.items()}


def rle(m: np.ndarray) -> dict:
    r = mask_utils.encode(np.asfortranarray(m.astype(np.uint8)))
    return {"size": [int(r["size"][0]), int(r["size"][1])], "counts": r["counts"].decode("ascii")}


def zones(camera: str) -> tuple[dict, dict]:
    """The camera's zones in the frame-record layout and in the ``zones.json`` layout."""
    cx, cy = CENTER
    ground = rect(cx - 260, cy + S_GROUND + 10, cx + 260, H - 10)
    door = rect(cx - 160, cy + S_CAB - 130, cx + 160, cy + S_CAB + 20)
    frame = {"camera_id": camera, "ground_zone": ground, "door_zone": door, "machine_side_vector": [0.0, -1.0], "climb_center": [cx, cy],
             "climb_axis": [0.0, 1.0], "s_ground": S_GROUND, "s_cab": S_CAB, "half_width": HALF, "approximation": True}
    table = {"camera": camera, "height": H, "width": W, "center": [cx, cy], "axis_u": [0.0, 1.0], "s_ground": S_GROUND, "s_cab": S_CAB, "half_width": HALF,
             "ground_polygon": ground, "door_polygon": door, "machine_side_vector": [0.0, -1.0], "approximation": True}
    return frame, table


def skeleton(hip: np.ndarray, chest: np.ndarray, hands_on: bool, rng: np.random.Generator) -> np.ndarray:
    """(17, 3) COCO keypoints of an upright figure whose chest points along ``chest`` (unit vector, image coordinates)."""
    w = np.array([-chest[1], chest[0]]) * 0.5 * TORSO                     # shoulder vector R - L, so that n(w) = chest
    up = np.array([0.0, -1.0])
    sh, hp = hip + up * TORSO, hip
    k = np.zeros((17, 2))
    k[5], k[6] = sh - w / 2, sh + w / 2                                  # left, right shoulder
    k[11], k[12] = hp - w / 4, hp + w / 4                                # left, right hip
    head = sh + up * 0.35 * TORSO
    k[0] = head + chest * 6
    k[1], k[2] = head - w * 0.12 + up * 4, head + w * 0.12 + up * 4      # eyes
    k[3], k[4] = head - w * 0.22, head + w * 0.22                        # ears
    for s, (sho, elb, wri) in ((-1, (5, 7, 9)), (1, (6, 8, 10))):
        side = np.sign(k[sho][0] - sh[0]) or s
        if hands_on:
            rail_x = CENTER[0] + side * (HALF + 15)
            k[wri] = [rail_x, sh[1] + 0.25 * TORSO]
        else:
            k[wri] = [k[sho][0] + side * 8, hp[1] + 0.05 * TORSO]
        k[elb] = (k[sho] + k[wri]) / 2 + [side * 10, 0]
    for hp_i, kn, an in ((11, 13, 15), (12, 14, 16)):
        k[kn] = k[hp_i] + [0, 0.5 * TORSO]
        k[an] = k[hp_i] + [0, 0.95 * TORSO]
    xy = k + rng.normal(0, 1.5, k.shape)
    conf = rng.uniform(0.75, 0.97, (17, 1))
    return np.hstack([xy, conf])


def person(kp: np.ndarray, track_id: int) -> dict:
    x0, y0 = kp[:, :2].min(0) - 20
    x1, y1 = kp[:, :2].max(0) + 20
    box = [float(max(x0, 0)), float(max(y0, 0)), float(min(x1, W - 1)), float(min(y1, H - 1))]
    return {"box": {"xyxy": box, "score": 0.9, "cls": "person"}, "keypoints": {"xyc": [[round(float(a), 2), round(float(b), 2), round(float(c), 3)] for a, b, c in kp], "occluded": None},
            "track_id": int(track_id), "grip": {"LH": 0.0, "RH": 0.0}}


def main() -> None:
    ap = argparse.ArgumentParser(description="Write the synthetic sample.")
    ap.add_argument("--out", default=str(REPO / "data" / "sample"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    for sub in ("perception", "geometry", "consensus_masks"):
        (out / sub).mkdir(parents=True)
    rng = np.random.default_rng(a.seed)
    refs = yaml.safe_load((REPO / "configs" / "rule_engine.yaml").read_text())["facing_reference"]
    masks = structure()
    machinery = [{"cls": c, "score": 0.95, "rle": rle(m), "polygons": None} for c, m in masks.items()]
    table_zones = {}
    for cam in CAMERAS:
        table_zones[cam] = zones(cam)[1]
        np.savez_compressed(out / "consensus_masks" / f"mount_{cam}.npz", **masks)
    (out / "geometry" / "zones.json").write_text(json.dumps(table_zones, indent=1))

    units, seqs = [], []
    for i, cam, unit, direction, high, away, hands_on, bystander, tid in UNITS:
        sid, uid = f"{cam}_seq{i:02d}", f"sample_{i:02d}"
        ref = np.asarray(refs[cam], float); ref /= np.linalg.norm(ref)
        frame_zones = zones(cam)[0]
        start, end = 10, 40 if unit == "clip" else 44
        n_away = int(round(away * (end - start + 1)))
        away_slots = set(range(start + (end - start + 1 - n_away) // 2, start + (end - start + 1 - n_away) // 2 + n_away))
        y_ground, y_cab = CENTER[1] + S_GROUND + 0.9 * TORSO, CENTER[1] + S_CAB + 0.9 * TORSO
        with open(out / "perception" / f"{sid}.jsonl", "w") as fh:
            for s in range(N_SLOTS):
                f = np.clip((s - start) / (end - start), 0.0, 1.0)
                f = f if direction == "ingress" else 1.0 - f
                hip = np.array([CENTER[0] + rng.normal(0, 2), y_ground + f * (y_cab - y_ground)])
                chest = -ref if s in away_slots else ref
                people = [person(skeleton(hip, chest, hands_on, rng), tid)]
                if bystander:
                    people.append(person(skeleton(np.array([CENTER[0] + 210, H - 60]), ref, False, rng), tid + 100))
                fr = {"frame_id": f"{sid}_{s:04d}", "camera_id": cam, "image_size": [H, W], "persons": people, "machinery": machinery,
                      "door_open_score": 0.98, "zones": frame_zones}
                fh.write(json.dumps({"slot_idx": s, "t": round(s / FPS, 1), "guard_band": False, "frame": fr, "status": "ok"}) + "\n")
        n_voted = len(range(0, N_SLOTS, 10))
        np.savez_compressed(out / "consensus_masks" / f"{sid}.npz", **masks, n_slots_voted=np.int64(n_voted))
        seqs.append({"sequence_id": sid, "camera": cam})
        units.append({"uid": uid, "sequence_id": sid, "camera": cam, "unit": unit, "start_slot": start, "end_slot": end, "n_frames": end - start + 1,
                      "direction": direction, "y_high": high, "track_ids": tid if unit == "episode" else ""})
    for name, rows in (("units.csv", units), ("geometry/sequences.csv", seqs)):
        with open(out / name, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    (out / "README.md").write_text(README)
    print(f"wrote {len(units)} synthetic units to {out}")


if __name__ == "__main__":
    main()
