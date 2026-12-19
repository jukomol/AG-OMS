"""Perception and person tracking on every 10 Hz frame of the recordings, written as the input of the rule engine
and the feature layer.

For each sequence of ``data/interim/slots.parquet`` (columns ``sequence_id``, ``slot_idx``, ``t``, ``camera``,
``video_id`` = path relative to ``data/raw/raw_video/``, ``frame_idx``, ``missing``): decode the frame, run the
perception pipeline (segmentation, person detector with ByteTrack, ViTPose++, door classifier) and the grip
detector, and write one JSON line per frame to ``data/processed/raw_perception/<sequence_id>.jsonl``:
``{"slot_idx", "t", "status", "guard_band", "frame": FramePerceptionInput | null}`` with status ok, missing or skipped.
Frames that were perception training images (``data/interim/skip_slots.parquet``: ``sequence_id``, ``slot_idx``)
are not processed; frames within +-2 s of one are processed and flagged. The tracker is reset at every sequence.
Resumable per sequence (a finished sequence has a ``.done`` marker). Weights: ``cabaccess.paths.weights_dir``.
"""

from __future__ import annotations

import argparse
import json
import logging
import time

import cv2
import pandas as pd
import yaml

from cabaccess.paths import CONFIGS, data_dir
from cabaccess.rules.config import EngineConfig
from cabaccess.schemas.perception import DerivedZones, FramePerceptionInput

GUARD = 20          # guard band around a perception training image (+-2 s at 10 fps)
log = logging.getLogger("cabaccess.perception")


def skipped_slots() -> tuple[set, set]:
    """(sequence_id, slot_idx) of perception training images, and of the slots in their +-GUARD band."""
    f = data_dir("interim") / "skip_slots.parquet"
    if not f.exists():
        return set(), set()
    tr = pd.read_parquet(f)
    exact = {(s, int(i)) for s, i in tr[["sequence_id", "slot_idx"]].itertuples(index=False)}
    band = {(s, int(i) + k) for s, i in exact for k in range(-GUARD, GUARD + 1)} - exact
    return exact, band


class SequentialReader:
    """Decode frames of one video in increasing index order (grab to skip; reopen if asked to go back)."""

    def __init__(self):
        self.vid, self.cap, self.pos, self.last = None, None, -1, None

    def read(self, video_id: str, idx: int):
        if video_id == self.vid and idx == self.pos:
            return self.last
        if video_id != self.vid or idx < self.pos:
            self.cap = cv2.VideoCapture(str(data_dir("raw") / "raw_video" / video_id))
            self.vid, self.pos = video_id, -1
        while self.pos < idx - 1:
            if not self.cap.grab():
                return None
            self.pos += 1
        ok, img = self.cap.read()
        self.pos += 1
        self.last = img if ok else None
        return self.last


def main() -> None:
    ap = argparse.ArgumentParser(description="Perception and person tracking on every frame of the recordings.")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--sequences", nargs="+", default=None)
    ap.add_argument("--limit-slots", type=int, default=None, help="process only the first N slots per sequence (quick test runs)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    from cabaccess.perception.grip import ObjectGripDetector
    from cabaccess.perception.pipeline import PerceptionPipeline

    pipe = PerceptionPipeline.from_weights(device=a.device)
    ecfg = EngineConfig.model_validate(yaml.safe_load((CONFIGS / "rule_engine.yaml").read_text()))
    g = ecfg.grip
    grip = ObjectGripDetector(g.weights, g.prompts, g.crop_frac, g.crop_min, device="cuda:0" if a.device == "cuda" else "cpu",
                              kp_min=ecfg.kp_min)
    zones = {k: DerivedZones.from_zones_json(v) for k, v in json.loads((data_dir("interim") / "zones.json").read_text()).items()}
    slots = pd.read_parquet(data_dir("interim") / "slots.parquet")
    exact, band = skipped_slots()
    out_dir = data_dir("processed") / "raw_perception"
    out_dir.mkdir(parents=True, exist_ok=True)
    seqs = a.sequences or sorted(slots.sequence_id.unique())
    log.info("%d sequences, %d slots; %d training-image slots skipped, %d guard-band slots flagged", len(seqs),
             int(slots.sequence_id.isin(seqs).sum()), len(exact), len(band))
    for sid in seqs:
        done = out_dir / f"{sid}.done"
        if done.exists() and not a.limit_slots:
            continue
        s = slots[slots.sequence_id == sid].sort_values("slot_idx")
        if a.limit_slots:
            s = s.head(a.limit_slots)
        pipe.reset_tracks()
        reader, t0, n_ok = SequentialReader(), time.time(), 0
        with open(out_dir / f"{sid}.jsonl", "w") as fh:
            for r in s.itertuples():
                key = (sid, int(r.slot_idx))
                rec = {"slot_idx": int(r.slot_idx), "t": float(r.t), "guard_band": key in band, "frame": None}
                if key in exact:
                    rec["status"] = "skipped"                         # a perception training image: never scored
                elif r.missing or not isinstance(r.video_id, str):
                    rec["status"] = "missing"
                else:
                    img = reader.read(r.video_id, int(r.frame_idx))
                    if img is None:
                        rec["status"] = "missing"                     # undecodable frame
                    else:
                        f = FramePerceptionInput(frame_id=f"{sid}_s{int(r.slot_idx):05d}", camera_id=r.camera,
                                                 image_size=img.shape[:2], persons=pipe.persons(img, track=True),
                                                 machinery=pipe.machinery(img), door_open_score=pipe.door_open(img),
                                                 zones=zones.get(r.camera))
                        if f.persons:
                            sc, _ = grip(img, f)
                            f = f.model_copy(update={"persons": [p.model_copy(update={"grip": x}) for p, x in zip(f.persons, sc)]})
                        rec["status"], rec["frame"] = "ok", json.loads(f.model_dump_json())
                        n_ok += 1
                fh.write(json.dumps(rec) + "\n")
        if not a.limit_slots:
            done.write_text(json.dumps({"slots": len(s), "processed": n_ok, "seconds": time.time() - t0}))
        log.info("%s: %d slots, %d processed, %.1f ms/frame", sid, len(s), n_ok, 1e3 * (time.time() - t0) / max(n_ok, 1))


if __name__ == "__main__":
    main()
