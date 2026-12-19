"""The frozen rule engine on every frame of the perception output.

Input: ``data/processed/raw_perception/<sequence>.jsonl`` (one line per frame: ``slot_idx``, ``t``, ``status``,
``guard_band`` and the ``FramePerceptionInput``). Output: ``data/processed/raw_engine/<sequence>.parquet`` with one
row per frame and person: track, box, person index, primary flag, context state, risk, rule fired, heuristic
confidence, visible-limb fraction (1 minus the mean of vector indices 15-18) and the 41-value vector. A frame without
a person gives one row with state NO_PERSON and no vector; a missing frame gives one row with the missing flags set
(never interpolated).

Run: ``python -m cabaccess.rules.raw_pass [--workers 4] [--sequences ...]``
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cabaccess.paths import CONFIGS, data_dir
from cabaccess.rules.config import EngineConfig
from cabaccess.rules.engine import DeterministicSafetyEngine
from cabaccess.rules.schema import load_schema
from cabaccess.schemas.perception import FramePerceptionInput

IN, OUT = data_dir("processed") / "raw_perception", data_dir("processed") / "raw_engine"
CHUNK = 1500
log = logging.getLogger("cabaccess.rules")


def engine() -> DeterministicSafetyEngine:
    d = yaml.safe_load((CONFIGS / "rule_engine.yaml").read_text())
    return DeterministicSafetyEngine(EngineConfig.model_validate(d))


def run_chunk(task: tuple[str, int, int]) -> tuple[str, int, pd.DataFrame, float]:
    """Engine on lines [a, b) of one sequence (the engine is stateless, so chunks are independent)."""
    import cv2

    cv2.setNumThreads(1)
    sid, a, b = task
    eng, names = engine(), load_schema()[0].names
    rows, t0 = [], time.time()
    with open(IN / f"{sid}.jsonl") as fh:
        lines = [line for i, line in enumerate(fh) if a <= i < b]
    for line in lines:
        r = json.loads(line)
        base = {"sequence_id": sid, "slot_idx": r["slot_idx"], "t": r["t"], "status": r["status"],
                "guard_band": r["guard_band"]}
        if r["status"] != "ok":
            rows.append({**base, "missing_state": True, "missing_risk": True, "engine_state": None})
            continue
        f = FramePerceptionInput.model_validate(r["frame"])
        v = eng.evaluate(f)
        base["camera"] = f.camera_id
        if not v.persons:
            rows.append({**base, "missing_state": False, "missing_risk": True, "engine_state": "NO_PERSON",
                         "engine_risk": "NOT_APPLICABLE", "rule_fired": v.rule_fired, "n_persons": 0})
            continue
        for p in v.persons:
            x = p.vector.values
            bx = f.persons[p.person_index].box.xyxy
            rows.append({**base, "missing_state": False, "missing_risk": False, "track_id": f.persons[p.person_index].track_id,
                         "box_x0": bx[0], "box_y0": bx[1], "box_x1": bx[2], "box_y1": bx[3],
                         "person_index": p.person_index, "is_primary": p.person_index == v.primary_person_index,
                         "n_persons": len(v.persons), "engine_state": p.context_state.value, "engine_risk": p.risk.value,
                         "rule_fired": p.rule_fired, "frame_risk": v.risk.value, "heuristic_confidence": p.heuristic_confidence,
                         "visible_limb_fraction": 1.0 - float(np.mean(x[15:19])), **dict(zip(names, x))})
    return sid, a, pd.DataFrame(rows), time.time() - t0


def run(sequences: list[str] | None = None, workers: int = 4, force: bool = False) -> list[Path]:
    OUT.mkdir(parents=True, exist_ok=True)
    seqs = sequences or sorted(p.stem for p in IN.glob("*.jsonl"))
    todo = [s for s in seqs if force or not (OUT / f"{s}.parquet").exists()
            or (OUT / f"{s}.parquet").stat().st_mtime < (IN / f"{s}.jsonl").stat().st_mtime]
    log.info("%d sequences, %d to run", len(seqs), len(todo))
    tasks = []
    for sid in todo:
        n = sum(1 for _ in open(IN / f"{sid}.jsonl"))
        tasks += [(sid, a_, min(a_ + CHUNK, n)) for a_ in range(0, n, CHUNK)]
    parts: dict[str, list] = {}
    remaining = {sid: sum(1 for t in tasks if t[0] == sid) for sid in todo}
    written = []

    def collect(results) -> None:
        for sid, start, df, _ in results:
            parts.setdefault(sid, []).append((start, df))
            remaining[sid] -= 1
            if remaining[sid] == 0:
                out = pd.concat([d for _, d in sorted(parts.pop(sid), key=lambda x: x[0])], ignore_index=True)
                out.to_parquet(OUT / f"{sid}.parquet")
                written.append(OUT / f"{sid}.parquet")
                log.info("%s: %d rows", sid, len(out))

    if workers <= 1:
        collect(map(run_chunk, tasks))
    else:
        with mp.get_context("spawn").Pool(workers) as pool:
            collect(pool.imap_unordered(run_chunk, tasks))
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the frozen rule engine on the perception output.")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sequences", nargs="+", default=None)
    ap.add_argument("--force", action="store_true", help="re-run sequences that already have an output")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run(a.sequences, a.workers, a.force)


if __name__ == "__main__":
    main()
