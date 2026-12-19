"""Convert the perception output (``data/processed/raw_perception/<sequence>.jsonl``: frozen perception on every
10 Hz frame, with tracker ids, machinery masks, door score and grip scores) into the perception cache used by the
feature layer, in ``data/derived/perception/``:

  slots/<sequence>.parquet    one row per frame: slot_idx, t, status (ok | missing | skipped), guard_band, n_persons, door_open_score
  persons/<sequence>.parquet  one row per person and frame: track_id, box, detection score, 17 x (x, y, conf), grip LH/RH
  masks/<sequence>.parquet    one row per machinery instance and frame: cls, score, COCO RLE (full resolution)
  zones.json                  per-camera zones as stored in the perception output
  manifest.json               source files with SHA-256, row counts, conversion time

Run: ``python -m cabaccess.perception.cache``
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from cabaccess.paths import DATA

SRC = DATA / "processed" / "raw_perception"
DST = DATA / "derived" / "perception"
KP = [f"k{a}{j}" for j in range(17) for a in ("x", "y", "c")]


def sha256(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def convert(seq_file: Path) -> dict:
    sid = seq_file.stem
    slots, persons, masks, zones = [], [], [], None
    with open(seq_file) as fh:
        for line in fh:
            r = json.loads(line)
            fr = r.get("frame")
            slots.append({"slot_idx": int(r["slot_idx"]), "t": float(r["t"]), "status": r["status"], "guard_band": bool(r["guard_band"]),
                          "n_persons": len(fr["persons"]) if fr else 0, "door_open_score": fr["door_open_score"] if fr else None,
                          "image_h": fr["image_size"][0] if fr else None, "image_w": fr["image_size"][1] if fr else None})
            if not fr:
                continue
            if zones is None and fr.get("zones"):
                zones = fr["zones"]
            for i, p in enumerate(fr["persons"]):
                b = p["box"]["xyxy"]
                row = {"slot_idx": int(r["slot_idx"]), "person_idx": i, "track_id": p.get("track_id"), "x0": b[0], "y0": b[1], "x1": b[2], "y1": b[3],
                       "det_score": p["box"]["score"], "grip_LH": (p.get("grip") or {}).get("LH"), "grip_RH": (p.get("grip") or {}).get("RH")}
                for j, (x, y, c) in enumerate(p["keypoints"]["xyc"]):
                    row[f"kx{j}"], row[f"ky{j}"], row[f"kc{j}"] = x, y, c
                persons.append(row)
            for m in fr["machinery"]:
                rle = m["rle"]
                masks.append({"slot_idx": int(r["slot_idx"]), "cls": m["cls"], "score": float(m["score"]), "rle_h": rle["size"][0], "rle_w": rle["size"][1], "rle_counts": rle["counts"]})
    for name, rows in (("slots", slots), ("persons", persons), ("masks", masks)):
        (DST / name).mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(rows)
        if name == "persons" and df.empty:
            df = pd.DataFrame(columns=["slot_idx", "person_idx", "track_id", "x0", "y0", "x1", "y1", "det_score", "grip_LH", "grip_RH", *KP])
        if name == "masks" and df.empty:
            df = pd.DataFrame(columns=["slot_idx", "cls", "score", "rle_h", "rle_w", "rle_counts"])
        df.insert(0, "sequence_id", sid)
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), DST / name / f"{sid}.parquet", compression="zstd")
    st = pd.DataFrame(slots)["status"].value_counts().to_dict()
    return {"sequence_id": sid, "src": seq_file.name, "sha256": sha256(seq_file), "bytes": seq_file.stat().st_size, "slots": len(slots), "status": st,
            "person_rows": len(persons), "mask_rows": len(masks), "zones": zones}


def main() -> None:
    t0 = time.time()
    DST.mkdir(parents=True, exist_ok=True)
    files = sorted(SRC.glob("*.jsonl"))
    entries, zones = [], {}
    for f in files:
        done = f.with_suffix(".done")
        e = convert(f)
        e["done"] = json.loads(done.read_text()) if done.exists() else None
        if e["zones"]:
            zones[e["zones"]["camera_id"]] = e["zones"]
        del e["zones"]
        entries.append(e)
        print(f"{e['sequence_id']}: slots {e['slots']} {e['status']} persons {e['person_rows']} masks {e['mask_rows']}")
    (DST / "zones.json").write_text(json.dumps(zones, indent=1))
    man = {"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "seconds": round(time.time() - t0, 1), "n_sequences": len(entries),
           "slots": int(sum(e["slots"] for e in entries)), "person_rows": int(sum(e["person_rows"] for e in entries)), "mask_rows": int(sum(e["mask_rows"] for e in entries)),
           "status_totals": pd.DataFrame([e["status"] for e in entries]).fillna(0).sum().astype(int).to_dict(), "entries": entries}
    (DST / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({k: v for k, v in man.items() if k != "entries"}, indent=1))


if __name__ == "__main__":
    main()
