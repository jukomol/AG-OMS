"""How each camera's facing reference and mount geometry were set.
Counts of development frames of the perception training frames labelled facing the machine (inward) and facing away (outward) per camera, the
frozen reference vectors, and the number of annotated images and ground-labelled persons behind each mount's zones.
Read-only. Writes additional/counts/facing_reference_counts.json under the results root.
Run: python -m cabaccess.analyses.facing_reference"""
from __future__ import annotations

import json
import re

import pandas as pd
import yaml

from cabaccess.paths import CONFIGS, DATA, RESULTS

OUT = RESULTS / "additional" / "counts" / "facing_reference_counts.json"


def main() -> None:
    from cabaccess.rules.inputs import d1_images, d1_labels
    lab = d1_labels(); ims = pd.DataFrame(d1_images()).set_index("image").join(lab[["body_orientation"]])
    dev = ims[ims["split"] == "dev"]
    counts = {cam: {o: int(((g["body_orientation"] == o)).sum()) for o in ("inward", "outward")} for cam, g in dev.groupby("camera")}
    ref = yaml.safe_load((CONFIGS / "rule_engine.yaml").read_text())["facing_reference"]
    zones = json.loads((DATA / "interim" / "zones.json").read_text())
    geom = {cam: {"n_images": int(z["n_images"]), "ground_labelled_persons": int(re.search(r"n=(\d+)", z["ground_end_source"]).group(1))} for cam, z in zones.items()}
    out = {"dev_orientation_counts": counts, "reference_vectors": ref, "zones": geom,
           "rule": "per camera: mean chest direction of the primary operator in development frames labelled inward minus outward, normalized; at least 3 of each, otherwise the pooled vector ",
           "sources": ["data/interim/d1_labels.parquet", "configs/rule_engine.yaml", "data/interim/zones.json"]}
    OUT.parent.mkdir(parents=True, exist_ok=True); OUT.write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1)[:1500])


if __name__ == "__main__":
    main()
