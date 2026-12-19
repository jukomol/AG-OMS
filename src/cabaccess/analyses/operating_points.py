"""The Table 2 operating-point metrics of the separate
conformal-analysis runs (trained without the conformal calibration blocks) next to the Table 2 model, first seed,
at each fold's frozen threshold (pred column of the stored out-of-fold predictions). Evaluation only.
Writes results/additional/checks/operating_points.json.
Run: python -m cabaccess.analyses.operating_points"""
from __future__ import annotations

import glob
import json

import pandas as pd

from cabaccess.paths import RESULTS

OUT = RESULTS / "additional" / "checks"


def operating(tag: str) -> dict:
    d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(RESULTS / "cv" / tag / "P1" / "B5" / "seed0" / "fold*" / "pred.parquet")))], ignore_index=True)
    y, p = d["y_high"].astype(int), d["pred"].astype(int); tp = int(((p == 1) & (y == 1)).sum())
    return {"n": int(len(d)), "n_high": int(y.sum()), "n_flagged": int(p.sum()), "recall": tp / int(y.sum()), "precision": tp / int(p.sum()), "f1": 2 * tp / int(y.sum() + p.sum())}


def main() -> None:
    out = {"table2_temporal_model": operating("main"), "conformal_analysis_runs": operating("main_calib"),
           "note": "temporal model, first seed, frozen threshold per fold; conformal-analysis runs trained without the conformal calibration blocks"}
    (OUT / "operating_points.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
