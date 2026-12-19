"""Third amendment: sizes of the dedicated conformal calibration sets, from the run records of the calibration runs
(results/cv/main_calib/<P1|P4>/B5/seed0/*/info.json), with the fraction of the training part they
take (training part = development pool minus the scored fold, from the fold's prediction file).
Writes results/analyses/calibration_sizes.json."""
import json

import pandas as pd

from cabaccess.paths import RESULTS

R = RESULTS
out = {"in_domain": {}, "leave_one_camera_out": {}}
dev = sum(len(pd.read_parquet(f)) for f in (R / "cv" / "main" / "P1" / "B5" / "seed0").glob("fold*/pred.parquet"))
for d in sorted((R / "cv" / "main_calib" / "P1" / "B5" / "seed0").glob("fold*")):
    c = json.loads((d / "info.json").read_text())["calibration"]; n_test = len(pd.read_parquet(R / "cv" / "main" / "P1" / "B5" / "seed0" / d.name / "pred.parquet"))
    out["in_domain"][d.name] = {"n_units": c["n_units"], "n_high": c["n_high"], "n_blocks": c["n_blocks"], "training_part": dev - n_test, "fraction": c["n_units"] / (dev - n_test)}
for d in sorted((R / "cv" / "main_calib" / "P4" / "B5" / "seed0").glob("*")):
    c = json.loads((d / "info.json").read_text())["calibration"]
    out["leave_one_camera_out"][d.name] = {"n_units": c["n_units"], "n_high": c["n_high"], "n_blocks": c["n_blocks"]}
out["cross_tractor"] = {}
for d in sorted((R / "cv" / "test_B5cal" / "P2" / "B5" / "seed0").glob("*")):
    c = json.loads((d / "info.json").read_text())["calibration"]
    out["cross_tractor"][f"train{d.name}"] = {k: c[k] for k in ("n_units", "n_high", "n_blocks", "used")} | ({"reason": c["reason"]} if "reason" in c else {})
fr = [v["fraction"] for v in out["in_domain"].values()]
out["in_domain_fraction_range"] = [min(fr), max(fr)]; out["development_pool"] = dev
(R / "analyses" / "calibration_sizes.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
