"""Units with more than one detected person in some frame, by sampling stratum and
camera, and among the 32 high-risk development-pool units without primary-person rule evidence (21 of them from the
alert-triggered stratum). The rule engine's output is cached for the primary person only, so whether a sampling alert
came from another track cannot be checked from cached outputs. Writes results/additional/counts/multi_person.json."""
import json

import pandas as pd

from cabaccess.paths import DATA, RESULTS
from cabaccess.training.cv import rule_evidence

summ = pd.read_parquet(DATA / "derived" / "features" / "clip_summary.parquet").set_index("uid")
lab = pd.read_parquet(DATA / "consolidated" / "labels.parquet").set_index("uid")
a = pd.read_parquet(DATA / "splits" / "assignments.parquet").set_index("uid")
core = a[a["in_core"]].copy()
core["stratum"] = lab.reindex(core.index)["v3_kind"].fillna("climb (episode)")
core["multi"] = summ.reindex(core.index)["n_persons_max"].fillna(0) >= 2
out = {"definition": "n_persons_max >= 2: at least one frame of the unit with two or more detected people (person detector, all tracks)",
       "core_units": int(len(core)), "multi_person_units": int(core["multi"].sum()),
       "by_stratum": {k: {"units": int(len(g)), "multi": int(g["multi"].sum())} for k, g in core.groupby("stratum")},
       "by_camera": {k: {"units": int(len(g)), "multi": int(g["multi"].sum())} for k, g in core.groupby("camera")}}
dev_hi = core[(core["pool"] == "dev") & (core["y_high"] == 1)]
ev = rule_evidence(dev_hi.index.tolist()); none = dev_hi[[ev[u] == 0 for u in dev_hi.index]]
out["high_without_rule_evidence"] = {"units": int(len(none)), "multi": int(none["multi"].sum()),
                                     "alert_stratum": int((none["stratum"] == "raw_hi").sum()), "alert_stratum_multi": int(((none["stratum"] == "raw_hi") & none["multi"]).sum())}
p = RESULTS / "additional" / "counts" / "multi_person.json"; p.write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
