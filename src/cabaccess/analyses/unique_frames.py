"""Unit-frames vs distinct frames with a detected primary person, for the training cameras of the
leave-one-camera-out split that holds out the tractor B in-cab camera and for that camera. A distinct frame is a
(sequence, slot) pair; overlapping units count it once. Writes results/descriptives/unique_frames.json."""
import glob
import json

import numpy as np
import pandas as pd

from cabaccess.paths import DATA, RESULTS
from cabaccess.training.data import frames

lab = pd.read_parquet(DATA / "consolidated" / "labels.parquet"); core = lab[lab["in_core"]]
fr = frames(); out = {}
for name, sel in (("training_cameras_holdout_mevo_B", core["camera"] != "mevo_B"), ("mevo_B", core["camera"] == "mevo_B"), ("all", core["camera"].notna())):
    unit_frames, distinct = 0, set()
    for r in core[sel].itertuples():
        X, v = fr[r.uid]
        assert len(v) == r.end_slot - r.start_slot + 1, r.uid
        idx = np.flatnonzero(v); unit_frames += len(idx)
        distinct.update((r.sequence_id, int(r.start_slot + i)) for i in idx)
    out[name] = {"unit_frames": int(unit_frames), "distinct_frames": len(distinct), "units": int(sel.sum())}
dev = pd.concat([pd.read_parquet(f) for f in glob.glob(str(RESULTS / "cv" / "main" / "P1" / "B5" / "seed0" / "fold*" / "pred.parquet"))])["uid"]
out["development_pool_units_without_detected_person"] = int(sum(1 for u in dev if not fr[u][1].any()))      # no keypoint confidence (Figure 5b tertiles)
asg = pd.read_parquet(DATA / "splits" / "assignments.parquet"); dv = asg[asg["pool"] == "dev"]
SS = {f: set(g["session"]) for f, g in dv.groupby("p1_fold")}; fl = sorted(SS)
out["fold_pairs_sharing_a_recording_session"] = int(sum(len(SS[x] & SS[y]) > 0 for i, x in enumerate(fl) for y in fl[i + 1:]))
out["fold_pairs"] = len(fl) * (len(fl) - 1) // 2
tb = asg[asg["pool"] == "v4test"]; out["fixed_test_blocks_units"] = {"clips": int((tb["unit"] == "clip").sum()), "climbs": int((tb["unit"] == "episode").sum())}      # climbs = labelled climb episodes inside the fixed-test-set blocks
p = RESULTS / "descriptives" / "unique_frames.json"
p.write_text(json.dumps(out, indent=1)); print(out)
