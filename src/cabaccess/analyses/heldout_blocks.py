"""Number of time blocks (the cluster-bootstrap resampling unit) in each held-out set,
from the stored held-out predictions of the proposed model (corrected runs). Writes
additional/counts/heldout_blocks.json under the results root."""
import glob
import json

import pandas as pd

from cabaccess.paths import DATA, RESULTS

R = RESULTS / "cv" / "test"
a = pd.read_parquet(DATA / "splits" / "assignments.parquet").set_index("uid")
out = {}
for f in sorted(glob.glob(str(R.parent / "main" / "P4" / "B5" / "seed0" / "*" / "pred.parquet"))) + sorted(glob.glob(str(R / "P2" / "B5" / "seed0" / "*" / "pred.parquet"))):
    d = pd.read_parquet(f); key = ("P4/" if "/P4/" in f else "P2/train") + f.split("/")[-2]
    out[key] = {"units": int(len(d)), "high": int(d["y_high"].sum()), "blocks": int(a.reindex(d["uid"])["block"].nunique())}
p = RESULTS / "additional" / "counts" / "heldout_blocks.json"; p.write_text(json.dumps(out, indent=1)); print(out)
