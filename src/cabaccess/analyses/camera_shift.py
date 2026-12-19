"""Third amendment, A8 diagnostic: how unlabelled footage on each camera differs from that camera's labelled units, per
continuous channel (difference of means in units of the labelled-unit standard deviation). Labels are not used beyond
unit membership. Writes analyses/a8_shift.csv (under the results root) and a8_shift_summary.json."""
import json

import numpy as np
import pandas as pd

from cabaccess.paths import DATA, RESULTS
from cabaccess.training.data import binary_channels, channels, frames

RR = RESULTS / "analyses"
feat = DATA / "derived" / "features"
pu = pd.read_parquet(feat / "pseudo_units.parquet"); z = np.load(feat / "pseudo_frames.npz")
lab = pd.read_parquet(DATA / "consolidated" / "labels.parquet"); core = lab[lab["in_core"]]
ch = channels(); names = ch["channels"]; groups = ch["groups"]; gof = {c: g for g, cs in groups.items() for c in cs}
binc = set(binary_channels()); fr = frames(); rows, summ = [], {}
for cam in sorted(core["camera"].unique()):
    L = core[core["camera"] == cam]; s0, s1 = L["t_abs_start"].to_numpy() - 10.0, L["t_abs_end"].to_numpy() + 10.0
    g = pu[pu["camera"] == cam]
    g = g[[not ((r.t_abs_end >= s0) & (r.t_abs_start <= s1)).any() for r in g.itertuples()]]
    F = np.concatenate([z[f"{u}|X"][z[f"{u}|valid"]] for u in g["uid"] if z[f"{u}|valid"].any()], 0)
    U = np.concatenate([fr[u][0][fr[u][1]] for u in L["uid"] if u in fr and fr[u][1].any()], 0)
    mu_u, sd_u, mu_f = U.mean(0), U.std(0), F.mean(0)
    for i, n in enumerate(names):
        rows.append({"camera": cam, "channel": n, "group": gof.get(n, ""), "binary": n in binc, "mean_units": float(mu_u[i]), "sd_units": float(sd_u[i]),
                     "mean_footage": float(mu_f[i]), "sd_footage": float(F[:, i].std()), "shift_sd": float((mu_f[i] - mu_u[i]) / sd_u[i]) if sd_u[i] > 1e-8 else float("nan")})
    d = pd.DataFrame([r for r in rows if r["camera"] == cam and not r["binary"]])
    summ[cam] = {"frames_units": int(len(U)), "frames_footage": int(len(F)), "median_abs_shift_sd": float(d["shift_sd"].abs().median()),
                 "n_continuous_abs_shift_gt_1sd": int((d["shift_sd"].abs() > 1).sum()), "n_continuous": int(len(d)),
                 "top": d.reindex(d["shift_sd"].abs().sort_values(ascending=False).index).head(8)[["channel", "group", "shift_sd"]].round(2).to_dict("records")}
pd.DataFrame(rows).to_csv(RR / "a8_shift.csv", index=False)
json.dump(summ, open(RR / "a8_shift_summary.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
