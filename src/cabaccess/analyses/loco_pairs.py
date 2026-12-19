"""Third amendment: pre-specified held-out comparisons on leave-one-camera-out (analysis plan: paired cluster bootstrap,
DeLong, McNemar on held-out data), which the report computed only for the adaptation variants. Gradient boosting and
the rule engine against the proposed model (TCN configuration, corrected coding), per held-out camera, first seed.
Writes results/analyses/loco_pairs.json (system minus proposed)."""
import json

from cabaccess.evaluation.metrics import delong_test, mcnemar, paired_cluster_bootstrap, proba_metrics
from cabaccess.evaluation.report import RES, align, load_protocol
from cabaccess.training.cv import load_units

assign, _ = load_units()
meta = assign.set_index("uid")[["block"]]
p4 = load_protocol("P4")
p4 = p4.drop(columns=[c for c in ("block",) if c in p4.columns]).merge(meta, left_on="uid", right_index=True, how="left")
out = {}
for cam in ("holdout_door_A", "holdout_door_B2", "holdout_mevo_A", "holdout_mevo_B"):
    for sysm in ("B3", "B0"):
        a = p4[(p4["model"] == sysm) & (p4["fold"] == cam)]; b = p4[(p4["model"] == "B5") & (p4["fold"] == cam)]
        a, b = a[a["seed"] == a["seed"].min()], b[b["seed"] == b["seed"].min()]
        a, b = align(a, b)
        pb = paired_cluster_bootstrap(lambda d: proba_metrics(d["y_high"], d["p_high"])["auprc"], a, b, "block", B=2000)
        dl = delong_test(a["y_high"], a["p_high"], b["p_high"]); mc = mcnemar(a["pred"] == a["y_high"], b["pred"] == b["y_high"])
        out[f"{sysm} − B5 ({cam.replace('holdout_', '')})"] = {"n": int(len(a)), "n_blocks": int(a["block"].nunique()), "bootstrap_auprc": pb, "delong": dl, "mcnemar": mc}
        print(cam, sysm, len(a), {k: round(v, 3) for k, v in pb.items() if isinstance(v, float)}, "DeLong p", round(dl["p"], 3), mc)
p = RES / "analyses" / "loco_pairs.json"
p.write_text(json.dumps(out, indent=1, default=float)); print("wrote", p)
