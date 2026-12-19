"""Fourth amendment: held-out sensitivity analysis with hyper-parameters searched on each held-out
split's own training data. Searches (cabaccess.training.tune --protocol LOCO / P2, held-out units untouched), retrains
gradient boosting (B3) and the temporal model (B5, TCN configuration) with those settings, scores the leave-one-camera-
out and cross-tractor sets once under the analysis ID 'amendment_4', and writes a summary next to the third-amendment
values. Refuses a second run (results/additional/test_amendment4/ exists).
Run: python -m cabaccess.evaluation.amendment4 --approval "<text>" """
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

import pandas as pd

from cabaccess.evaluation.metrics import cluster_bootstrap, delong_test, mcnemar, paired_cluster_bootstrap, proba_metrics
from cabaccess.paths import DATA, RESULTS

ADD = RESULTS / "additional"
TEST = ADD / "test_amendment4"; TUNE = ADD / "tune_heldout"


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True); subprocess.run(cmd, check=True)


def preds(root, tag, proto, model, fold, seed=0) -> pd.DataFrame:
    f = root / "cv" / tag / proto / model / f"seed{seed}" / fold / "pred.parquet"
    return pd.read_parquet(f) if f.exists() else pd.DataFrame()


def summary() -> dict:
    a = pd.read_parquet(DATA / "splits" / "assignments.parquet").set_index("uid")[["block"]]
    sets = [("P4", c) for c in ("door_A", "door_B2", "mevo_A", "mevo_B")] + [("P2", d) for d in ("A", "B")]
    out = {}
    for proto, fold in sets:
        key = f"{proto}/{fold}"; rec = {}
        for label, root, tag, tag3 in (("amendment_4", ADD, "a4", None), ("amendment_3", RESULTS, "main" if proto == "P4" else "test", None)):
            res = {}
            for m in ("B3", "B5"):
                d = preds(root, tag, proto, m, fold)
                if d.empty:
                    continue
                d = d.drop(columns=[c for c in ("block",) if c in d.columns]).merge(a, left_on="uid", right_index=True, how="left")
                pm = proba_metrics(d["y_high"], d["p_high"]); ci = cluster_bootstrap(lambda x: proba_metrics(x["y_high"], x["p_high"])["auprc"], d, "block", B=2000)
                seeds = [proba_metrics(s["y_high"], s["p_high"])["auprc"] for s in (preds(root, tag, proto, m, fold, k) for k in (0, 1, 2)) if not s.empty]
                res[m] = {"auprc": pm["auprc"], "lo": ci["lo"], "hi": ci["hi"], "auroc": pm["auroc"], "seeds": seeds, "n": int(len(d)), "n_high": int(d["y_high"].sum()), "_d": d}
            if "B3" in res and "B5" in res:
                da, db = res["B3"]["_d"].set_index("uid"), res["B5"]["_d"].set_index("uid"); common = da.index.intersection(db.index)
                da, db = da.loc[common].reset_index(), db.loc[common].reset_index()
                pb = paired_cluster_bootstrap(lambda x: proba_metrics(x["y_high"], x["p_high"])["auprc"], da, db, "block", B=2000)
                res["B3 − B5"] = {"bootstrap": pb, "delong": delong_test(da["y_high"], da["p_high"], db["p_high"]), "mcnemar": mcnemar(da["pred"] == da["y_high"], db["pred"] == db["y_high"])}
            for m in ("B3", "B5"):
                res.get(m, {}).pop("_d", None)
            rec[label] = res
        hp = {m: json.loads((TUNE / mk / f"{'holdout_' + fold if proto == 'P4' else 'train' + fold}.json").read_text())["best_params"] for m, mk in (("B3", "B3"), ("B5", "B5_tcn"))
              if (TUNE / mk / f"{'holdout_' + fold if proto == 'P4' else 'train' + fold}.json").exists()}
        rec["searched_settings"] = hp; out[key] = rec
    return out


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--approval", required=True); ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    if not a.summary_only:
        if TEST.exists():
            raise SystemExit(f"{TEST} exists: amendment 4 scores the held-out sets exactly once under its own ID. Refusing.")
        TEST.mkdir(parents=True)
        (TEST / "approval.json").write_text(json.dumps({"analysis_id": "amendment_4", "approval": a.approval, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                                        "systems": ["B3", "B5 (TCN configuration)"], "seeds": [0, 1, 2], "doc": "docs/amendment_4.md"}, indent=1))
        py = [sys.executable, "-m"]
        for proto in ("LOCO", "P2"):
            run(py + ["cabaccess.training.tune", "--protocol", proto, "--models", "B3", "B5_tcn", "--prep", "d1", "--out", str(TUNE)])
        for proto in ("P4", "P2"):
            run(py + ["cabaccess.training.cv", "--protocol", proto, "--models", "B3", "B5", "--tuned", "--tuned-fold", "own", "--tune-root", str(TUNE),
                      "--seeds", "0", "1", "2", "--tag", "a4", "--prep", "d1", "--out-root", str(ADD)])
    S = summary(); (TEST / "a4_summary.json").write_text(json.dumps(S, indent=1, default=float)); print(json.dumps(S, indent=1, default=float)[:4000])


if __name__ == "__main__":
    main()
