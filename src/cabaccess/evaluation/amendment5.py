"""Fifth amendment: ST-GCN-style skeleton baseline on the 17 keypoints (exploratory, post hoc).
Development pool: per-fold search on the inner split (cabaccess.training.tune --protocol P1) and five-fold cross-validation
with three seeds. Held-out sets: per-split search on each split's own training data, retraining with those settings and
one scoring of the leave-one-camera-out and cross-tractor sets under the analysis ID 'amendment_5'. Refuses a second
held-out run (results/additional/test_amendment5/ exists). Comparisons are against the temporal model and
gradient boosting (development pool: Table 2 runs; held-out sets: fourth-amendment runs with the same per-split search).
Run: python -m cabaccess.evaluation.amendment5 --stage dev            (search + cross-validation)
     python -m cabaccess.evaluation.amendment5 --stage heldout --approval "<text>"
     python -m cabaccess.evaluation.amendment5 --stage summary"""
from __future__ import annotations

import argparse
import glob
import json
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from cabaccess.evaluation.metrics import cluster_bootstrap, corrected_resampled_ttest, delong_test, paired_cluster_bootstrap, proba_metrics
from cabaccess.paths import DATA, RESULTS

ADD = RESULTS / "additional"
TEST = ADD / "test_amendment5"; TUNE = ADD / "tune_a5"
A = pd.read_parquet(DATA / "splits" / "assignments.parquet").set_index("uid")[["block"]]


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True); subprocess.run(cmd, check=True)


def load(pattern: str) -> pd.DataFrame:
    fs = sorted(glob.glob(str(pattern)))
    if not fs:
        return pd.DataFrame()
    d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    return d.drop(columns=[c for c in ("block",) if c in d.columns]).merge(A, left_on="uid", right_index=True, how="left")


def score(d: pd.DataFrame) -> dict:
    pm = proba_metrics(d["y_high"], d["p_high"]); ci = cluster_bootstrap(lambda x: proba_metrics(x["y_high"], x["p_high"])["auprc"], d, "block", B=2000)
    return {"n": int(len(d)), "n_high": int(d["y_high"].sum()), "auprc": pm["auprc"], "lo": ci["lo"], "hi": ci["hi"], "auroc": pm["auroc"]}


def paired(da: pd.DataFrame, db: pd.DataFrame) -> dict:
    """a minus b on the common units: paired cluster bootstrap of PR-AUC and DeLong test of AUROC."""
    da, db = da.set_index("uid"), db.set_index("uid"); common = da.index.intersection(db.index)
    da, db = da.loc[common].reset_index(), db.loc[common].reset_index()
    pb = paired_cluster_bootstrap(lambda x: proba_metrics(x["y_high"], x["p_high"])["auprc"], da, db, "block", B=2000)
    return {"bootstrap": pb, "delong": delong_test(da["y_high"], da["p_high"], db["p_high"]), "n_common": int(len(common))}


def dev_summary() -> dict:
    root = {"stgcn": ADD / "cv" / "a5" / "P1" / "stgcn", "B5": RESULTS / "cv" / "main" / "P1" / "B5", "B3": RESULTS / "cv" / "main" / "P1" / "B3"}
    out = {m: score(load(r / "seed0" / "fold*" / "pred.parquet")) for m, r in root.items()}
    s = load(root["stgcn"] / "seed0" / "fold*" / "pred.parquet")
    for ref in ("B5", "B3"):
        out[f"stgcn − {ref}"] = paired(s, load(root[ref] / "seed0" / "fold*" / "pred.parquet"))
    fm = {}
    for m, r in root.items():                                                               # fold means over seeds (same construction as the pre-specified family)
        vals = {}
        for k in range(5):
            v = [proba_metrics(d["y_high"], d["p_high"])["auprc"] for d in (load(r / f"seed{s_}" / f"fold{k}" / "pred.parquet") for s_ in (0, 1, 2)) if not d.empty]
            if v:
                vals[k] = float(np.mean(v))
        fm[m] = vals
    out["fold_means"] = fm
    if len(fm["stgcn"]) == 5:
        out["corrected_t_stgcn_vs_B5"] = corrected_resampled_ttest(np.array([fm["stgcn"][k] for k in range(5)]), np.array([fm["B5"][k] for k in range(5)]), n_train=0.8, n_test=0.2)
    out["seed_auprc"] = {s_: score(load(root["stgcn"] / f"seed{s_}" / "fold*" / "pred.parquet"))["auprc"] for s_ in (0, 1, 2)}
    out["settings"] = {k: json.loads((TUNE / "stgcn" / f"fold{k}.json").read_text())["best_params"] for k in range(5) if (TUNE / "stgcn" / f"fold{k}.json").exists()}
    out["note"] = "exploratory, post hoc (fifth amendment); outside the pre-specified Holm family; first seed pooled, fold means over three seeds for the corrected t-test"
    return out


def heldout_summary() -> dict:
    sets = [("P4", c) for c in ("door_A", "door_B2", "mevo_A", "mevo_B")] + [("P2", d) for d in ("A", "B")]
    out = {}
    for proto, fold in sets:
        s = load(ADD / "cv" / "a5" / proto / "stgcn" / "seed0" / fold / "pred.parquet")
        if s.empty:
            continue
        rec = {"stgcn": score(s), "stgcn_seeds": [score(d)["auprc"] for d in (load(ADD / "cv" / "a5" / proto / "stgcn" / f"seed{k}" / fold / "pred.parquet") for k in (0, 1, 2)) if not d.empty]}
        for ref, lab in (("B5", "temporal model (amendment 4)"), ("B3", "gradient boosting (amendment 4)")):
            d = load(ADD / "cv" / "a4" / proto / ref / "seed0" / fold / "pred.parquet")
            if not d.empty:
                rec[ref] = {"label": lab, **score(d)}; rec[f"stgcn − {ref}"] = paired(s, d)
        key = f"holdout_{fold}" if proto == "P4" else f"train{fold}"
        f = TUNE / "stgcn" / f"{key}.json"
        rec["searched_settings"] = json.loads(f.read_text())["best_params"] if f.exists() else None
        out[f"{proto}/{fold}"] = rec
    return out


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True, choices=["dev", "heldout", "summary"]); ap.add_argument("--approval", default=None)
    a = ap.parse_args()
    py = [sys.executable, "-m"]
    if a.stage == "dev":
        run(py + ["cabaccess.training.tune", "--protocol", "P1", "--models", "stgcn", "--prep", "d1", "--out", str(TUNE)])
        run(py + ["cabaccess.training.cv", "--protocol", "P1", "--models", "stgcn", "--tuned", "--tune-root", str(TUNE), "--seeds", "0", "1", "2",
                  "--tag", "a5", "--prep", "d1", "--out-root", str(ADD), "--skip-done"])
    if a.stage == "heldout":
        if not a.approval:
            raise SystemExit("--approval is required for the held-out stage")
        if TEST.exists():
            raise SystemExit(f"{TEST} exists: amendment 5 scores the held-out sets exactly once under its own ID. Refusing.")
        TEST.mkdir(parents=True)
        (TEST / "approval.json").write_text(json.dumps({"analysis_id": "amendment_5", "approval": a.approval, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                                        "systems": ["stgcn"], "seeds": [0, 1, 2], "doc": "cabaccess.evaluation.amendment5"}, indent=1))
        for proto in ("LOCO", "P2"):
            run(py + ["cabaccess.training.tune", "--protocol", proto, "--models", "stgcn", "--prep", "d1", "--out", str(TUNE)])
        for proto in ("P4", "P2"):
            run(py + ["cabaccess.training.cv", "--protocol", proto, "--models", "stgcn", "--tuned", "--tuned-fold", "own", "--tune-root", str(TUNE),
                      "--seeds", "0", "1", "2", "--tag", "a5", "--prep", "d1", "--out-root", str(ADD)])
    S = {"development": dev_summary(), "held_out": heldout_summary() if TEST.exists() else {}}
    (ADD / "checks" / "amendment5_summary.json").write_text(json.dumps(S, indent=1, default=float))
    print(json.dumps(S, indent=1, default=float)[:5000])


if __name__ == "__main__":
    main()
