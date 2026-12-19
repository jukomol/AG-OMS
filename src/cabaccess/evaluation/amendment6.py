"""Sixth amendment: exploratory rule-engine variant that also fires on the contact medium alert.
Definition fixed before running: e'_t = 1 if the rule engine's highest alert (HIGH) or
its "fewer than three contacts" medium alert (rule R5) fires on the primary person in frame t; unit score
s' = 0.5 + 0.5·mean_t e'_t if any e'_t = 1, else 0 (Eq. 7 form), threshold 0.5. No tuning, no training.
Development pool: the same units as the rule engine's out-of-fold predictions (cv/main/P1/B0, seed 0). Held-out sets:
the same units as the rule engine's leave-one-camera-out and cross-tractor predictions, scored once under the analysis ID
'amendment_6' (refuses a second run). Writes results/additional/test_amendment6/ and
results/additional/checks/amendment6_summary.json.
Run: python -m cabaccess.evaluation.amendment6 --approval "<text>" """
from __future__ import annotations

import argparse
import glob
import json
import time

import pandas as pd

from cabaccess.evaluation.metrics import binary_metrics, cluster_bootstrap, paired_cluster_bootstrap, proba_metrics
from cabaccess.paths import DATA, RESULTS
from cabaccess.training.data import channels, frames

ADD = RESULTS / "additional"
TEST = ADD / "test_amendment6"
A = pd.read_parquet(DATA / "splits" / "assignments.parquet").set_index("uid")


def variant_scores(uids: list[str]) -> pd.DataFrame:
    ch = channels()["channels"]; ih, i5 = ch.index("eng_risk_HIGH"), ch.index("eng_rule_R5_lt3_contacts")
    F = frames(); rows = []
    for u in uids:
        X, v = F[u]
        e = ((X[:, ih] > 0.5) | (X[:, i5] > 0.5)) & v.astype(bool)
        frac = float(e.sum() / v.sum()) if v.any() else 0.0
        fire = bool(e.any())
        rows.append({"uid": u, "p_high": 0.5 + 0.5 * frac if fire else 0.5 * frac, "pred": int(fire)})
    return pd.DataFrame(rows)


def load(pattern) -> pd.DataFrame:
    fs = sorted(glob.glob(str(pattern)))
    d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    return d.drop(columns=[c for c in ("block",) if c in d.columns])


def score(d: pd.DataFrame) -> dict:
    d = d.merge(A[["block"]], left_on="uid", right_index=True, how="left")
    pm = proba_metrics(d["y_high"], d["p_high"]); bm = binary_metrics(d["y_high"], d["pred"])
    ci = cluster_bootstrap(lambda x: proba_metrics(x["y_high"], x["p_high"])["auprc"], d, "block", B=2000)
    return {"n": int(len(d)), "n_high": int(d["y_high"].sum()), "auprc": pm["auprc"], "lo": ci["lo"], "hi": ci["hi"], "auroc": pm["auroc"],
            "recall": bm["high_recall"], "precision": bm["high_precision"]}


def compare(base: pd.DataFrame) -> dict:
    """Variant vs the original rule engine on the same units (base: the rule engine's stored predictions)."""
    var = variant_scores(base["uid"].tolist()).merge(base[["uid", "y_high"]], on="uid")
    out = {"variant": score(var), "rule_engine": score(base[["uid", "y_high", "p_high", "pred"]])}
    a = var.merge(A[["block"]], left_on="uid", right_index=True); b = base.merge(A[["block"]], left_on="uid", right_index=True)
    a, b = a.set_index("uid").loc[b["uid"]].reset_index(), b.reset_index(drop=True)
    out["variant − rule_engine"] = paired_cluster_bootstrap(lambda x: proba_metrics(x["y_high"], x["p_high"])["auprc"], a, b, "block", B=2000)
    return out, var


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--approval", required=True); a = ap.parse_args()
    if TEST.exists():
        raise SystemExit(f"{TEST} exists: amendment 6 scores the held-out sets exactly once under its own ID. Refusing.")
    TEST.mkdir(parents=True)
    (TEST / "approval.json").write_text(json.dumps({"analysis_id": "amendment_6", "approval": a.approval, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                                    "definition": "fixed before running (module docstring)", "doc": "cabaccess.evaluation.amendment6"}, indent=1))
    S = {"development": {}, "held_out": {}}
    base = load(RESULTS / "cv" / "main" / "P1" / "B0" / "seed0" / "fold*" / "pred.parquet")
    S["development"], var = compare(base)
    from cabaccess.analyses.posthoc import meta  # direction known or estimated, as in the subgroup analysis
    M = meta()
    for d_ in ("egress", "ingress"):
        uids = set(M.index[M["direction_any"] == d_])
        sub_v, sub_b = var[var["uid"].isin(uids)], base[base["uid"].isin(uids)]
        S["development"][f"auroc_{d_}"] = {"variant": proba_metrics(sub_v["y_high"], sub_v["p_high"])["auroc"], "rule_engine": proba_metrics(sub_b["y_high"], sub_b["p_high"])["auroc"],
                                            "n": int(len(sub_v)), "n_high": int(sub_v["y_high"].sum())}
    var.to_parquet(TEST / "dev_pred.parquet")
    for key, pat in [(f"P4/{c}", RESULTS / "cv" / "main" / "P4" / "B0" / "seed0" / c / "pred.parquet") for c in ("door_A", "door_B2", "mevo_A", "mevo_B")] + \
                    [(f"P2/{d}", RESULTS / "cv" / "test" / "P2" / "B0" / "seed0" / d / "pred.parquet") for d in ("A", "B")]:
        res, v = compare(load(pat)); S["held_out"][key] = res; v.to_parquet(TEST / f"{key.replace('/', '_')}_pred.parquet")
    S["note"] = "exploratory, post hoc (sixth amendment); fixed definition; outside the pre-specified family; first seed of the rule engine's stored predictions as unit lists and baseline"
    (ADD / "checks" / "amendment6_summary.json").write_text(json.dumps(S, indent=1, default=float))
    print(json.dumps(S, indent=1, default=float)[:3500])


if __name__ == "__main__":
    main()
