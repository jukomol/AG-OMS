"""Summarise CV predictions: pooled out-of-fold metrics per model (seed 0 and the seed ensemble) with cluster-bootstrap
CIs over blocks, mean ± SD over folds × seeds, operating points. Run: ``python -m cabaccess.training.summary --tag main``"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from cabaccess.evaluation.metrics import binary_metrics, cluster_bootstrap, proba_metrics
from cabaccess.paths import RESULTS

RES = RESULTS      # corrected runs (third amendment) read and write here


def load(tag: str, protocol: str) -> pd.DataFrame:
    files = sorted((RES / "cv" / tag / protocol).glob("*/seed*/*/pred.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else pd.DataFrame()


def summarise(df: pd.DataFrame, B: int = 500) -> pd.DataFrame:
    rows = []
    for m, g in df.groupby("model"):
        per = []
        for (s, f), gg in g.groupby(["seed", "fold"]):
            pm, bm = proba_metrics(gg["y_high"], gg["p_high"]), binary_metrics(gg["y_high"], gg["pred"])
            per.append({"auprc": pm["auprc"], "auroc": pm["auroc"], "recall": bm["high_recall"], "precision": bm["high_precision"], "f1": bm["high_f1"]})
        per = pd.DataFrame(per)
        g0 = g[g["seed"] == g["seed"].min()]
        pm0, bm0 = proba_metrics(g0["y_high"], g0["p_high"]), binary_metrics(g0["y_high"], g0["pred"])
        ci = cluster_bootstrap(lambda d: proba_metrics(d["y_high"], d["p_high"])["auprc"], g0, "block", B=B)
        ens = g.groupby("uid").agg(p_high=("p_high", "mean"), y_high=("y_high", "first"), threshold=("threshold", "mean"), block=("block", "first")).reset_index()
        ens["pred"] = (ens["p_high"] >= ens["threshold"]).astype(int)
        pme, bme = proba_metrics(ens["y_high"], ens["p_high"]), binary_metrics(ens["y_high"], ens["pred"])
        rows.append({"model": m, "folds×seeds": len(per), "AUPRC CV": f"{per['auprc'].mean():.3f} ± {per['auprc'].std():.3f}", "AUROC CV": f"{per['auroc'].mean():.3f} ± {per['auroc'].std():.3f}",
                     "recall CV": f"{per['recall'].mean():.3f} ± {per['recall'].std():.3f}", "precision CV": f"{per['precision'].mean():.3f} ± {per['precision'].std():.3f}",
                     "AUPRC pooled (seed 0) [95% CI]": f"{pm0['auprc']:.3f} [{ci['lo']:.3f}, {ci['hi']:.3f}]", "AUROC pooled": round(pm0["auroc"], 3), "recall pooled": round(bm0["high_recall"], 3), "precision pooled": round(bm0["high_precision"], 3), "F1 pooled": round(bm0["high_f1"], 3),
                     "P@R0.90 pooled": round(pm0.get("precision_at_recall_0.90", np.nan), 3), "ECE pooled": round(pm0.get("ece", np.nan), 3),
                     "AUPRC ensemble": round(pme["auprc"], 3), "recall ensemble": round(bme["high_recall"], 3), "precision ensemble": round(bme["high_precision"], 3), "n": int(len(g0)), "n High": int(g0["y_high"].sum()), "prevalence": round(float(g0["y_high"].mean()), 3)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="main"); ap.add_argument("--protocol", default="P1"); ap.add_argument("--B", type=int, default=500)
    a = ap.parse_args()
    df = load(a.tag, a.protocol)
    if df.empty:
        print("no predictions"); return
    t = summarise(df, a.B)
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40)
    print(t.to_string(index=False))
    out = RES / "cv" / a.tag / f"summary_{a.protocol}.csv"; t.to_csv(out, index=False); print("wrote", out)


if __name__ == "__main__":
    main()
