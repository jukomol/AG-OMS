"""Conformal selective prediction on out-of-fold probabilities: a deferral rule with a distribution-free guarantee.

Setup (per outer fold, no test-set use): the other four folds' out-of-fold predictions serve as the calibration set.
Nonconformity for a unit = 1 − p(y) with p = P(High) or 1 − P(High). Split conformal gives prediction sets at level
1 − α; a unit is *deferred* when its set is not a singleton ({Low, High} or ∅). Reported: risk–coverage curves
(error rate among accepted units vs coverage) over α, High recall at 90 % and 95 % coverage, and the fraction of High
units among the deferred. Also a simple confidence-threshold deferral (max p) for comparison.
Run: ``python -m cabaccess.deferral.conformal --tag pilot --model B5_tcn``
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from cabaccess.paths import RESULTS

RES = RESULTS      # the corrected runs read and write results/


def load(tag: str, model: str, seed: int = 0) -> pd.DataFrame:
    files = sorted((RES / "cv" / tag / "P1" / model / f"seed{seed}").glob("fold*/pred.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def conformal_sets(p_cal: np.ndarray, y_cal: np.ndarray, p_test: np.ndarray, alpha: float) -> np.ndarray:
    """Split conformal with score 1 − p(y): returns [n_test, 2] bool (Low in set, High in set)."""
    s = np.where(y_cal == 1, 1 - p_cal, p_cal)
    n = len(s)
    q = np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher")
    return np.stack([p_test <= q, (1 - p_test) <= q], 1)


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="pilot"); ap.add_argument("--model", default="B5_tcn"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    df = load(a.tag, a.model, a.seed)
    out = {"model": a.model, "tag": a.tag, "n": int(len(df)), "n_high": int(df["y_high"].sum()), "curves": []}
    alphas = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3]
    for alpha in alphas:
        acc_err, cov, def_high, rec_acc = [], [], [], []
        for f in sorted(df["fold"].unique()):
            te, cal = df[df["fold"] == f], df[df["fold"] != f]
            S = conformal_sets(cal["p_high"].to_numpy(), cal["y_high"].to_numpy(int), te["p_high"].to_numpy(), alpha)
            single = S.sum(1) == 1
            pred = S[:, 1].astype(int)
            y = te["y_high"].to_numpy(int)
            acc_err.append(((pred[single] != y[single]).sum(), single.sum())); cov.append((single.sum(), len(te)))
            def_high.append((int(y[~single].sum()), int((~single).sum())))
            rec_acc.append((int(((pred == 1) & (y == 1) & single).sum()), int((y == 1).sum())))
        e = sum(x for x, _ in acc_err) / max(1, sum(n for _, n in acc_err)); c = sum(x for x, _ in cov) / sum(n for _, n in cov)
        out["curves"].append({"alpha": alpha, "coverage": c, "error_rate_accepted": e, "deferred": int(sum(n for _, n in def_high)), "deferred_high": int(sum(x for x, _ in def_high)),
                              "high_recall_among_all_counting_deferred_as_missed": sum(x for x, _ in rec_acc) / max(1, sum(n for _, n in rec_acc))})
    # confidence-threshold deferral (max probability) for comparison
    conf = np.maximum(df["p_high"], 1 - df["p_high"]).to_numpy(); y = df["y_high"].to_numpy(int); pred = (df["p_high"] >= df["threshold"]).astype(int).to_numpy()
    out["confidence_deferral"] = []
    for cv in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        acc = conf >= cv
        out["confidence_deferral"].append({"min_confidence": cv, "coverage": float(acc.mean()), "error_rate_accepted": float((pred[acc] != y[acc]).mean()) if acc.any() else np.nan,
                                           "high_recall_accepted_only": float(((pred == 1) & (y == 1) & acc).sum() / max(1, y.sum()))})
    # High recall at 90 % and 95 % coverage along the conformal curve (linear interpolation over alpha)
    cur = pd.DataFrame(out["curves"]).sort_values("coverage")
    for target in (0.90, 0.95):
        out[f"high_recall_at_coverage_{target:.2f}"] = float(np.interp(target, cur["coverage"], cur["high_recall_among_all_counting_deferred_as_missed"])) if len(cur) > 1 else np.nan
        out[f"error_rate_at_coverage_{target:.2f}"] = float(np.interp(target, cur["coverage"], cur["error_rate_accepted"])) if len(cur) > 1 else np.nan
    d = RES / "pilots"; d.mkdir(parents=True, exist_ok=True)
    (d / f"conformal_{a.tag}_{a.model}.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
