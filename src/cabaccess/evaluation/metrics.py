"""Binary metrics for the High-vs-Low task: threshold-free (AUPRC with prevalence as no-skill, AUROC, precision at recall
targets), at a threshold (recall, precision, F1, specificity, NPV, balanced accuracy, MCC, κ, accuracy), calibration
(Brier, ECE, reliability table), threshold choice for a recall target, cluster bootstrap and paired cluster bootstrap,
Nadeau–Bengio corrected resampled t-test, DeLong's test, exact McNemar, Friedman + Holm.  Pure NumPy / SciPy."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.metrics import precision_recall_curve

from cabaccess.evaluation.scoring import binary_metrics as _bm
from cabaccess.evaluation.scoring import cluster_bootstrap as _cb
from cabaccess.evaluation.scoring import proba_metrics as _pm

RECALL_TARGETS = (0.80, 0.90, 0.95)


def binary_metrics(y, pred) -> dict[str, float]:
    return _bm(y, pred)


def proba_metrics(y, p) -> dict[str, float]:
    out = _pm(y, p)
    y, p = np.asarray(y, int), np.asarray(p, float)
    if len(y) and 0 < y.sum() < len(y):
        pr, rc, _ = precision_recall_curve(y, p)
        for t in RECALL_TARGETS:
            ok = rc >= t
            out[f"precision_at_recall_{t:.2f}"] = float(pr[ok].max()) if ok.any() else float("nan")
        out["brier"] = float(np.mean((p - y) ** 2))
        out["ece"] = ece(y, p)
    return out


def ece(y, p, n_bins: int = 10) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def reliability_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    y, p = np.asarray(y, float), np.asarray(p, float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    rows = [{"bin": b, "lo": b / n_bins, "hi": (b + 1) / n_bins, "n": int((bins == b).sum()), "mean_p": float(p[bins == b].mean()) if (bins == b).any() else np.nan,
             "frac_high": float(y[bins == b].mean()) if (bins == b).any() else np.nan} for b in range(n_bins)]
    return pd.DataFrame(rows)


def choose_threshold(p, y, target_recall: float = 0.9) -> float:
    """Largest threshold t with recall(p ≥ t) ≥ target on the given (inner-validation) data; 0.5 without positives."""
    p, y = np.asarray(p, float), np.asarray(y, int)
    pos = np.sort(p[y == 1])[::-1]
    if pos.size == 0:
        return 0.5
    k = int(np.ceil(target_recall * pos.size)) - 1
    return float(pos[max(0, min(k, pos.size - 1))])


def cluster_bootstrap(fn: Callable[[pd.DataFrame], float], df: pd.DataFrame, group_col: str, B: int = 2000, seed: int = 20261013) -> dict:
    return _cb(fn, df, group_col, B=B, seed=seed)


def paired_cluster_bootstrap(fn: Callable[[pd.DataFrame], float], a: pd.DataFrame, b: pd.DataFrame, group_col: str, B: int = 2000, seed: int = 20261013) -> dict:
    """Difference fn(a) − fn(b) on the same units (aligned by index order), groups resampled jointly."""
    rng = np.random.default_rng(seed)
    groups = a[group_col].to_numpy(); uniq = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in uniq}
    diff = float(fn(a) - fn(b)); vals = []
    for _ in range(B):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([members[g] for g in pick])
        d = fn(a.iloc[idx]) - fn(b.iloc[idx])
        if np.isfinite(d):
            vals.append(d)
    vals = np.asarray(vals)
    p = float(2 * min((vals <= 0).mean(), (vals >= 0).mean())) if len(vals) else float("nan")
    return {"diff": diff, "lo": float(np.quantile(vals, 0.025)) if len(vals) else np.nan, "hi": float(np.quantile(vals, 0.975)) if len(vals) else np.nan, "p": min(1.0, p), "B": B, "n_groups": int(len(uniq))}


def corrected_resampled_ttest(a: np.ndarray, b: np.ndarray, n_train: float, n_test: float) -> dict:
    """Nadeau & Bengio (2003) corrected resampled t-test on per-fold (× seed) differences."""
    d = np.asarray(a, float) - np.asarray(b, float)
    r = len(d); m = d.mean(); v = d.var(ddof=1) if r > 1 else np.nan
    se = np.sqrt((1.0 / r + n_test / n_train) * v) if r > 1 else np.nan
    t = m / se if se and se > 0 else np.nan
    p = float(2 * sps.t.sf(abs(t), r - 1)) if np.isfinite(t) else np.nan
    return {"mean_diff": float(m), "t": float(t) if np.isfinite(t) else np.nan, "p": p, "r": int(r)}


def delong_test(y, p_a, p_b) -> dict:
    """DeLong's test for two correlated AUROCs on the same units."""
    y, p_a, p_b = np.asarray(y, int), np.asarray(p_a, float), np.asarray(p_b, float)
    pos, neg = y == 1, y == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return {"auc_a": np.nan, "auc_b": np.nan, "diff": np.nan, "z": np.nan, "p": np.nan}

    def structural(p):
        X, Y = p[pos], p[neg]
        v10 = np.array([(np.sum(x > Y) + 0.5 * np.sum(x == Y)) / len(Y) for x in X])
        v01 = np.array([(np.sum(X > yv) + 0.5 * np.sum(X == yv)) / len(X) for yv in Y])
        return v10.mean(), v10, v01
    auc_a, a10, a01 = structural(p_a); auc_b, b10, b01 = structural(p_b)
    m, n = pos.sum(), neg.sum()
    s10 = np.cov(np.stack([a10, b10])); s01 = np.cov(np.stack([a01, b01]))
    S = s10 / m + s01 / n
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = (auc_a - auc_b) / np.sqrt(var) if var > 0 else np.nan
    p = float(2 * sps.norm.sf(abs(z))) if np.isfinite(z) else np.nan
    return {"auc_a": float(auc_a), "auc_b": float(auc_b), "diff": float(auc_a - auc_b), "z": float(z) if np.isfinite(z) else np.nan, "p": p}


def mcnemar(correct_a, correct_b) -> dict:
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    k, n = min(n01, n10), n01 + n10
    p = float(min(1.0, 2 * sps.binom.cdf(k, n, 0.5))) if n else 1.0
    return {"only_a_correct": n01, "only_b_correct": n10, "p": p}


def friedman_holm(scores: dict[str, list[float]]) -> dict:
    """Friedman test across systems on per-fold scores + Holm-corrected pairwise Wilcoxon post-hoc."""
    names = list(scores); M = np.array([scores[n] for n in names]).T
    if M.shape[0] < 2 or M.shape[1] < 2:
        return {"friedman_p": np.nan, "pairs": {}}
    stat, p = sps.friedmanchisquare(*[M[:, j] for j in range(M.shape[1])])
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            d = M[:, i] - M[:, j]
            pv = sps.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
            pairs.append((f"{names[i]} vs {names[j]}", float(pv), float(d.mean())))
    pairs.sort(key=lambda t: t[1])
    out, m = {}, len(pairs)
    running = 0.0
    for r, (name, pv, md) in enumerate(pairs):
        adj = min(1.0, max(running, (m - r) * pv)); running = adj
        out[name] = {"p": pv, "p_holm": adj, "mean_diff": md}
    return {"friedman_stat": float(stat), "friedman_p": float(p), "pairs": out}
