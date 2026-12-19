"""Shared helpers for reading the outputs of the earlier stages (rule engine, clip labelling, episode Transformer) and scoring them
under the binary scheme of this study.

Label codes: three-class 0 = LOW, 1 = MEDIUM, 2 = HIGH (−1 unknown); binary 0 = Low (= LOW + MEDIUM), 1 = High.
Everything here is pure NumPy / pandas so it can be unit-tested on synthetic data.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score  # sklearn kept for the test cross-check

RISK3 = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "low": 0, "medium": 1, "high": 2, "NOT_APPLICABLE": 0}
NAMES3 = ("LOW", "MEDIUM", "HIGH")
NAMES2 = ("Low", "High")


def to_code3(values) -> np.ndarray:
    """Strings or ints → three-class codes (unknown → −1)."""
    out = []
    for v in values:
        if isinstance(v, str):
            out.append(RISK3.get(v, -1))
        elif v is None or (isinstance(v, float) and np.isnan(v)):
            out.append(-1)
        else:
            out.append(int(v))
    return np.asarray(out, int)


def collapse(y3) -> np.ndarray:
    """Three classes → two: HIGH → 1, LOW and MEDIUM → 0, unknown (−1) stays −1."""
    y3 = np.asarray(y3, int)
    return np.where(y3 == 2, 1, np.where(y3 >= 0, 0, -1)).astype(int)


def confusion3(y3, p3) -> pd.DataFrame:
    y3, p3 = np.asarray(y3, int), np.asarray(p3, int)
    cm = np.zeros((3, 3), int)
    for a, b in zip(y3, p3):
        if a >= 0 and b >= 0:
            cm[a, b] += 1
    return pd.DataFrame(cm, index=[f"true_{n}" for n in NAMES3], columns=[f"pred_{n}" for n in NAMES3])


def confusion2(y2, p2) -> pd.DataFrame:
    y2, p2 = np.asarray(y2, int), np.asarray(p2, int)
    cm = np.zeros((2, 2), int)
    for a, b in zip(y2, p2):
        if a >= 0 and b >= 0:
            cm[a, b] += 1
    return pd.DataFrame(cm, index=[f"true_{n}" for n in NAMES2], columns=[f"pred_{n}" for n in NAMES2])


def medium_share(y3, p3) -> dict[str, float]:
    """How much of a three-class system's error involves MEDIUM.

    An error "involves MEDIUM" when the true or the predicted class is MEDIUM. Errors are split into MEDIUM↔LOW,
    MEDIUM↔HIGH and LOW↔HIGH; the last group is the only one that survives the binary collapse. ``errors_removed_by_collapse``
    counts three-class errors that become correct under Low + Medium → Low (MEDIUM↔LOW confusions); MEDIUM↔HIGH
    confusions stay errors (they become Low↔High errors).
    """
    y3, p3 = np.asarray(y3, int), np.asarray(p3, int)
    ok = (y3 >= 0) & (p3 >= 0)
    y3, p3 = y3[ok], p3[ok]
    err = y3 != p3
    n_err = int(err.sum())
    m_l = int((err & (((y3 == 1) & (p3 == 0)) | ((y3 == 0) & (p3 == 1)))).sum())
    m_h = int((err & (((y3 == 1) & (p3 == 2)) | ((y3 == 2) & (p3 == 1)))).sum())
    l_h = int((err & (((y3 == 0) & (p3 == 2)) | ((y3 == 2) & (p3 == 0)))).sum())
    assert m_l + m_h + l_h == n_err
    y2, p2 = collapse(y3), collapse(p3)
    n_err2 = int((y2 != p2).sum())
    return {"n": int(len(y3)), "n_errors_3class": n_err, "errors_medium_low": m_l, "errors_medium_high": m_h,
            "errors_low_high": l_h, "share_errors_involving_medium": (m_l + m_h) / n_err if n_err else float("nan"),
            "n_errors_binary": n_err2, "errors_removed_by_collapse": n_err - n_err2,
            "share_errors_removed_by_collapse": (n_err - n_err2) / n_err if n_err else float("nan"),
            "accuracy_3class": float((y3 == p3).mean()), "accuracy_binary": float((y2 == p2).mean()),
            "n_medium_true": int((y3 == 1).sum()), "n_medium_pred": int((p3 == 1).sum()),
            "medium_recall": float(((y3 == 1) & (p3 == 1)).sum() / max(1, (y3 == 1).sum())),
            "medium_precision": float(((y3 == 1) & (p3 == 1)).sum() / max(1, (p3 == 1).sum()))}


def macro_f1_3(y3, p3) -> float:
    y3, p3 = np.asarray(y3, int), np.asarray(p3, int)
    f1s = []
    for c in (0, 1, 2):
        tp = ((y3 == c) & (p3 == c)).sum(); fp = ((y3 != c) & (p3 == c)).sum(); fn = ((y3 == c) & (p3 != c)).sum()
        if (y3 == c).sum() == 0 and (p3 == c).sum() == 0:
            continue
        f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return float(np.mean(f1s)) if f1s else float("nan")


def binary_metrics(y2, p2) -> dict[str, float]:
    y, p = np.asarray(y2, int), np.asarray(p2, int)
    ok = (y >= 0) & (p >= 0)
    y, p = y[ok], p[ok]
    tp = int(((y == 1) & (p == 1)).sum()); fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum()); tn = int(((y == 0) & (p == 0)).sum())
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    npv = tn / (tn + fn) if (tn + fn) else float("nan")
    n = tp + fp + fn + tn
    den = float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / np.sqrt(den) if den > 0 else float("nan")          # closed form (= sklearn's)
    po = (tp + tn) / n if n else float("nan")
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n) if n else float("nan")
    kappa = (po - pe) / (1 - pe) if n and pe < 1 else float("nan")                  # Cohen's kappa, closed form
    return {"n": int(n), "n_high": int((y == 1).sum()), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "high_recall": recall, "high_precision": precision, "high_f1": f1, "specificity": spec, "npv": npv,
            "balanced_accuracy": float(np.nanmean([recall, spec])), "mcc": float(mcc), "kappa": float(kappa),
            "accuracy": float(po)}


def proba_metrics(y2, score) -> dict[str, float]:
    y, s = np.asarray(y2, int), np.asarray(score, float)
    ok = (y >= 0) & np.isfinite(s)
    y, s = y[ok], s[ok]
    if len(y) == 0 or y.min() == y.max():
        return {"auprc": float("nan"), "auroc": float("nan"), "prevalence": float(y.mean()) if len(y) else float("nan")}
    return {"auprc": float(average_precision_score(y, s)), "auroc": float(roc_auc_score(y, s)), "prevalence": float(y.mean())}


def cluster_bootstrap(fn: Callable[[pd.DataFrame], float], df: pd.DataFrame, group_col: str, B: int = 2000,
                      ci: float = 0.95, seed: int = 20261013) -> dict[str, float]:
    """Percentile CI of ``fn(df)`` by resampling whole groups (sessions / blocks) with replacement."""
    rng = np.random.default_rng(seed)
    groups = df[group_col].to_numpy()
    uniq = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in uniq}
    point = float(fn(df))
    vals = []
    for _ in range(B):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([members[g] for g in pick])
        v = fn(df.iloc[idx])
        if np.isfinite(v):
            vals.append(v)
    a = (1 - ci) / 2
    lo, hi = (float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))) if vals else (float("nan"), float("nan"))
    return {"point": point, "lo": lo, "hi": hi, "n_groups": int(len(uniq)), "B": B, "n_valid": len(vals)}


def fmt_ci(d: dict[str, float], nd: int = 3) -> str:
    return f"{d['point']:.{nd}f} [{d['lo']:.{nd}f}, {d['hi']:.{nd}f}]"
