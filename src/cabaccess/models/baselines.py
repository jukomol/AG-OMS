"""Non-neural baselines: B0 (the frozen rule engine alone, binary: any engine-HIGH frame in the unit) and B3 (LightGBM on
the clip summary features; inner-validation early stopping, class weights, temperature-scaled probabilities)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cabaccess.paths import DATA

FEAT = DATA / "derived" / "features"
SUMMARY_DROP = {"uid", "sequence_id", "camera", "direction_proxy", "direction_ctx", "masks_reliable", "primary_primary_track_id", "n_slots", "n_valid"}


def b0_scores(uids: list[str]) -> pd.DataFrame:
    cs = pd.read_parquet(FEAT / "clip_summary.parquet").set_index("uid")
    s = cs.reindex(uids)
    p = s["eng_high_frac"].fillna(0.0).to_numpy(float)
    pred = (s["eng_any_high"].fillna(False).astype(bool)).to_numpy().astype(int)
    return pd.DataFrame({"uid": uids, "p_high": np.where(pred == 1, 0.5 + 0.5 * p, 0.5 * p), "pred": pred, "threshold": 0.5})


def summary_matrix(uids: list[str]) -> tuple[np.ndarray, list[str]]:
    cs = pd.read_parquet(FEAT / "clip_summary.parquet").set_index("uid")
    cols = [c for c in cs.columns if c not in SUMMARY_DROP and cs[c].dtype.kind in "fib"]
    X = cs.reindex(uids)[cols].astype(float)
    X["masks_reliable"] = cs.reindex(uids)["masks_reliable"].astype(float)
    return X.to_numpy(float), list(X.columns)


def keypoint_summary_matrix(uids: list[str]) -> tuple[np.ndarray, list[str]]:
    """Third amendment (exploratory): gradient-boosting input restricted to the keypoint channel group. The 55 standard
    summaries contain no keypoint-coordinate features, so this baseline summarizes each of the 51 keypoint channels
    (17 joints: x, y and confidence) by its mean, standard deviation, minimum and maximum over the unit's valid frames."""
    from cabaccess.training.data import channel_index, frames
    groups = ("contact", "facing", "kinematics", "context", "quality", "engine")
    idx, keep = channel_index(groups)
    fr = frames(); rows = []
    for u in uids:
        X, v = fr[u]; Z = X[v][:, idx] if v.any() else np.full((1, len(idx)), np.nan)
        rows.append(np.concatenate([np.nanmean(Z, 0), np.nanstd(Z, 0), np.nanmin(Z, 0), np.nanmax(Z, 0)]))
    cols = [f"{c}_{s}" for s in ("mean", "sd", "min", "max") for c in keep]
    return np.array(rows, float), cols


class LGBMBaseline:
    def __init__(self, seed: int = 0, params: dict | None = None):
        import lightgbm as lgb
        self.lgb = lgb
        self.params = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 20, "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1,
                       "lambda_l2": 1.0, "verbose": -1, "seed": seed, "num_threads": 4, "is_unbalance": True, **(params or {})}
        self.model, self.T = None, 1.0

    def fit(self, X, y, Xv, yv, rounds: int = 2000) -> "LGBMBaseline":
        dtr, dva = self.lgb.Dataset(X, y), self.lgb.Dataset(Xv, yv)
        self.model = self.lgb.train(self.params, dtr, num_boost_round=rounds, valid_sets=[dva], callbacks=[self.lgb.early_stopping(50, verbose=False)])
        return self

    def logit(self, X) -> np.ndarray:
        p = np.clip(self.model.predict(X, num_iteration=self.model.best_iteration), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    def calibrate(self, Xv, yv) -> float:
        z = self.logit(Xv); best, best_nll = 1.0, np.inf
        for T in np.linspace(0.5, 3.0, 26):
            p = np.clip(1 / (1 + np.exp(-z / T)), 1e-9, 1 - 1e-9)
            nll = -np.mean(yv * np.log(p) + (1 - yv) * np.log(1 - p))
            if nll < best_nll:
                best, best_nll = T, nll
        self.T = float(best)
        return self.T

    def predict_proba(self, X) -> np.ndarray:
        return 1 / (1 + np.exp(-self.logit(X) / self.T))
