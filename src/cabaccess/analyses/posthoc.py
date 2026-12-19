"""Third-amendment post hoc analyses on the corrected runs: A2 climb-level results, A3 calibration (equal-mass
ECE, Brier, thresholds, reliability curves), A6 prevalence-aware subgroups and the perception-proximity check on the
held-out sets, A7 equivalence within +-0.05, conformal deferral with dedicated calibration blocks (marginal and
class-conditional), evidence rule. Each block reports the original value next to the corrected one.
Output: results/analyses/posthoc_analyses.json. Run: python -m cabaccess.analyses.posthoc"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cabaccess.evaluation.metrics import binary_metrics, cluster_bootstrap, paired_cluster_bootstrap, proba_metrics
from cabaccess.paths import DATA, RESULTS

ORIG = RESULTS / "original_analysis"
OUT = RESULTS / "analyses"
B = 2000
MAIN6 = ["B0", "B3", "B2", "B4", "B5", "B6"]


def meta() -> pd.DataFrame:
    a = pd.read_parquet(DATA / "splits" / "assignments.parquet").set_index("uid")
    lab = pd.read_parquet(DATA / "consolidated" / "labels.parquet").set_index("uid")
    summ = pd.read_parquet(DATA / "derived" / "features" / "clip_summary.parquet").set_index("uid")
    m = a[["block", "camera", "tractor", "unit", "pool"]].copy()
    m["near_perception_frame"] = lab["near_d1_frame"].reindex(m.index).fillna(False).astype(bool)
    proxy = summ["direction_ctx"] if "direction_ctx" in summ.columns else summ["direction_proxy"]
    m["direction_any"] = lab["direction"].reindex(m.index).replace({"unknown": None}).fillna(proxy.reindex(m.index)).fillna("unclear")
    m["masks"] = summ["masks_reliable"].reindex(m.index).map({True: "usable", False: "not usable"})
    return m


M = None


def load(root: Path, tag: str, proto: str, model: str, seeds=(0, 1, 2)) -> pd.DataFrame:
    parts = []
    for s in seeds:
        for f in sorted((root / "cv" / tag / proto / model / f"seed{s}").glob("*/pred.parquet")):
            parts.append(pd.read_parquet(f).assign(seed=s))
    if not parts:
        return pd.DataFrame()
    d = pd.concat(parts, ignore_index=True)
    d = d.drop(columns=[c for c in ("block", "camera", "tractor", "unit") if c in d.columns]).merge(M, left_on="uid", right_index=True, how="left")
    return d


def auprc(d): return proba_metrics(d["y_high"], d["p_high"])["auprc"]


def summary(d: pd.DataFrame, b: int = B) -> dict:
    if d.empty or d["y_high"].sum() == 0:
        return {}
    pm = proba_metrics(d["y_high"], d["p_high"]); bm = binary_metrics(d["y_high"], d["pred"]) if "pred" in d else {}
    ci = cluster_bootstrap(auprc, d, "block", B=b) if d["block"].nunique() > 1 else {"lo": np.nan, "hi": np.nan}
    return {"n": int(len(d)), "n_high": int(d["y_high"].sum()), "no_skill": float(d["y_high"].mean()), "auprc": float(pm["auprc"]), "lo": float(ci["lo"]), "hi": float(ci["hi"]),
            "auroc": float(pm["auroc"]), "recall": float(bm.get("high_recall", np.nan)), "precision": float(bm.get("high_precision", np.nan))}


def ece_equal_mass(y, p, n_bins: int = 10) -> tuple[float, list]:
    y, p = np.asarray(y, float), np.asarray(p, float); order = np.argsort(p, kind="stable"); bins = np.array_split(order, n_bins)
    e, curve = 0.0, []
    for idx in bins:
        if len(idx):
            e += len(idx) / len(p) * abs(y[idx].mean() - p[idx].mean()); curve.append({"n": int(len(idx)), "mean_p": float(p[idx].mean()), "frac_high": float(y[idx].mean())})
    return float(e), curve


# ----------------------------------------------------------------------------------------------------------------- A2
def a2() -> dict:
    out = {}
    for label, root in (("original", ORIG), ("d1", RESULTS)):
        out[label] = {}
        for m in MAIN6:
            d = load(root, "main", "P1", m, seeds=(0,))
            if not d.empty:
                out[label][m] = summary(d[d["unit"] == "episode"])
    return out


# ----------------------------------------------------------------------------------------------------------------- A3
def a3() -> dict:
    out = {}
    for label, root in (("original", ORIG), ("d1", RESULTS)):
        res = {}
        for m in MAIN6:
            d = load(root, "main", "P1", m, seeds=(0,))
            if d.empty:
                continue
            folds = {}
            for f, g in d.groupby("fold"):
                e, _ = ece_equal_mass(g["y_high"], g["p_high"])
                folds[f] = {"ece_equal_mass": e, "brier": float(np.mean((g["p_high"] - g["y_high"]) ** 2)), "threshold": float(g["threshold"].iloc[0]), "n": int(len(g))}
            e, curve = ece_equal_mass(d["y_high"], d["p_high"])
            res[m] = {"pooled": {"ece_equal_mass": e, "brier": float(np.mean((d["p_high"] - d["y_high"]) ** 2)), "reliability_curve": curve}, "per_fold": folds,
                      "threshold_range": [float(min(v["threshold"] for v in folds.values())), float(max(v["threshold"] for v in folds.values()))]}
        held = {}
        for cam in ("door_A", "door_B2", "mevo_A", "mevo_B"):
            d = load(root, "main", "P4", "B5", seeds=(0,)); g = d[d["camera"] == cam] if not d.empty else d
            if not g.empty:
                e, curve = ece_equal_mass(g["y_high"], g["p_high"]); held[cam] = {"ece_equal_mass": e, "brier": float(np.mean((g["p_high"] - g["y_high"]) ** 2)), "threshold": float(g["threshold"].iloc[0]), "reliability_curve": curve}
        res["proposed_leave_one_camera_out"] = held
        out[label] = res
    return out


# ----------------------------------------------------------------------------------------------------------------- A6
def a6() -> dict:
    out = {"in_domain_subgroups": {}, "held_out_perception_proximity": {}}
    for label, root in (("original", ORIG), ("d1", RESULTS)):
        sub = {}
        for m in ("B0", "B3", "B5"):
            d = load(root, "main", "P1", m)
            if d.empty:
                continue
            e = d.groupby("uid").agg(p_high=("p_high", "mean"), y_high=("y_high", "first"), threshold=("threshold", "mean"), block=("block", "first")).reset_index()
            e["pred"] = (e["p_high"] >= e["threshold"]).astype(int); e = e.merge(M.drop(columns=["block"]), left_on="uid", right_index=True)
            rows = {}
            for col in ("direction_any", "camera", "tractor", "masks", "near_perception_frame"):
                for val, g in e.groupby(col):
                    if g["y_high"].sum() >= 1 and len(g) >= 10:
                        rows[f"{col}={val}"] = summary(g, b=1000)
            sub[m] = rows
        out["in_domain_subgroups"][label] = sub
        prox = {}
        for m in ("B0", "B3", "B5"):
            d = load(root, "main", "P4", m, seeds=(0,))
            if d.empty:
                continue
            for cam, g in d.groupby("camera"):
                prox[f"{m}/held_out_{cam}"] = {"all": summary(g, b=1000), "excluding_near": summary(g[~g["near_perception_frame"]], b=1000), "n_excluded": int(g["near_perception_frame"].sum())}
        for m in ("B0", "B3", "B5"):
            d = load(root if label == "d1" else ORIG, "test", "P2", m, seeds=(0,))
            if d.empty:
                continue
            for f, g in d.groupby("fold"):
                prox[f"{m}/cross_tractor_{f}"] = {"all": summary(g, b=1000), "excluding_near": summary(g[~g["near_perception_frame"]], b=1000), "n_excluded": int(g["near_perception_frame"].sum())}
        out["held_out_perception_proximity"][label] = prox
    out["note"] = "subgroups: seed ensemble (mean probability over three seeds), as in Figure 5b of the original analysis; proximity: seed 0; excluding units within 2 s of a perception training frame removes near-duplicate frames but not the frontend's exposure to each camera's viewpoint"
    return out


# ----------------------------------------------------------------------------------------------------------------- A7
def a7() -> dict:
    out = {}
    for label, root in (("original", ORIG), ("d1", RESULTS)):
        ref = load(root, "main", "P1", "B5", seeds=(0,))
        res = {}
        if ref.empty:
            out[label] = res; continue
        ref = ref.sort_values("uid").reset_index(drop=True)
        for m in ("B0", "B3", "B2", "B4", "B6"):
            d = load(root, "main", "P1", m, seeds=(0,))
            if d.empty or len(d) != len(ref):
                continue
            d = d.sort_values("uid").reset_index(drop=True)
            pb90 = paired_cluster_bootstrap(auprc, d, ref, "block", B=B)
            rng = np.random.default_rng(20261013); groups = d["block"].to_numpy(); uniq = np.unique(groups); mem = {g: np.flatnonzero(groups == g) for g in uniq}; diffs = []
            for _ in range(B):
                idx = np.concatenate([mem[g] for g in rng.choice(uniq, len(uniq), replace=True)]); diffs.append(auprc(d.iloc[idx]) - auprc(ref.iloc[idx]))
            lo90, hi90 = np.quantile(diffs, [0.05, 0.95])
            res[m] = {"diff_system_minus_proposed": pb90["diff"], "ci95": [pb90["lo"], pb90["hi"]], "ci90": [float(lo90), float(hi90)], "within_pm_0.05": bool(lo90 > -0.05 and hi90 < 0.05)}
        out[label] = res
    out["note"] = "post hoc, descriptive: two one-sided tests logic with the margin 0.05 the manuscript names as the resolution limit; paired cluster bootstrap over time blocks, seed 0"
    return out


# ----------------------------------------------------------------------------------------------------------------- conformal deferral
def sets(p_cal, y_cal, p, alpha, mondrian):
    def q_of(s):
        n = len(s); lvl = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
        return float(np.quantile(s, lvl, method="higher")) if n else np.nan
    if mondrian:
        ql, qh = q_of(p_cal[y_cal == 0]), q_of(1 - p_cal[y_cal == 1])
    else:
        s = np.where(y_cal == 1, 1 - p_cal, p_cal); ql = qh = q_of(s)
    return np.stack([p <= ql, (1 - p) <= qh], 1), ql, qh


def deferral_metrics(S, y) -> dict:
    single = S.sum(1) == 1; pred = S[:, 1].astype(int); cov = S[np.arange(len(y)), y]
    return {"n": int(len(y)), "coverage_marginal": float(cov.mean()), "coverage_high": float(cov[y == 1].mean()) if (y == 1).any() else np.nan, "coverage_low": float(cov[y == 0].mean()),
            "single_label_rate": float(single.mean()), "deferral_rate": float(1 - single.mean()), "empty_sets": int((S.sum(1) == 0).sum()), "double_sets": int((S.sum(1) == 2).sum()),
            "error_among_issued": float((pred[single] != y[single]).mean()) if single.any() else np.nan,
            "high_recall_deferred_as_missed": float(((pred == 1) & (y == 1) & single).sum() / max(1, (y == 1).sum()))}


def d6() -> dict:
    out = {"in_domain": {}, "leave_one_camera_out": {}, "cross_tractor": {}}
    for alpha in (0.10, 0.15):
        for mond in (False, True):
            key = f"alpha_{alpha:.2f}_{'mondrian' if mond else 'marginal'}"
            # in-domain: model k's own calibration blocks
            rows = []; info = {}
            for k in range(5):
                d = RESULTS / "cv" / "main_calib" / "P1" / "B5" / "seed0" / f"fold{k}"
                if not (d / "calib.parquet").exists():
                    continue
                c, t = pd.read_parquet(d / "calib.parquet"), pd.read_parquet(d / "pred.parquet")
                S, ql, qh = sets(c["p_high"].to_numpy(), c["y_high"].to_numpy(int), t["p_high"].to_numpy(), alpha, mond)
                rows.append((S, t["y_high"].to_numpy(int))); ci = json.loads((d / "info.json").read_text()).get("calibration", {})
                info[f"fold{k}"] = {"q_low": ql, "q_high": qh, "calibration": {kk: ci.get(kk) for kk in ("used", "n_units", "n_high", "n_blocks")}}
            if rows:
                out["in_domain"][key] = {**deferral_metrics(np.concatenate([r[0] for r in rows]), np.concatenate([r[1] for r in rows])), "per_fold": info}
            # held-out cameras
            for cam in ("door_A", "door_B2", "mevo_A", "mevo_B"):
                d = RESULTS / "cv" / "main_calib" / "P4" / "B5" / "seed0" / cam
                if (d / "calib.parquet").exists():
                    c, t = pd.read_parquet(d / "calib.parquet"), pd.read_parquet(d / "pred.parquet")
                    S, ql, qh = sets(c["p_high"].to_numpy(), c["y_high"].to_numpy(int), t["p_high"].to_numpy(), alpha, mond)
                    ci = json.loads((d / "info.json").read_text()).get("calibration", {})
                    out["leave_one_camera_out"].setdefault(key, {})[cam] = {**deferral_metrics(S, t["y_high"].to_numpy(int)), "q_low": ql, "q_high": qh, "calibration_used": ci.get("used")}
            for direction in ("A", "B"):
                d = RESULTS / "cv" / "test_B5cal" / "P2" / "B5" / "seed0" / direction
                if (d / "calib.parquet").exists():
                    c, t = pd.read_parquet(d / "calib.parquet"), pd.read_parquet(d / "pred.parquet")
                    S, ql, qh = sets(c["p_high"].to_numpy(), c["y_high"].to_numpy(int), t["p_high"].to_numpy(), alpha, mond)
                    out["cross_tractor"].setdefault(key, {})[f"train{direction}"] = {**deferral_metrics(S, t["y_high"].to_numpy(int)), "q_low": ql, "q_high": qh}
    # curves over error levels (in-domain, calibration blocks) and the 0.5-boundary confidence rule on the same model's scores
    cal, tst = [], []
    for k in range(5):
        d = RESULTS / "cv" / "main_calib" / "P1" / "B5" / "seed0" / f"fold{k}"
        if (d / "calib.parquet").exists():
            cal.append(pd.read_parquet(d / "calib.parquet")); tst.append(pd.read_parquet(d / "pred.parquet"))
    if len(cal) == 5:
        curves = {"marginal": [], "mondrian": []}
        for alpha in (0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30):
            for name, mond in (("marginal", False), ("mondrian", True)):
                S_ = [sets(c["p_high"].to_numpy(), c["y_high"].to_numpy(int), t["p_high"].to_numpy(), alpha, mond)[0] for c, t in zip(cal, tst)]
                curves[name].append({"alpha": alpha, **deferral_metrics(np.concatenate(S_), np.concatenate([t["y_high"].to_numpy(int) for t in tst]))})
        T_ = pd.concat(tst); conf = np.maximum(T_["p_high"], 1 - T_["p_high"]).to_numpy(); y = T_["y_high"].to_numpy(int); pred = (T_["p_high"] >= 0.5).astype(int).to_numpy(); cc = []
        for q in np.linspace(0, 0.6, 31):
            thr = np.quantile(conf, q); acc = conf >= thr
            cc.append({"coverage": float(acc.mean()), "error_among_issued": float((pred[acc] != y[acc]).mean()), "high_coverage_issued_correct": float(((pred == 1) & (y == 1) & acc).sum() / max(1, (y == 1).sum()))})
        out["in_domain_curves"] = {**curves, "confidence_0.5_boundary": cc}
    # the original construction (other folds' out-of-fold predictions as calibration), on the corrected predictions, for comparison
    d = load(RESULTS, "main", "P1", "B5", seeds=(0,))
    if not d.empty:
        res = {}
        for alpha in (0.10, 0.15):
            rows = []
            for f in sorted(d["fold"].unique()):
                te, cal = d[d["fold"] == f], d[d["fold"] != f]
                S, _, _ = sets(cal["p_high"].to_numpy(), cal["y_high"].to_numpy(int), te["p_high"].to_numpy(), alpha, False); rows.append((S, te["y_high"].to_numpy(int)))
            res[f"alpha_{alpha:.2f}"] = deferral_metrics(np.concatenate([r[0] for r in rows]), np.concatenate([r[1] for r in rows]))
        out["in_domain_original_construction_on_d1_predictions"] = res
    out["note"] = ("calibration = model k's scores on dedicated calibration blocks (or inner validation where flagged); empty or double sets defer; "
                   "the guarantee is marginal (or per class for Mondrian) and assumes exchangeability, which overlapping clips and time-block dependence weaken in-domain as well")
    return out


def main() -> None:
    global M
    M = meta(); OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for name, fn in (("A2_climb_level", a2), ("A3_calibration", a3), ("A6_prevalence_aware", a6), ("A7_equivalence", a7), ("D6_conformal", d6)):
        try:
            res[name] = fn(); print("done", name, flush=True)
        except Exception as e:                                                                  # partial runs: record and continue
            res[name] = {"error": repr(e)}; print("FAILED", name, repr(e), flush=True)
    (OUT / "posthoc_analyses.json").write_text(json.dumps(res, indent=1, default=float))
    print("wrote", OUT / "posthoc_analyses.json")


if __name__ == "__main__":
    main()
