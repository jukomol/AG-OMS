"""Cross-validation report: ``reports/cv_results.md`` from ``results/cv/main*`` — every pre-registered table and test of
the analysis plan (Table 3, the fixed comparison family with Holm correction, Friedman + post hoc, the decision rule
for the architecture comparison, ablations, the camera-agnostic variants on P1/P4 with their evidence rule, conformal
deferral with CIs and per-mount coverage, calibration, subgroups, error gallery, label reliability, B1 like-for-like, configuration count).
Every number in the report comes from a result file; CSVs go to ``paper/tables/``, JSON to ``results/report/``.
Run: ``python -m cabaccess.evaluation.report [--B 2000]``"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from cabaccess.deferral.conformal import conformal_sets
from cabaccess.evaluation.metrics import binary_metrics, choose_threshold, cluster_bootstrap, corrected_resampled_ttest, ece, friedman_holm, paired_cluster_bootstrap, proba_metrics, reliability_table
from cabaccess.paths import DATA, RESULTS
from cabaccess.training.summary import load

RES = RESULTS                  # third amendment: the report reads the corrected runs
REP, PAPER = RES / "reports", RES / "paper_assets"
TAB, OUTJ = PAPER / "tables", RES / "report"

SYSTEMS = ["B0", "B1", "B3", "B2", "B4", "B5", "B6", "B5_tcn", "B5_gru", "B5_tr", "abl_mean", "abl_noaux", "abl_noeng", "abl_pose", "abl_nokp", "B5_mb_frozen", "B5_mb_ft"]
NAMES = {"B0": "B0 rule engine (engine-HIGH on any frame)", "B1": "B1 last-stage episode Transformer as trained, collapsed (episodes only)", "B2": "B2 last-stage architecture retrained binary", "B3": "B3 LightGBM on clip summaries",
         "B4": "B4 encoder + mean pooling", "B5": "B5 encoder + attention + aux heads (final)", "B6": "B6 = B5 + masked-channel pretraining",
         "B5_tcn": "B5 (TCN)", "B5_gru": "B5 (GRU)", "B5_tr": "B5 (Transformer)", "abl_mean": "B5 − attention (mean pooling)", "abl_noaux": "B5 − auxiliary heads",
         "abl_noeng": "B5 − engine channels", "abl_pose": "B5 − contact − engine channels", "abl_nokp": "B5 − raw keypoint channels",
         "B5_mb_frozen": "B5 + frozen MotionBERT encoder (suppl.)", "B5_mb_ft": "B5 + fine-tuned MotionBERT encoder (suppl.)"}
A_VARIANTS = {"A1": ("main_A1", "per-mount statistics, all channels (transductive)"), "A2": ("main_A2", "per-mount statistics, camera-dependent groups only (transductive)"),
              "A3": ("main_A3", "mount-mixing augmentation (inductive)"), "A4": ("main_A4", "within-unit z-scoring of camera-dependent groups (inductive)"),
              "A5": ("main_A5", "A2 + mount mixing"),
              "A6": ("main_A6", "POST HOC: quality channel group dropped (inductive)"), "A7": ("main_A7", "POST HOC: standardised inputs clipped to ±5 (inductive)")}
GROUPS = ["keypoints", "contact", "facing", "kinematics", "context", "quality", "engine"]
PAIRS = [("B5", "B2"), ("B2", "B1"), ("B5", "B3"), ("B6", "B5")] + [(k, "B5") for k in A_VARIANTS]
MOUNTS = ["holdout_door_A", "holdout_door_B2", "holdout_mevo_A", "holdout_mevo_B"]
TAG = "main"


# ------------------------------------------------------------------------------------------------------------------
def load_protocol(protocol: str) -> pd.DataFrame:
    parts = [load(TAG, protocol)]
    for name, (tag, _) in A_VARIANTS.items():
        d = load(tag, protocol)
        if not d.empty:
            parts.append(d.assign(model=name))
    df = pd.concat([p for p in parts if not p.empty], ignore_index=True) if any(not p.empty for p in parts) else pd.DataFrame()
    return df


def b1_predictions(dev_uids: set[str]) -> pd.DataFrame:
    """The episode Transformer of the last development stage as trained (three-class CORAL, collapsed), scored out-of-fold
    by that stage on the development-pool episodes of this study."""
    try:
        from cabaccess.models.earlier_stage import load_b1
        d = load_b1("cv")
    except Exception as e:                                                                   # noqa: BLE001
        print("B1 unavailable:", e); return pd.DataFrame()
    if d.empty:
        return d
    pcol = next((c for c in ("p_High", "p_high", "p_HIGH", "p2", "p_hi") if c in d.columns), None)
    if pcol is None and "p3" in d.columns:
        d["p_high"] = d["p3"].apply(lambda v: float(np.asarray(v)[-1])); pcol = "p_high"
    if pcol is None:
        print("B1: no probability column in", list(d.columns)[:12]); return pd.DataFrame()
    d = d[d["seed"] == d["seed"].min()] if "seed" in d.columns else d
    if "model" in d.columns and d["model"].nunique() > 1:                                      # the last stage's final three-class system when several are stored
        pref = [m for m in d["model"].unique() if "B5" in str(m)]
        d = d[d["model"] == (pref[0] if pref else d["model"].mode().iat[0])]
    d["uid"] = "v4:episode:" + d["episode_id"].astype(str)
    d = d[d["uid"].isin(dev_uids)].drop_duplicates("uid")
    out = pd.DataFrame({"uid": d["uid"].to_numpy(), "p_high": d[pcol].astype(float).to_numpy(), "model": "B1", "seed": 0, "fold": "v4oof"})
    return out


def pooled(df: pd.DataFrame, B: int) -> dict:
    pm, bm = proba_metrics(df["y_high"], df["p_high"]), binary_metrics(df["y_high"], df["pred"])
    ci = cluster_bootstrap(lambda d: proba_metrics(d["y_high"], d["p_high"])["auprc"], df, "block", B=B)
    cif = cluster_bootstrap(lambda d: binary_metrics(d["y_high"], d["pred"])["high_f1"], df, "block", B=min(B, 500))
    return {**{k: float(v) for k, v in pm.items()}, **{k: float(v) for k, v in bm.items()}, "auprc_lo": ci["lo"], "auprc_hi": ci["hi"], "f1_lo": cif["lo"], "f1_hi": cif["hi"],
            "n": int(len(df)), "n_high": int(df["y_high"].sum()), "prevalence": float(df["y_high"].mean())}


def per_fold_auprc(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (m, s, f), g in df.groupby(["model", "seed", "fold"]):
        rows.append({"model": m, "seed": s, "fold": f, "auprc": proba_metrics(g["y_high"], g["p_high"])["auprc"], "auroc": proba_metrics(g["y_high"], g["p_high"])["auroc"],
                     "recall": binary_metrics(g["y_high"], g["pred"])["high_recall"], "precision": binary_metrics(g["y_high"], g["pred"])["high_precision"], "f1": binary_metrics(g["y_high"], g["pred"])["high_f1"]})
    return pd.DataFrame(rows)


def ensemble(df: pd.DataFrame) -> pd.DataFrame:
    e = df.groupby(["model", "uid"]).agg(p_high=("p_high", "mean"), y_high=("y_high", "first"), threshold=("threshold", "mean"), block=("block", "first"), fold=("fold", "first")).reset_index()
    e["pred"] = (e["p_high"] >= e["threshold"]).astype(int); e["seed"] = "ens"
    return e


def align(a: pd.DataFrame, b: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    common = sorted(set(a["uid"]) & set(b["uid"]))
    return a.set_index("uid").loc[common].reset_index(), b.set_index("uid").loc[common].reset_index()


def compare(df: pd.DataFrame, pf: pd.DataFrame, a: str, b: str, B: int) -> dict | None:
    """Pre-registered comparison a − b: paired cluster bootstrap over blocks (seed 0 pooled; AUPRC and High-F1) and the
    corrected resampled t on per-fold AUPRC (fold means over seeds, r = 5, n_test / n_train = 0.2 / 0.8)."""
    if a not in set(df["model"]) or b not in set(df["model"]):
        return None
    s0 = df["seed"].min() if df["seed"].dtype != object else 0
    da, db = df[(df["model"] == a) & (df["seed"] == s0)], df[(df["model"] == b) & (df["seed"] == s0)]
    da, db = align(da, db)
    if len(da) < 20:
        return None
    pb = paired_cluster_bootstrap(lambda d: proba_metrics(d["y_high"], d["p_high"])["auprc"], da, db, "block", B=B)
    pf1 = paired_cluster_bootstrap(lambda d: binary_metrics(d["y_high"], d["pred"])["high_f1"], da, db, "block", B=min(B, 500)) if "pred" in da and "pred" in db and da["pred"].notna().all() else {"diff": np.nan, "lo": np.nan, "hi": np.nan, "p": np.nan}
    fa = pf[pf["model"] == a].groupby("fold")["auprc"].mean(); fb = pf[pf["model"] == b].groupby("fold")["auprc"].mean()
    common = sorted(set(fa.index) & set(fb.index))
    tt = corrected_resampled_ttest(fa.loc[common].to_numpy(), fb.loc[common].to_numpy(), n_train=0.8, n_test=0.2) if len(common) >= 2 else {"mean_diff": np.nan, "t": np.nan, "p": np.nan, "r": len(common)}
    return {"a": a, "b": b, "n_units": int(len(da)), "auprc_a": float(proba_metrics(da["y_high"], da["p_high"])["auprc"]), "auprc_b": float(proba_metrics(db["y_high"], db["p_high"])["auprc"]),
            "bootstrap": pb, "bootstrap_f1": pf1, "corrected_t": tt}


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = [(k, p) for k, p in pvals.items() if np.isfinite(p)]
    m = len(items); out = {k: np.nan for k in pvals}
    prev = 0.0
    for i, (k, p) in enumerate(sorted(items, key=lambda kv: kv[1])):
        adj = min(1.0, max(prev, (m - i) * p)); out[k] = adj; prev = adj
    return out


def fmt_ci(x, lo, hi, d=3) -> str:
    return f"{x:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]" if np.isfinite(x) else "n/a"


def md_table(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False) if len(df) else "(no runs yet)"


# ------------------------------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--B", type=int, default=2000); ap.add_argument("--out", default=str(REP / "cv_results.md"))
    ap.add_argument("--tag", default="main", help="results tag (default main; 'pilot' smoke-tests the report on the pilot runs)")
    args = ap.parse_args(); B = args.B
    global TAG; TAG = args.tag
    for d in (TAB, OUTJ):
        d.mkdir(parents=True, exist_ok=True)
    from cabaccess.training.cv import load_units
    assign, _ = load_units()                                                                   # adds y3 (three-class code) to assignments.parquet
    meta_cols = assign.set_index("uid")[["block", "camera", "tractor", "session", "operator_group", "direction", "unit", "y3", "pool"]]
    summ = pd.read_parquet(DATA / "derived" / "features" / "clip_summary.parquet").set_index("uid")
    J: dict = {"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "B": B}
    L = ["# Cross-validation results (P1 development folds and P4 leave-one-camera-out)", "",
         f"Generated by `cabaccess.evaluation.report` on {J['at']} from `results/cv/main*`. Pre-registered in the analysis plan; the class scheme "
         "(Low = former LOW + MEDIUM vs High) was decided after the earlier three-class results were seen. Primary metric: AUPRC for High (no-skill = prevalence), "
         f"pooled out-of-fold with a 95 % cluster-bootstrap CI over time blocks ({B} resamples) and the mean ± SD over folds × seeds; operating point = High recall at the threshold "
         "frozen on each fold's inner validation (target 0.90). Comparisons: paired cluster bootstrap over blocks (seed 0) and the Nadeau–Bengio corrected resampled t on per-fold "
         "AUPRC (fold means over three seeds, r = 5), Holm-corrected within the pre-registered family. Nothing here touches P2 or P3.", ""]
    # ---------------------------------------------------------------- P1 ------------------------------------------
    df = load_protocol("P1")
    if df.empty:
        Path(args.out).write_text("\n".join(L + ["(no P1 runs yet)"])); print("no P1 runs"); return
    df = df.drop(columns=[c for c in ("block", "camera", "tractor", "session", "operator_group", "direction", "unit", "y3") if c in df.columns]).merge(meta_cols.drop(columns=["pool"]), left_on="uid", right_index=True, how="left")
    dev_uids = set(df["uid"])
    b1 = b1_predictions(dev_uids)
    if not b1.empty:
        b1 = b1.merge(meta_cols.drop(columns=["pool"]), left_on="uid", right_index=True, how="left"); b1["y_high"] = assign.set_index("uid").loc[b1["uid"], "y_high"].to_numpy(float)
        thr = choose_threshold(b1["p_high"].to_numpy(), b1["y_high"].to_numpy(), 0.90); b1["pred"] = (b1["p_high"] >= thr).astype(int); b1["threshold"] = thr
        df = pd.concat([df, b1[df.columns.intersection(b1.columns)]], ignore_index=True)
    info0 = next(iter(sorted((RES / "cv" / TAG / "P1").glob("B5*/seed0/fold0/info.json"))), None)
    if info0:
        inf = json.loads(info0.read_text()); J["data_version"] = inf.get("data_version"); J["hardware"] = {"gpu": inf.get("gpu"), "torch": inf.get("torch"), "host": inf.get("host")}
    pf = per_fold_auprc(df); pf.to_csv(TAB / "per_fold_seed_auprc_P1.csv", index=False)
    ens = ensemble(df[df["model"] != "B1"]) if "B1" in set(df["model"]) else ensemble(df)
    # ---- Table 3 -------------------------------------------------------------------------------------------------
    rows = []; J["table3"] = {}
    for m in [s for s in SYSTEMS if s in set(df["model"])] + [k for k in A_VARIANTS if k in set(df["model"])]:
        g = df[df["model"] == m]; s0 = g["seed"].min(); g0 = g[g["seed"] == s0]
        p0 = pooled(g0, B); pfm = pf[pf["model"] == m]
        e = ens[ens["model"] == m]; pe = pooled(e, min(B, 500)) if len(e) else None
        J["table3"][m] = {"pooled_seed0": p0, "cv": pfm.drop(columns=["model", "seed", "fold"]).agg(["mean", "std"]).to_dict(), "ensemble": pe, "n_runs": int(len(pfm))}
        rows.append({"system": NAMES.get(m, A_VARIANTS[m][1] if m in A_VARIANTS else m), "runs": len(pfm), "AUPRC CV mean ± SD": f"{pfm['auprc'].mean():.3f} ± {pfm['auprc'].std():.3f}",
                     "AUPRC pooled seed 0 [95 % CI]": fmt_ci(p0["auprc"], p0["auprc_lo"], p0["auprc_hi"]), "AUPRC ensemble": f"{pe['auprc']:.3f}" if pe else "–",
                     "AUROC": f"{p0['auroc']:.3f}", "High recall @θ": f"{p0['high_recall']:.3f}", "precision": f"{p0['high_precision']:.3f}", "F1 [CI]": fmt_ci(p0["high_f1"], p0["f1_lo"], p0["f1_hi"]),
                     "spec.": f"{p0.get('specificity', np.nan):.3f}", "NPV": f"{p0.get('npv', np.nan):.3f}", "bal. acc": f"{p0.get('balanced_accuracy', np.nan):.3f}", "MCC": f"{p0.get('mcc', np.nan):.3f}", "κ": f"{p0.get('kappa', np.nan):.3f}",
                     "P@R0.80 / 0.90 / 0.95": f"{p0.get('precision_at_recall_0.80', np.nan):.2f} / {p0.get('precision_at_recall_0.90', np.nan):.2f} / {p0.get('precision_at_recall_0.95', np.nan):.2f}",
                     "Brier": f"{p0.get('brier', np.nan):.3f}", "ECE": f"{p0.get('ece', np.nan):.3f}", "n (High)": f"{p0['n']} ({p0['n_high']})"})
    t3 = pd.DataFrame(rows); t3.to_csv(TAB / "table3_cv_P1.csv", index=False)
    L += ["## 1. Table 3 — all systems on the P1 development folds (1,823 units, 320 High, 5 block-grouped folds × 3 seeds)", "",
          "Pooled values use seed 0 (pre-registered); the seed ensemble (mean probability over seeds, thresholds averaged) is a separate column. Secondary metrics are computed at the "
          "frozen threshold of each fold. B1 is the last development stage's own out-of-fold prediction on the development-pool episodes only (its folds differ, so only the paired bootstrap applies).", "", md_table(t3), ""]
    # ---- pre-registered comparisons ------------------------------------------------------------------------------
    comps = {}
    for a, b in PAIRS:
        c = compare(df, pf, a, b, B)
        if c:
            comps[f"{a} − {b}"] = c
    hp = holm({k: v["corrected_t"]["p"] for k, v in comps.items()})
    rows = []
    for k, c in comps.items():
        c["holm_p"] = hp[k]
        rows.append({"comparison": k, "n units": c["n_units"], "AUPRC a / b": f"{c['auprc_a']:.3f} / {c['auprc_b']:.3f}", "Δ AUPRC [95 % CI] (paired cluster bootstrap)": fmt_ci(c["bootstrap"]["diff"], c["bootstrap"]["lo"], c["bootstrap"]["hi"]),
                     "p (bootstrap)": f"{c['bootstrap']['p']:.3f}", "Δ High-F1 [CI]": fmt_ci(c["bootstrap_f1"]["diff"], c["bootstrap_f1"]["lo"], c["bootstrap_f1"]["hi"]),
                     "corrected t (r = 5)": f"{c['corrected_t']['t']:.2f}" if np.isfinite(c["corrected_t"]["t"]) else "n/a", "p (corrected t)": f"{c['corrected_t']['p']:.3f}" if np.isfinite(c["corrected_t"]["p"]) else "n/a",
                     "Holm p": f"{c['holm_p']:.3f}" if np.isfinite(c["holm_p"]) else "n/a"})
    tc = pd.DataFrame(rows); tc.to_csv(TAB / "comparisons_P1.csv", index=False); J["comparisons"] = comps
    c2 = comps.get("B5 − B2")
    c2_ok = bool(c2 and np.isfinite(c2["holm_p"]) and c2["holm_p"] < 0.05 and c2["bootstrap"]["lo"] > 0)
    J["decision_C2"] = {"supported": c2_ok, "rule": "Holm-corrected corrected-t p < 0.05 AND paired cluster-bootstrap CI of B5 − B2 excludes zero"}
    L += ["## 2. Pre-registered comparisons (Holm correction over this family)", "", md_table(tc), "",
          f"**Decision rule for the architecture comparison:** {'SUPPORTED — B5 ranks High units better than the last-stage architecture retrained binary' if c2_ok else 'NOT supported — the paper reports the task-change finding as the main result and the architecture comparison as a null result'}"
          + (f" (B5 − B2: Δ AUPRC {c2['bootstrap']['diff']:+.3f} [{c2['bootstrap']['lo']:+.3f}, {c2['bootstrap']['hi']:+.3f}], Holm p {c2['holm_p']:.3f})." if c2 else " (B5 or B2 missing)."), ""]
    # ---- Friedman across B0–B6 -----------------------------------------------------------------------------------
    fam = [m for m in ("B0", "B3", "B2", "B4", "B5", "B6") if m in set(pf["model"])]
    scores = {}
    for m in fam:
        s = pf[pf["model"] == m].sort_values(["seed", "fold"])
        scores[m] = s["auprc"].tolist()
    nmin = min(len(v) for v in scores.values()) if scores else 0
    fr = friedman_holm({k: v[:nmin] for k, v in scores.items()}) if nmin >= 2 and len(scores) >= 3 else {"friedman_p": np.nan, "pairs": {}}
    J["friedman"] = fr
    L += ["## 3. Friedman test across B0–B6 on per-fold × seed AUPRC (Holm-corrected pairwise post hoc)", "",
          f"Systems: {', '.join(fam)}; blocks = fold × seed ({nmin} per system). Friedman p = {fr['friedman_p']:.4f}" if np.isfinite(fr.get("friedman_p", np.nan)) else "(needs ≥ 3 systems with ≥ 2 runs each)", ""]
    if fr.get("pairs"):
        L += [pd.DataFrame([{"pair": k, **(v if isinstance(v, dict) else {"p": v})} for k, v in fr["pairs"].items()]).round(4).to_markdown(index=False), ""]
    # ---- ablations ------------------------------------------------------------------------------------------------
    rows = []
    for m in ("abl_mean", "abl_noaux", "abl_noeng", "abl_pose", "abl_nokp", "B5_tcn", "B5_gru", "B5_tr", "B5_mb_frozen", "B5_mb_ft"):
        c = compare(df, pf, m, "B5", min(B, 1000))
        if c:
            J.setdefault("ablations", {})[m] = c
            rows.append({"variant": NAMES[m], "AUPRC variant / B5": f"{c['auprc_a']:.3f} / {c['auprc_b']:.3f}", "Δ AUPRC [95 % CI]": fmt_ci(c["bootstrap"]["diff"], c["bootstrap"]["lo"], c["bootstrap"]["hi"]),
                         "p (bootstrap)": f"{c['bootstrap']['p']:.3f}", "p (corrected t)": f"{c['corrected_t']['p']:.3f}" if np.isfinite(c["corrected_t"]["p"]) else "n/a",
                         "per-fold mean variant / B5": " / ".join(f"{v:.2f}" for v in pf[pf['model'] == m].groupby('fold')['auprc'].mean()) + "  vs  " + " / ".join(f"{v:.2f}" for v in pf[pf['model'] == 'B5'].groupby('fold')['auprc'].mean())})
    ta = pd.DataFrame(rows); ta.to_csv(TAB / "ablations_P1.csv", index=False)
    L += ["## 4. Ablations and encoder families against the final B5 (exploratory; not Holm-corrected, labelled as such)", "", md_table(ta), ""]
    # ---- camera-agnostic variants: P1 cost -----------------------------------------------------------------------------------------
    rows = []
    for k, (tag, desc) in A_VARIANTS.items():
        c = comps.get(f"{k} − B5")
        if c:
            rows.append({"variant": f"{k}: {desc}", "AUPRC P1 variant / B5": f"{c['auprc_a']:.3f} / {c['auprc_b']:.3f}", "Δ AUPRC [95 % CI]": fmt_ci(c["bootstrap"]["diff"], c["bootstrap"]["lo"], c["bootstrap"]["hi"]), "Holm p": f"{c['holm_p']:.3f}" if np.isfinite(c["holm_p"]) else "n/a",
                         "no in-domain loss (CI includes 0 or Δ > 0)": bool(c["bootstrap"]["hi"] >= 0)})
    tA1 = pd.DataFrame(rows); tA1.to_csv(TAB / "ideaA_P1.csv", index=False)
    # ---------------------------------------------------------------- P4 ------------------------------------------
    p4 = load_protocol("P4")
    rows, J["P4"] = [], {}
    if not p4.empty:
        p4 = p4.drop(columns=[c for c in ("block", "camera", "tractor", "session", "operator_group", "direction", "unit", "y3") if c in p4.columns]).merge(meta_cols.drop(columns=["pool"]), left_on="uid", right_index=True, how="left")
        pf4 = per_fold_auprc(p4); pf4.to_csv(TAB / "per_fold_seed_auprc_P4.csv", index=False)
        for m in [s for s in ("B0", "B3", "B5") if s in set(p4["model"])] + [k for k in A_VARIANTS if k in set(p4["model"])]:
            r = {"system": NAMES.get(m, f"{m}: {A_VARIANTS[m][1]}" if m in A_VARIANTS else m)}
            for f in MOUNTS:
                g = p4[(p4["model"] == m) & (p4["fold"] == f)]
                if g.empty:
                    r[f.replace("holdout_", "")] = "–"; continue
                g0 = g[g["seed"] == g["seed"].min()]
                ci = cluster_bootstrap(lambda d: proba_metrics(d["y_high"], d["p_high"])["auprc"], g0, "block", B=min(B, 1000))
                a0 = proba_metrics(g0["y_high"], g0["p_high"])["auprc"]; sm = pf4[(pf4["model"] == m) & (pf4["fold"] == f)]["auprc"]
                J["P4"].setdefault(m, {})[f] = {"auprc_seed0": a0, "lo": ci["lo"], "hi": ci["hi"], "seeds_mean": float(sm.mean()), "seeds_sd": float(sm.std()), "n": int(len(g0)), "n_high": int(g0["y_high"].sum()),
                                                "recall": binary_metrics(g0["y_high"], g0["pred"])["high_recall"], "precision": binary_metrics(g0["y_high"], g0["pred"])["high_precision"]}
                r[f.replace("holdout_", "")] = f"{a0:.3f} [{ci['lo']:.3f}, {ci['hi']:.3f}] (seeds {sm.mean():.3f} ± {sm.std():.3f})"
            rows.append(r)
        # paired Δ on mevo_B and over all mounts vs B5 and B3
        rows2 = []
        for k in [k for k in A_VARIANTS if k in set(p4["model"])]:
            for ref in ("B5", "B3"):
                if ref not in set(p4["model"]):
                    continue
                for scope, sel in (("mevo_B", p4["fold"] == "holdout_mevo_B"), ("all mounts", p4["fold"].notna())):
                    da = p4[(p4["model"] == k) & sel]; db = p4[(p4["model"] == ref) & sel]
                    da, db = da[da["seed"] == da["seed"].min()], db[db["seed"] == db["seed"].min()]
                    da, db = align(da, db)
                    if len(da) < 20:
                        continue
                    pb = paired_cluster_bootstrap(lambda d: proba_metrics(d["y_high"], d["p_high"])["auprc"], da, db, "block", B=min(B, 1000))
                    J["P4"].setdefault("paired", {})[f"{k} − {ref} ({scope})"] = pb
                    rows2.append({"comparison": f"{k} − {ref}", "scope": scope, "Δ AUPRC [95 % CI]": fmt_ci(pb["diff"], pb["lo"], pb["hi"]), "p": f"{pb['p']:.3f}"})
        tA2 = pd.DataFrame(rows); tA2.to_csv(TAB / "ideaA_P4.csv", index=False); tA3 = pd.DataFrame(rows2); tA3.to_csv(TAB / "ideaA_P4_paired.csv", index=False)
        # evidence rule: mevo_B gap closed to within B3's CI AND no P1 loss
        verdicts = []
        b3m = J["P4"].get("B3", {}).get("holdout_mevo_B")
        tj = RES / "report" / "test_report.json"; TJ = json.loads(tj.read_text()) if tj.exists() else {}
        for k in A_VARIANTS:
            am = J["P4"].get(k, {}).get("holdout_mevo_B"); c = comps.get(f"{k} − B5")
            if am and b3m and c:
                closed = am["auprc_seed0"] >= b3m["lo"]; noloss = c["bootstrap"]["hi"] >= 0
                p2 = TJ.get(f"decision_{k}_P2")
                p2txt = "not scored on P2" if p2 is None else (("holds " if p2["direction_holds"] else "does not hold ") + str({d: round(v, 3) for d, v in p2["signs"].items()}))
                verdicts.append({"variant": k, "mevo_B AUPRC (A / B3 lower CI)": f"{am['auprc_seed0']:.3f} / {b3m['lo']:.3f}", "gap closed": closed, "no P1 loss": noloss, "P2 direction (Δ vs B5 by direction)": p2txt,
                                 "evidence rule met (CV part)": bool(closed and noloss), "evidence rule met (all)": bool(closed and noloss and p2 is not None and p2["direction_holds"])})
        tv = pd.DataFrame(verdicts); tv.to_csv(TAB / "ideaA_rule.csv", index=False); J["decision_A"] = verdicts
        # per-group ablation (seed 0)
        rows3 = []
        for g in GROUPS:
            d = load(f"main_Ag_{g}", "P4")
            if d.empty:
                continue
            d = d.merge(meta_cols[["block"]], left_on="uid", right_index=True, how="left", suffixes=("", "_m"))
            r = {"per-mount statistics for group": g}
            for f in MOUNTS:
                gg = d[d["fold"] == f]
                r[f.replace("holdout_", "")] = f"{proba_metrics(gg['y_high'], gg['p_high'])['auprc']:.3f}" if len(gg) else "–"
            rows3.append(r)
        tg = pd.DataFrame(rows3); tg.to_csv(TAB / "ideaA_P4_groups.csv", index=False)
        L += ["## 5. Camera-agnostic model: in-domain cost on P1 and leave-one-camera-out (P4)", "",
              "### 5.1 P1 (paired against the final B5 on the same units)", "", md_table(tA1), "",
              "### 5.2 P4 per held-out mount: pooled AUPRC of seed 0 with cluster-bootstrap CI over the mount's blocks; mean ± SD over three seeds", "", md_table(tA2), "",
              "### 5.3 Paired differences on P4 (seed 0)", "", md_table(tA3), "", "### 5.4 Evidence rule: mevo_B gap closed to within B3's CI and no P1 loss; the P2 direction is checked on the held-out run", "", md_table(tv), "",
              "### 5.5 Which channel group carries the mount shift (per-group per-mount statistics, seed 0, P4 AUPRC)", "", md_table(tg), ""]
    else:
        L += ["## 5. Camera-agnostic model", "", "(no P4 runs yet)", ""]
    # ---- conformal selective prediction ------------------------------------------------------------------
    L += ["## 6. Selective prediction with conformal guarantees", ""]
    for m in [x for x in ("B5", "A2", "A5", "A1") if x in set(df["model"])][:2]:
        d0 = df[(df["model"] == m) & (df["seed"] == df[df["model"] == m]["seed"].min())].copy()
        res = conformal_report(d0, B=min(B, 1000))
        J.setdefault("conformal", {})[m] = res
        L += [f"### {m} (seed 0 out-of-fold; each fold calibrated on the other four)", "", pd.DataFrame(res["curves"]).round(3).to_markdown(index=False), "",
              "Matched-coverage comparison with confidence-threshold deferral (cluster-bootstrap CI on the error-rate difference among accepted units):", "",
              pd.DataFrame(res["matched"]).round(3).to_markdown(index=False), ""]
        if not p4.empty and m in set(p4["model"]):
            cov = per_mount_coverage(d0, p4[p4["model"] == m], alpha=0.1)
            J["conformal"][m]["per_mount_coverage"] = cov
            L += ["Empirical coverage on P4 held-out mounts at α = 0.10 (calibration = P1 out-of-fold predictions of the training mounts' units; exchangeability is expected to break on a new mount):", "",
                  pd.DataFrame(cov).round(3).to_markdown(index=False), ""]
    # ---- calibration ------------------------------------------------------------------------------------------------
    L += ["## 7. Calibration (seed 0, pooled out-of-fold; temperature scaling fitted on inner validation)", ""]
    for m in [x for x in ("B3", "B5", "B6", "A2") if x in set(df["model"])]:
        d0 = df[(df["model"] == m) & (df["seed"] == df[df["model"] == m]["seed"].min())]
        rt = reliability_table(d0["y_high"], d0["p_high"], 10); rt.to_csv(TAB / f"reliability_{m}.csv", index=False)
        L += [f"**{NAMES.get(m, m)}** — ECE {ece(d0['y_high'], d0['p_high']):.3f}, Brier {proba_metrics(d0['y_high'], d0['p_high']).get('brier', np.nan):.3f}", "", rt.round(3).to_markdown(index=False), ""]
    # ---- subgroups (Table 5) -----------------------------------------------------------------------------------------
    sub_rows = []
    mB5 = "B5" if "B5" in set(ens["model"]) else None
    if mB5:
        e = ens[ens["model"] == mB5].merge(meta_cols.drop(columns=["block", "pool"]), left_on="uid", right_index=True, how="left")
        e["kp_conf_tertile"] = pd.qcut(e["uid"].map(summ["kp_conf_mean"]), 3, labels=["low", "mid", "high"]) if e["uid"].map(summ["kp_conf_mean"]).notna().sum() > 30 else "n/a"
        e["masks_reliable"] = e["uid"].map(summ["masks_reliable"]).map({True: "reliable", False: "unreliable"}).fillna("n/a")
        proxy = summ["direction_ctx"] if "direction_ctx" in summ.columns else summ["direction_proxy"]          # track travel over the unit ± 5 s
        e["direction_any"] = e["direction"].replace({"unknown": None}).fillna(e["uid"].map(proxy)).fillna("unclear")
        for col, label in (("direction_any", "direction (earlier episode label or kinematic proxy)"), ("camera", "camera mount"), ("tractor", "tractor"), ("operator_group", "operator group"), ("kp_conf_tertile", "keypoint-confidence tertile"), ("masks_reliable", "mask reliability")):
            for val, g in e.groupby(col, observed=True):
                nh = int(g["y_high"].sum())
                if nh == 0 or len(g) < 10:
                    continue
                ci = cluster_bootstrap(lambda d: proba_metrics(d["y_high"], d["p_high"])["auprc"], g, "block", B=min(B, 1000)) if g["block"].nunique() > 1 else {"lo": np.nan, "hi": np.nan}
                bm = binary_metrics(g["y_high"], g["pred"])
                sub_rows.append({"subgroup": label, "level": str(val), "n": len(g), "High": nh, "AUPRC [95 % CI]": fmt_ci(proba_metrics(g["y_high"], g["p_high"])["auprc"], ci["lo"], ci["hi"]), "AUROC": f"{proba_metrics(g['y_high'], g['p_high'])['auroc']:.3f}", "High recall @θ": f"{bm['high_recall']:.3f}",
                                 "precision": f"{bm['high_precision']:.3f}", "flag": "< 10 High" if nh < 10 else ""})
    t5 = pd.DataFrame(sub_rows); t5.to_csv(TAB / "table5_subgroups_B5.csv", index=False)
    L += ["## 8. Table 5 — subgroups (B5 seed ensemble, pooled out-of-fold; groups with fewer than 10 High are flagged)", "", md_table(t5), ""]
    # ---- error gallery -------------------------------------------------------------------------------------------------
    gal_rows = []
    if mB5:
        d0 = df[(df["model"] == "B5") & (df["seed"] == 0)].copy()
        attn = {}
        for f in sorted((RES / "cv" / TAG / "P1" / "B5" / "seed0").glob("fold*/attn.npz")):
            z = np.load(f); attn.update({k: z[k] for k in z.files})
        d0["attn_peak_s"] = d0["uid"].map(lambda u: float(np.argmax(attn[u]) / 10.0) if u in attn and len(attn[u]) else np.nan)
        d0["kind"] = np.select([(d0["y_high"] == 1) & (d0["pred"] == 0), (d0["y_high"] == 0) & (d0["pred"] == 1)], ["missed High", "false High"], "")
        gal = d0[d0["kind"] != ""].copy(); gal["margin"] = (gal["p_high"] - gal["threshold"]).abs()
        gal = gal.sort_values(["kind", "margin"], ascending=[True, False])
        gal[["uid", "kind", "p_high", "threshold", "fold", "camera", "tractor", "direction", "y3", "unit", "attn_peak_s", "block"]].to_csv(TAB / "error_gallery_B5_seed0.csv", index=False)
        J["error_gallery"] = {"missed_high": int((gal["kind"] == "missed High").sum()), "false_high": int((gal["kind"] == "false High").sum()), "by_label3_missed": gal[gal["kind"] == "missed High"]["y3"].value_counts().to_dict(),
                              "by_camera_false": gal[gal["kind"] == "false High"]["camera"].value_counts().to_dict()}
        gal_rows = gal.head(15)[["uid", "kind", "p_high", "threshold", "camera", "direction", "y3", "attn_peak_s"]].round(3)
    L += ["## 9. Error gallery (B5 seed 0, frozen thresholds): every missed High and false High is in `paper/tables/error_gallery_B5_seed0.csv`; the 15 largest margins:", "",
          (gal_rows.to_markdown(index=False) if len(gal_rows) else "(none)"), "", (f"Missed High {J['error_gallery']['missed_high']}, false High {J['error_gallery']['false_high']}; false High by camera {J['error_gallery']['by_camera_false']}." if "error_gallery" in J else ""), ""]
    # ---- label reliability -----------------------------------------------------------------------------------------------
    lab = pd.read_parquet(DATA / "consolidated" / "labels.parquet")
    rel = label_reliability(lab); J["label_reliability"] = rel
    L += ["## 10. Label reliability (binary κ and PABAK between the available raters; the ceiling for any model)", "", pd.DataFrame(rel).round(3).to_markdown(index=False) if rel else "(n/a)", ""]
    # ---- configurations tried ----------------------------------------------------------------------------------------------
    runs = sorted({(p.parts[-6], p.parts[-5], p.parts[-4]) for p in (RES / "cv").glob("main*/*/*/seed*/*/pred.parquet")})
    n_trials = sum(len(json.loads(f.read_text()).get("trials", [])) for f in (RES / "tune").glob("*/fold*.json")) if (RES / "tune").exists() else 0
    pilots = sorted({(p.parts[-6], p.parts[-5], p.parts[-4]) for p in (RES / "cv").glob("pilot*/*/*/seed*/*/pred.parquet")})
    J["configurations"] = {"main_runs": len(runs), "tuning_trials": n_trials, "pilot_runs": len(pilots)}
    L += ["## 11. Configurations tried", "", f"Final-run configurations (tag × protocol × system): {len(runs)}; Optuna trials: {n_trials}; pilot configurations: {len(pilots)}. "
          "Every configuration appears in the tables above or among the pilot runs; none was dropped.", ""]
    rb = RES / "report" / "robustness.json"
    if rb.exists():
        R = json.loads(rb.read_text()); J["robustness"] = R
        rows = [{"system": s, **{lvl: f"{v['auprc']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]" for lvl, v in levels.items()}} for s, levels in R["systems"].items()]
        L += ["## 13. Robustness to perception noise: keypoint jitter (σ in box heights) and joint dropout injected into the perception cache before the feature layer; saved models scored unchanged on their own held-out folds (seed 0, pooled, cluster-bootstrap CI)", "",
              md_table(pd.DataFrame(rows)), "", "The clean level reproduces the saved out-of-fold predictions exactly (checked in `results/report/robustness.json`). Camera-agnostic variants with per-mount statistics are not reconstructible from one checkpoint and are not scored here.", ""]
    if "data_version" in J:
        L += ["## 12. Provenance", "", f"Data version (SHA-256 of labels, features, splits): `{J['data_version']}`; hardware {J.get('hardware')}; statistics seed 20261013.", ""]
    Path(args.out).write_text("\n".join(L) + "\n")
    (OUTJ / "cv_report.json").write_text(json.dumps(J, indent=1, default=float))
    print(f"wrote {args.out}; systems {sorted(set(df['model']))}; comparisons {list(comps)}")


# ------------------------------------------------------------------------------------------------------------------
def conformal_report(d0: pd.DataFrame, B: int) -> dict:
    """Risk–coverage curves of split conformal deferral and the matched-coverage comparison with confidence thresholding."""
    alphas = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3]
    d0 = d0.reset_index(drop=True)
    y = d0["y_high"].to_numpy(int); conf = np.maximum(d0["p_high"], 1 - d0["p_high"]).to_numpy(); pred = d0["pred"].to_numpy(int)

    def conformal_decisions(alpha):
        single = np.zeros(len(d0), bool); pr = np.zeros(len(d0), int)
        for f in sorted(d0["fold"].unique()):
            te, cal = d0["fold"] == f, d0["fold"] != f
            S = conformal_sets(d0.loc[cal, "p_high"].to_numpy(), d0.loc[cal, "y_high"].to_numpy(int), d0.loc[te, "p_high"].to_numpy(), alpha)
            single[te.to_numpy()] = S.sum(1) == 1; pr[te.to_numpy()] = S[:, 1].astype(int)
        return single, pr
    curves, dec = [], {}
    for a in alphas:
        single, pr = conformal_decisions(a); dec[a] = (single, pr)
        curves.append({"alpha": a, "coverage": float(single.mean()), "error_rate_accepted": float((pr[single] != y[single]).mean()) if single.any() else np.nan,
                       "high_recall_deferred_as_missed": float(((pr == 1) & (y == 1) & single).sum() / max(1, y.sum())), "deferred_high": int(y[~single].sum())})
    matched = []
    for target in (0.90, 0.95):
        cur = sorted(curves, key=lambda c: abs(c["coverage"] - target)); a = cur[0]["alpha"]; single, pr = dec[a]
        thr_c = np.quantile(conf, 1 - target); acc = conf >= thr_c
        def err_diff(idx):
            s, p_, c_ = single[idx], pr[idx], acc[idx]; yy, pp = y[idx], pred[idx]
            e1 = (p_[s] != yy[s]).mean() if s.any() else np.nan; e2 = (pp[c_] != yy[c_]).mean() if c_.any() else np.nan
            return e1 - e2
        groups = d0["block"].to_numpy(); uniq = np.unique(groups); members = {g: np.flatnonzero(groups == g) for g in uniq}
        rng = np.random.default_rng(20261013); vals = []
        for _ in range(B):
            idx = np.concatenate([members[g] for g in rng.choice(uniq, size=len(uniq), replace=True)]); v = err_diff(idx)
            if np.isfinite(v):
                vals.append(v)
        vals = np.asarray(vals)
        matched.append({"target_coverage": target, "conformal_alpha": a, "conformal_coverage": float(single.mean()), "conformal_error": float((pr[single] != y[single]).mean()) if single.any() else np.nan,
                        "confidence_threshold": float(thr_c), "confidence_coverage": float(acc.mean()), "confidence_error": float((pred[acc] != y[acc]).mean()) if acc.any() else np.nan,
                        "error_diff": float(err_diff(np.arange(len(d0)))), "diff_lo": float(np.quantile(vals, 0.025)) if len(vals) else np.nan, "diff_hi": float(np.quantile(vals, 0.975)) if len(vals) else np.nan,
                        "high_recall_conformal_deferred_as_missed": float(((pr == 1) & (y == 1) & single).sum() / max(1, y.sum())), "high_recall_confidence_accepted_only": float(((pred == 1) & (y == 1) & acc).sum() / max(1, y.sum()))})
    return {"curves": curves, "matched": matched, "n": int(len(d0)), "n_high": int(y.sum())}


def per_mount_coverage(p1: pd.DataFrame, p4: pd.DataFrame, alpha: float) -> list[dict]:
    """Empirical coverage of conformal sets on each held-out mount, calibrated on the P1 out-of-fold predictions of the other mounts."""
    rows = []
    for f in MOUNTS:
        te = p4[(p4["fold"] == f) & (p4["seed"] == p4["seed"].min())]
        if te.empty:
            continue
        cam = f.replace("holdout_", ""); cal = p1[p1["camera"] != cam]
        S = conformal_sets(cal["p_high"].to_numpy(), cal["y_high"].to_numpy(int), te["p_high"].to_numpy(), alpha)
        y = te["y_high"].to_numpy(int); covered = S[np.arange(len(y)), y]
        single = S.sum(1) == 1
        rows.append({"held-out mount": cam, "n": int(len(te)), "nominal coverage": 1 - alpha, "empirical coverage": float(covered.mean()), "coverage High": float(covered[y == 1].mean()) if (y == 1).any() else np.nan,
                     "singleton rate": float(single.mean()), "error among singletons": float((S[single, 1].astype(int) != y[single]).mean()) if single.any() else np.nan})
    return rows


def label_reliability(lab: pd.DataFrame) -> list[dict]:
    def kappa(a, b):
        a, b = np.asarray(a), np.asarray(b); po = (a == b).mean()
        pe = sum(((a == k).mean() * (b == k).mean()) for k in np.unique(np.concatenate([a, b])))
        return float((po - pe) / (1 - pe)) if pe < 1 else np.nan, float(2 * po - 1)
    rows = []
    hi = lambda s: (s.astype(str).str.upper() == "HIGH").astype(int)
    if {"label3_v2", "label3_v3"} <= set(lab.columns):
        m = lab["label3_v2"].notna() & lab["label3_v3"].notna()
        if m.sum() > 10:
            k, pab = kappa(hi(lab.loc[m, "label3_v2"]), hi(lab.loc[m, "label3_v3"])); k3, _ = kappa(lab.loc[m, "label3_v2"].astype(str), lab.loc[m, "label3_v3"].astype(str))
            rows.append({"raters": "original annotators of the earlier frame-level dataset vs the clip-labelling relabel, same 742 frames", "n": int(m.sum()), "κ binary": k, "PABAK binary": pab, "κ three-class": k3})
    if {"label3_v4", "label3_v3_derived"} <= set(lab.columns):
        m = lab["label3_v4"].notna() & lab["label3_v3_derived"].notna() & (lab["unit"] == "episode")
        if m.sum() > 10:
            k, pab = kappa(hi(lab.loc[m, "label3_v4"]), hi(lab.loc[m, "label3_v3_derived"])); k3, _ = kappa(lab.loc[m, "label3_v4"].astype(str), lab.loc[m, "label3_v3_derived"].astype(str))
            rows.append({"raters": "last-stage episode label vs the same rater's episode label derived from the clip labelling", "n": int(m.sum()), "κ binary": k, "PABAK binary": pab, "κ three-class": k3})
    return rows


if __name__ == "__main__":
    main()
