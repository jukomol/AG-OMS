"""Evaluation-only checks that need no new training. Reads stored predictions and cached features only; writes
results/additional/checks/evaluation_checks.json, one entry per key below.

conformal_models  Table 2 models vs the separate conformal-calibration models (trained without the calibration blocks).
outside_family  Friedman and pairwise Wilcoxon tests on fold means (n = 5 folds, seeds averaged) instead of 15 fold x seed values.
per_protocol  No-deferral reference rows for the deferral analysis: error and high-risk recall when every unit receives a
     verdict, at the 0.5 boundary and at the frozen threshold, for the same models and units as Table 4.
posthoc_values  Cross-tractor scores with intervals of the pose-only, camera-mixing and within-clip variants (Table 3B).
class_feature_shares Rule-engine composition of the low-risk development-pool units (same definitions as the high-risk composition analysis).
Run: python -m cabaccess.analyses.evaluation_checks"""
from __future__ import annotations

import glob
import itertools
import json

import numpy as np
import pandas as pd
import scipy.stats as sps

from cabaccess.evaluation.metrics import cluster_bootstrap, proba_metrics
from cabaccess.paths import DATA, RESULTS
from cabaccess.training.data import channels, frames

OUT = RESULTS / "additional" / "checks"
A = pd.read_parquet(DATA / "splits" / "assignments.parquet").set_index("uid")


def preds(path_glob: str) -> pd.DataFrame:
    fs = sorted(glob.glob(str(path_glob)))
    if not fs:
        raise FileNotFoundError(path_glob)
    d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    return d.drop(columns=[c for c in ("block",) if c in d.columns]).merge(A[["block"]], left_on="uid", right_index=True, how="left")


def pooled(d: pd.DataFrame) -> dict:
    m = proba_metrics(d["y_high"], d["p_high"]); ci = cluster_bootstrap(lambda x: proba_metrics(x["y_high"], x["p_high"])["auprc"], d, "block", B=2000)
    return {"n": int(len(d)), "n_high": int(d["y_high"].sum()), "auprc": m["auprc"], "lo": ci["lo"], "hi": ci["hi"], "auroc": m["auroc"]}


def conformal_models() -> dict:
    main = preds(RESULTS / "cv" / "main" / "P1" / "B5" / "seed0" / "fold*" / "pred.parquet")
    cal = preds(RESULTS / "cv" / "main_calib" / "P1" / "B5" / "seed0" / "fold*" / "pred.parquet")
    cs = json.loads((RESULTS / "analyses" / "calibration_sizes.json").read_text())["in_domain"]
    return {"table2_proposed_model": pooled(main), "conformal_models_without_calibration_blocks": pooled(cal),
            "training_part_units": {f: v["training_part"] for f, v in cs.items()}, "calibration_block_units": {f: v["n_units"] for f, v in cs.items()},
            "note": "Table 2 models train on the full training part; the conformal analysis uses separate runs of the proposed model (seed 0) trained with the calibration blocks removed"}


def outside_family() -> dict:
    pf = pd.read_csv(RESULTS / "paper_assets" / "tables" / "per_fold_seed_auprc_P1.csv")
    systems = ["B0", "B3", "B2", "B4", "B5", "B6"]
    fm = pf[pf["model"].isin(systems)].groupby(["model", "fold"])["auprc"].mean().unstack("model")[systems]
    stat, p = sps.friedmanchisquare(*[fm[s].to_numpy() for s in systems])
    pairs = []
    for a, b in itertools.combinations(systems, 2):
        d = fm[a] - fm[b]
        pairs.append((f"{a} vs {b}", float(sps.wilcoxon(d).pvalue) if (d != 0).any() else 1.0, float(d.mean())))
    pairs.sort(key=lambda t: t[1]); m = len(pairs); out, run = {}, 0.0
    for r, (k, pv, md) in enumerate(pairs):
        run = max(run, min(1.0, (m - r) * pv)); out[k] = {"p": pv, "p_holm": run, "mean_diff": md}
    from cabaccess.evaluation.metrics import corrected_resampled_ttest
    ct = {f"{x} − B5": corrected_resampled_ttest(fm[x].to_numpy(), fm["B5"].to_numpy(), n_train=0.8, n_test=0.2) for x in ("B0", "B4")}   # same construction as the pre-specified family (fold means, r = 5)
    fam = json.loads((RESULTS / "report" / "cv_report.json").read_text()) if (RESULTS / "report" / "cv_report.json").exists() else {}
    raw = {k: v["corrected_t"]["p"] for k, v in fam.get("comparisons", {}).items() if isinstance(v.get("corrected_t"), dict) and v["corrected_t"].get("p") == v["corrected_t"].get("p") and v["corrected_t"].get("p") is not None and v.get("holm_p") == v.get("holm_p")}
    raw.update({k: v["p"] for k, v in ct.items()})                                          # the two post hoc contrasts added to the Holm family
    order = sorted(raw, key=raw.get); m_ = len(order); run_, holm = 0.0, {}
    for r_, k in enumerate(order):
        run_ = max(run_, min(1.0, (m_ - r_) * raw[k])); holm[k] = run_
    ct = {k: {**v, "holm_p_if_added_to_family": holm[k], "family_size_with_additions": m_} for k, v in ct.items()}
    return {"corrected_t_outside_family": ct, "n_folds": int(len(fm)), "fold_means": fm.round(6).to_dict(), "friedman_statistic": float(stat), "friedman_p": float(p), "pairs": out,
            "note": "five fold means (seeds averaged); with n = 5 the smallest two-sided exact Wilcoxon p is 0.0625, so no pair can reach p < 0.05"}


def no_deferral(d: pd.DataFrame) -> dict:
    y = d["y_high"].to_numpy(int); p05 = (d["p_high"].to_numpy() >= 0.5).astype(int); pt = d["pred"].to_numpy(int)
    return {"n": int(len(d)), "boundary_0.5": {"error": float((p05 != y).mean()), "high_recall": float(p05[y == 1].mean())},
            "frozen_threshold": {"error": float((pt != y).mean()), "high_recall": float(pt[y == 1].mean())}}


def per_protocol() -> dict:
    out = {"in_domain": no_deferral(preds(RESULTS / "cv" / "main_calib" / "P1" / "B5" / "seed0" / "fold*" / "pred.parquet")), "leave_one_camera_out": {}, "cross_tractor": {}}
    for cam in ("door_A", "door_B2", "mevo_A", "mevo_B"):
        out["leave_one_camera_out"][cam] = no_deferral(preds(RESULTS / "cv" / "main_calib" / "P4" / "B5" / "seed0" / cam / "pred.parquet"))
    for d in ("A", "B"):
        out["cross_tractor"][f"train{d}"] = no_deferral(preds(RESULTS / "cv" / "test_B5cal" / "P2" / "B5" / "seed0" / d / "pred.parquet"))
    out["note"] = "same models and units as the corrected deferral analysis (Table 4); every unit receives a verdict"
    return out


def class_feature_shares() -> dict:
    ch = channels()["channels"]; i = {c: ch.index(c) for c in ("facing_out", "contact_upper", "on_steps", "airborne")}
    dev = A[A["in_core"] & (A["pool"] == "dev")]
    res = {}
    for name, sub in (("high_risk", dev[dev["y_high"] == 1]), ("low_risk", dev[dev["y_high"] == 0])):
        fo = lt3 = air = none = nov = 0
        for u in sub.index:
            X, v = frames()[u]
            if not v.any():
                none += 1; nov += 1; continue
            a = bool((X[v, i["facing_out"]] > 0.5).any()); b = bool(((X[v, i["contact_upper"]] < 3) & (X[v, i["on_steps"]] > 0.5)).any()); c = bool((X[v, i["airborne"]] > 0.5).any())
            fo += a; lt3 += b; air += c; none += not (a or b or c)
        res[name] = {"units": int(len(sub)), "any_facing_away": fo, "any_below3_contacts_on_steps": lt3, "any_airborne": air, "none": none, "no_valid_frame": nov}
    res["note"] = "rule-engine-derived, primary person, any frame; the contact count rests on a single-view estimate with kappa 0.14 against hand counts"
    return res


def posthoc_values() -> dict:
    """Cross-tractor scores of the three pre-specified variants scored under the third amendment."""
    out = {}
    for tag, name in (("test_A2", "A2"), ("test_A3", "A3"), ("test_A4", "A4")):
        for d, key in (("A", "trainA_scored_on_B"), ("B", "trainB_scored_on_A")):
            out.setdefault(name, {})[key] = pooled(preds(RESULTS / "cv" / tag / "P2" / "A_cam" / "seed0" / d / "pred.parquet"))
    return out


def attention_example(uid: str) -> dict:
    """Attention curve of Figure 1: the clip's fold model of the conformal analysis (trained without the calibration
    blocks), its probability, frozen threshold, attention weights and the marginal split-conformal quantile at error
    level 0.10 from that model's dedicated calibration blocks."""
    d = RESULTS / "cv" / "main_calib" / "P1" / "B5" / "seed0" / "fold3"
    t = pd.read_parquet(d / "pred.parquet").set_index("uid"); c = pd.read_parquet(d / "calib.parquet")
    att = np.asarray(np.load(d / "attn.npz", allow_pickle=True)[uid], float)
    y, pc = c["y_high"].to_numpy(int), c["p_high"].to_numpy()
    sc = np.where(y == 1, 1 - pc, pc); n = len(sc); q = float(np.quantile(sc, min(1.0, np.ceil((n + 1) * 0.9) / n), method="higher"))
    p_ = float(t.at[uid, "p_high"]); low_in, high_in = p_ <= q, (1 - p_) <= q
    verdict = "high risk" if (high_in and not low_in) else "low risk" if (low_in and not high_in) else "deferred"
    return {"uid": uid, "fold_dir": "fold3", "label": int(t.at[uid, "y_high"]), "probability": p_, "threshold": float(t.at[uid, "threshold"]),
            "temperature": float(t.at[uid, "temperature"]) if "temperature" in t.columns else None, "frames": int(len(att)), "uniform_attention": 1.0 / len(att),
            "attention": att.tolist(), "attention_max": float(att.max()), "attention_min": float(att.min()), "conformal_quantile_alpha_0.10": q,
            "calibration_units": int(n), "verdict_alpha_0.10": verdict, "source": str(d.relative_to(RESULTS))}


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Evaluation-only checks on stored predictions.")
    ap.add_argument("--attention-uid", required=True, help="unit whose attention weights are shown in Figure 1 (a development-pool clip of fold 3)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"conformal_models": conformal_models(), "outside_family": outside_family(), "per_protocol": per_protocol(), "class_feature_shares": class_feature_shares(), "posthoc_values": posthoc_values(), "attention_example": attention_example(a.attention_uid)}
    (OUT / "evaluation_checks.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: (v if k != "outside_family" else {kk: vv for kk, vv in v.items() if kk != "fold_means"}) for k, v in res.items()}, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
