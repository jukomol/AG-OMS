"""Third amendment: small corrected values reported in the paper - the proposed model's (and the other learned
systems') pooled PR-AUC on the unit-composition subsets, recomputed from the corrected seed-0 predictions; the
rule engine and gradient boosting are unchanged. Output: results/analyses/composition_subsets.json"""
import json
import sys as _s

import pandas as pd

from cabaccess.evaluation.metrics import cluster_bootstrap, proba_metrics
from cabaccess.paths import DATA, RESULTS

a = pd.read_parquet(DATA / "splits" / "assignments.parquet").set_index("uid")
lab = pd.read_parquet(DATA / "consolidated" / "labels.parquet").set_index("uid")
out = {}
for m in (("B0", "B3", "B2", "B4", "B5", "B6") if not ({"--a9", "--evidence", "--families", "--a8"} & set(_s.argv)) else ()):
    d = pd.concat([pd.read_parquet(f) for f in sorted((RESULTS / "cv" / "main" / "P1" / m / "seed0").glob("fold*/pred.parquet"))])
    d["block"] = a.loc[d.uid, "block"].to_numpy(); d["unit"] = a.loc[d.uid, "unit"].to_numpy(); d["kind"] = lab.loc[d.uid, "v3_kind"].to_numpy()
    subs = {"all": d, "climbs": d[d.unit == "episode"], "clips": d[d.unit == "clip"], "excl_alert_clips": d[d.kind != "raw_hi"], "excl_frame_anchored_21": d[d.kind != "repeat"]}
    res = {}
    for k, g in subs.items():
        ci = cluster_bootstrap(lambda q: proba_metrics(q.y_high, q.p_high)["auprc"], g, "block", B=2000)
        res[k] = {"n": int(len(g)), "n_high": int(g.y_high.sum()), "prevalence": float(g.y_high.mean()), "auprc": float(proba_metrics(g.y_high, g.p_high)["auprc"]), "lo": ci["lo"], "hi": ci["hi"]}
    res["max_abs_change_excl_frame_anchored"] = abs(res["excl_frame_anchored_21"]["auprc"] - res["all"]["auprc"])
    out[m] = res
if out:
    (RESULTS / "analyses").mkdir(parents=True, exist_ok=True); (RESULTS / "analyses" / "composition_subsets.json").write_text(json.dumps({"composition_d1": out}, indent=1, default=float))
for m, r in out.items(): print(m, {k: round(v["auprc"], 3) for k, v in r.items() if isinstance(v, dict)}, "max change excl 21:", round(r["max_abs_change_excl_frame_anchored"], 4))


def a9_rows() -> dict:
    """Exploratory keypoint-only baselines with the same statistics as the other Table 2 rows (report.py functions)."""
    from cabaccess.evaluation.report import compare, per_fold_auprc, pooled
    from cabaccess.training.summary import load
    df = pd.concat([load("main", "P1").query("model in ['B5', 'kp_only', 'B3_kp']")], ignore_index=True)
    df = df.drop(columns=[c for c in ("block",) if c in df.columns]).merge(a[["block"]], left_on="uid", right_index=True, how="left")
    pf = per_fold_auprc(df); res = {}
    for m in ("kp_only", "B3_kp"):
        g0 = df[(df.model == m) & (df.seed == df[df.model == m].seed.min())]
        p0 = pooled(g0, 2000); c = compare(df, pf, m, "B5", 2000); pm = pf[pf.model == m]
        res[m] = {"pooled_seed0": p0, "auprc_mean": float(pm.auprc.mean()), "auprc_sd": float(pm.auprc.std()), "diff": c["bootstrap"]["diff"], "lo": c["bootstrap"]["lo"], "hi": c["bootstrap"]["hi"], "p_corrected_t": c["corrected_t"]["p"]}
    return res


def evidence_p2() -> dict:
    """Every input-coding variant minus the proposed model (TCN configuration) on both cross-tractor directions,
    seed 0, paired cluster bootstrap over blocks (corrected runs). A5 failed part 2 (in-domain loss) and is not scored."""
    from cabaccess.evaluation.metrics import paired_cluster_bootstrap
    tags = {"A1": ("test_A1", "A_cam"), "A2": ("test_A2", "A_cam"), "A3": ("test_A3", "A_cam"), "A4": ("test_A4", "A_cam"), "A6": ("test_A6", "A_noq"), "A7": ("test_A7", "A_cam")}
    out = {}
    for v, (tag, sysname) in tags.items():
        for d in ("A", "B"):
            f = RESULTS / "cv" / tag / "P2" / sysname / "seed0" / d / "pred.parquet"
            if not f.exists():
                continue
            x = pd.read_parquet(f).set_index("uid"); y = pd.read_parquet(RESULTS / "cv" / "test" / "P2" / "B5" / "seed0" / d / "pred.parquet").set_index("uid").loc[x.index]
            x["block"] = a.loc[x.index, "block"]; y["block"] = x["block"]
            pb = paired_cluster_bootstrap(lambda q: proba_metrics(q["y_high"], q["p_high"])["auprc"], x.reset_index(), y.reset_index(), "block", B=2000)
            out.setdefault(v, {})[f"train{d}"] = {"auprc": float(proba_metrics(x.y_high, x.p_high)["auprc"]), "diff": pb["diff"], "lo": pb["lo"], "hi": pb["hi"]}
    return out


def families_heldout() -> dict:
    """Supplementary analysis: the three encoder families (first fold's searched settings) on the held-out cameras (seed 0),
    pooled PR-AUC with cluster-bootstrap interval, and AUROC."""
    out = {}
    for m in ("B5_tcn", "B5_gru", "B5_tr"):
        for cam in ("door_A", "door_B2", "mevo_A", "mevo_B"):
            f = RESULTS / "cv" / "main" / "P4" / m / "seed0" / cam / "pred.parquet"
            if f.exists():
                d = pd.read_parquet(f); d["block"] = a.loc[d.uid, "block"].to_numpy(); pm = proba_metrics(d.y_high, d.p_high)
                ci = cluster_bootstrap(lambda q: proba_metrics(q.y_high, q.p_high)["auprc"], d, "block", B=2000)
                out.setdefault(m, {})[cam] = {"auprc": pm["auprc"], "lo": ci["lo"], "hi": ci["hi"], "auroc": pm["auroc"]}
    return out


def a8() -> dict:
    """Deployable per-camera normalization: proposed model with the held-out camera's statistics from 1, 2, 5 minutes or
    all of its unlabelled footage (>= 10 s from labelled units), seeds 0-2; seed 0 tabulated, seed mean given."""
    rows = []
    for m in ("1", "2", "5", "all"):
        for cam in ("door_A", "door_B2", "mevo_A", "mevo_B"):
            vals, used = [], None
            for sd in (0, 1, 2):
                d = RESULTS / "cv" / f"main_A8_m{m}" / "P4" / "A_cam" / f"seed{sd}" / cam
                if (d / "pred.parquet").exists():
                    x = pd.read_parquet(d / "pred.parquet"); vals.append(proba_metrics(x.y_high, x.p_high)["auprc"])
                    if sd == 0:
                        used = json.loads((d / "info.json").read_text())["deployable_camera_stats"][cam]["used_minutes"]
            if vals:
                rows.append({"minutes": m, "camera": cam, "auprc": vals[0], "auprc_seed_mean": float(sum(vals) / len(vals)), "used_minutes": used})
    return {"rows": rows, "note": "Statistics of the training cameras from their training units (labels unused); the held-out camera's statistics from unlabelled footage at least 10 s from every labelled unit, first minutes in time order; requested amounts above the available footage use all of it (tractor B door camera: about 0.1 min available)."}


if __name__ == "__main__":
    import sys
    if "--a8" in sys.argv:
        r = a8(); (RESULTS / "analyses" / "a8_deployable.json").write_text(json.dumps(r, indent=1, default=float))
        print([(x["minutes"], x["camera"], round(x["auprc"], 3), x["used_minutes"]) for x in r["rows"]])
    if "--families" in sys.argv:
        J = json.loads((RESULTS / "analyses" / "composition_subsets.json").read_text()); J["families_heldout_cameras"] = families_heldout()
        (RESULTS / "analyses" / "composition_subsets.json").write_text(json.dumps(J, indent=1, default=float))
        print({m: {c: round(v["auprc"], 3) for c, v in r.items()} for m, r in J["families_heldout_cameras"].items()})
    if "--evidence" in sys.argv:
        J = json.loads((RESULTS / "analyses" / "composition_subsets.json").read_text()); J["evidence_P2"] = evidence_p2()
        (RESULTS / "analyses" / "composition_subsets.json").write_text(json.dumps(J, indent=1, default=float))
        print({v: {d: round(x["diff"], 3) for d, x in r.items()} for v, r in J["evidence_P2"].items()})
    if "--a9" in sys.argv:
        J = json.loads((RESULTS / "analyses" / "composition_subsets.json").read_text()); J["A9"] = a9_rows()
        (RESULTS / "analyses" / "composition_subsets.json").write_text(json.dumps(J, indent=1, default=float))
        print({m: (round(v["pooled_seed0"]["auprc"], 3), round(v["diff"], 3), round(v["lo"], 3), round(v["hi"], 3)) for m, v in J["A9"].items()})
