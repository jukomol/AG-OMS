"""Held-out scoring, run once after the analysis plan was fixed: scores P2 (cross-tractor hold-out, both directions)
and P3 (the fixed test set of 63 climbs, reused and declared leaky) with the cross-validated systems at fold-0's tuned
choices, three seeds, and writes ``reports/test_results.md``. Refuses to run a second time (``results/test/`` exists)
and without the written approval text, which it records. B1 on P3 = the stored held-out predictions of the episode
Transformer of the last development stage, collapsed to two classes.
Run: ``python -m cabaccess.evaluation.test_set --approval "<approval text>" --a-variants "A6:A_noq:" "A1:A_cam:--std-per-camera"``"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from cabaccess.evaluation.metrics import binary_metrics, cluster_bootstrap, delong_test, mcnemar, paired_cluster_bootstrap, proba_metrics
from cabaccess.evaluation.report import NAMES, align, fmt_ci, holm, md_table
from cabaccess.paths import RESULTS
from cabaccess.training.summary import load  # noqa: F401  (rebound in main for the original analysis)

RES, REP, PAPER = RESULTS / "original_analysis", RESULTS / "original_analysis" / "reports", RESULTS / "original_analysis" / "paper_assets"
TEST = RES / "test"
PAIRS = [("B5", "B2"), ("B2", "B1"), ("B5", "B3"), ("B6", "B5"), ("A6", "B5"), ("A1", "B5"), ("A6", "B3"), ("A1", "B3")]


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def b1_test() -> pd.DataFrame:
    from cabaccess.models.earlier_stage import load_b1
    d = load_b1("test")
    if d.empty:
        return d
    if "model" in d.columns and d["model"].nunique() > 1:
        pref = [m for m in d["model"].unique() if "B5" in str(m)]; d = d[d["model"] == (pref[0] if pref else d["model"].mode().iat[0])]
    d = d[d["seed"] == d["seed"].min()] if "seed" in d.columns else d
    out = pd.DataFrame({"uid": "v4:episode:" + d["episode_id"].astype(str), "p_high": d["p_High"].astype(float).to_numpy(), "pred": (d["pred3"].astype(int) == 2).astype(int), "model": "B1", "seed": 0, "fold": "v4test"})
    out["threshold"] = np.nan
    return out.drop_duplicates("uid")


def protocol_table(df: pd.DataFrame, B: int, descriptive: bool) -> tuple[pd.DataFrame, dict]:
    rows, J = [], {}
    for m, g in df.groupby("model"):
        g0 = g[g["seed"] == g["seed"].min()]
        pm, bm = proba_metrics(g0["y_high"], g0["p_high"]), binary_metrics(g0["y_high"], g0["pred"])
        ci = cluster_bootstrap(lambda d: proba_metrics(d["y_high"], d["p_high"])["auprc"], g0, "block", B=B) if g0["block"].nunique() > 1 else {"lo": np.nan, "hi": np.nan}
        seeds = g.groupby("seed").apply(lambda x: proba_metrics(x["y_high"], x["p_high"])["auprc"], include_groups=False)
        J[m] = {"auprc": pm["auprc"], "lo": ci["lo"], "hi": ci["hi"], "auroc": pm["auroc"], "recall": bm["high_recall"], "precision": bm["high_precision"], "f1": bm["high_f1"], "seeds": seeds.round(3).to_dict(), "n": int(len(g0)), "n_high": int(g0["y_high"].sum()),
                "ece": pm.get("ece", np.nan), "brier": pm.get("brier", np.nan)}
        rows.append({"system": NAMES.get(m, m), "AUPRC [95 % CI over blocks]" + (" (descriptive: 5 blocks)" if descriptive else ""): fmt_ci(pm["auprc"], ci["lo"], ci["hi"]), "seeds": " / ".join(f"{v:.2f}" for v in seeds), "AUROC": f"{pm['auroc']:.3f}",
                     "High recall @θ": f"{bm['high_recall']:.3f}", "precision": f"{bm['high_precision']:.3f}", "F1": f"{bm['high_f1']:.3f}", "spec.": f"{bm.get('specificity', np.nan):.3f}", "MCC": f"{bm.get('mcc', np.nan):.3f}",
                     "Brier / ECE": f"{pm.get('brier', np.nan):.3f} / {pm.get('ece', np.nan):.3f}", "n (High)": f"{len(g0)} ({int(g0['y_high'].sum())})"})
    return pd.DataFrame(rows), J


def comparisons(df: pd.DataFrame, B: int) -> tuple[pd.DataFrame, dict]:
    rows, J = [], {}
    for a, b in PAIRS:
        if a not in set(df["model"]) or b not in set(df["model"]):
            continue
        da, db = df[(df["model"] == a) & (df["seed"] == df[df["model"] == a]["seed"].min())], df[(df["model"] == b) & (df["seed"] == df[df["model"] == b]["seed"].min())]
        da, db = align(da, db)
        if len(da) < 10:
            continue
        pb = paired_cluster_bootstrap(lambda d: proba_metrics(d["y_high"], d["p_high"])["auprc"], da, db, "block", B=B) if da["block"].nunique() > 1 else {"diff": np.nan, "lo": np.nan, "hi": np.nan, "p": np.nan}
        pf = paired_cluster_bootstrap(lambda d: binary_metrics(d["y_high"], d["pred"])["high_f1"], da, db, "block", B=min(B, 500)) if da["block"].nunique() > 1 else {"diff": np.nan, "lo": np.nan, "hi": np.nan, "p": np.nan}
        dl = delong_test(da["y_high"], da["p_high"], db["p_high"]); mc = mcnemar(da["pred"] == da["y_high"], db["pred"] == db["y_high"])
        J[f"{a} − {b}"] = {"n": int(len(da)), "bootstrap_auprc": pb, "bootstrap_f1": pf, "delong": dl, "mcnemar": mc}
        rows.append({"comparison": f"{a} − {b}", "n": len(da), "Δ AUPRC [95 % CI]": fmt_ci(pb["diff"], pb["lo"], pb["hi"]), "p (bootstrap)": f"{pb['p']:.3f}", "Δ High-F1 [CI]": fmt_ci(pf["diff"], pf["lo"], pf["hi"]),
                     "Δ AUROC (DeLong)": f"{dl['diff']:+.3f}, p {dl['p']:.3f}" if np.isfinite(dl["p"]) else "n/a", "McNemar": f"only a {mc['only_a_correct']} / only b {mc['only_b_correct']}, p {mc['p']:.3f}"})
    hp = holm({k: v["bootstrap_auprc"]["p"] for k, v in J.items()})
    for r in rows:
        r["Holm p (bootstrap)"] = f"{hp[r['comparison']]:.3f}" if np.isfinite(hp[r["comparison"]]) else "n/a"; J[r["comparison"]]["holm_p"] = hp[r["comparison"]]
    return pd.DataFrame(rows), J


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--approval", required=True, help="the written approval to score the held-out sets, verbatim")
    ap.add_argument("--systems", nargs="+", default=["B0", "B3", "B2", "B5", "B6"])
    ap.add_argument("--a-variants", nargs="*", default=[], help="A-system variants to score, as name:system:flags, e.g. 'A6:A_noq:' 'A1:A_cam:--std-per-camera' (recorded; the first is the primary)")
    ap.add_argument("--seeds", nargs="+", default=["0", "1", "2"]); ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--skip-b6-p2", action="store_true", help="skip B6 on P2 when no tractor-specific pretraining exists")
    ap.add_argument("--assemble-only", action="store_true", help="rebuild reports/test_results.md from the predictions already scored (no model is run; the once-only rule is untouched)")
    ap.add_argument("--amendment", default=None, choices=["3"], help="third amendment: a labelled post hoc re-analysis after the preprocessing defect, scored once under "
                    "its own ID in test_amendment3/ with --prep d1; the original one-time results stay untouched and read-only")
    a = ap.parse_args()
    global TEST, RES, REP, PAPER, load
    extra_cv = []
    if a.amendment == "3":
        RES = RESULTS; TEST = RES / "test_amendment3"; REP = RES / "reports"; PAPER = RES / "paper_assets"
        extra_cv = ["--prep", "d1", "--out-root", str(RES)]
    else:
        import importlib
        import os
        os.environ["CABACCESS_RESULTS"] = str(RES)                                     # the summaries read the original analysis
        import cabaccess.training.summary as summary_mod
        load = importlib.reload(summary_mod).load
        extra_cv = ["--prep", "original", "--out-root", str(RES)]
    for d in (REP, PAPER / "tables"):
        d.mkdir(parents=True, exist_ok=True)
    variants = [v.split(":", 2) for v in a.a_variants]
    if a.assemble_only:
        if not TEST.exists():
            raise SystemExit("nothing scored yet")
    else:
        if TEST.exists():
            raise SystemExit(f"{TEST} exists: these held-out sets are scored exactly once per analysis ID (the third amendment has its own ID). Refusing.")
        TEST.mkdir(parents=True)
        (TEST / "approval.json").write_text(json.dumps({"approval": a.approval, "analysis_id": f"amendment_{a.amendment}" if a.amendment else "original_one_time_scoring",
                                                        "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "systems": a.systems, "a_variants": variants, "seeds": a.seeds}, indent=1))
    py = [sys.executable, "-m", "cabaccess.training.cv", "--tuned", "--tuned-fold", "0", "--seeds", *a.seeds, "--tag", "test", *extra_cv]
    for proto in (() if a.assemble_only else ("P2", "P3")):
        base = [m for m in a.systems if m != "B6"]
        run(py + ["--protocol", proto, "--models", *base])
        if "B6" in a.systems and not (proto == "P2" and a.skip_b6_p2):
            root = str(RES)
            pat = f"{root}/pretrain/{{family}}/fold0/encoder.pt" if proto == "P3" else f"{root}/pretrain/{{family}}/p2_{{fold}}/encoder.pt"
            run(py + ["--protocol", proto, "--models", "B6", "--init-encoder", pat])
        for name, system, flags in variants:
            run(py + ["--protocol", proto, "--models", system, "--tag", f"test_{name}", *flags.split()])
    # ---- assemble -----------------------------------------------------------------------------------------------
    from cabaccess.training.cv import load_units
    assign, _ = load_units(); meta = assign.set_index("uid")[["block", "camera", "tractor", "unit"]]
    approval = json.loads((TEST / "approval.json").read_text())["approval"] if a.assemble_only else a.approval
    J = {"approval": approval, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}; L = ["# Held-out results (scored once)", "",
         f"Generated by `cabaccess.evaluation.test_set` on {J['at']} with the written approval (\"{approval}\"). Pre-registered in the analysis plan: P2 = cross-tractor hold-out, both "
         "directions (session-disjoint by construction); P3 = the fixed test set, reused (63 labelled climbs, 8 High, five time blocks) with its binary labels — **not** session- or operator-disjoint from the "
         "development pool; its CIs rest on five blocks and are descriptive. Models use fold-0's tuned hyper-parameters; nothing was tuned on P2 or P3.", ""]
    for proto, title in (("P2", "P2 — cross-tractor hold-out"), ("P3", "P3 — fixed test set, reused (declared leaky)")):
        df = load("test", proto)
        for name, system, flags in variants:
            dA = load(f"test_{name}", proto)
            if not dA.empty:
                df = pd.concat([df, dA.assign(model=name)], ignore_index=True)
        if proto == "P3":
            b1 = b1_test()
            if not b1.empty:
                ev = assign[assign["v4_test_episode"] & (assign["v4_y_high"] >= 0)].set_index("uid")
                b1 = b1[b1["uid"].isin(ev.index)].copy(); b1["y_high"] = ev.loc[b1["uid"], "v4_y_high"].to_numpy(float)
                df = pd.concat([df, b1], ignore_index=True)
        if df.empty:
            L += [f"## {title}", "", "(no runs)", ""]; continue
        df = df.drop(columns=[c for c in ("block", "camera", "tractor", "unit") if c in df.columns]).merge(meta, left_on="uid", right_index=True, how="left")
        if proto == "P2":
            L += [f"## {title}", ""]
            J["P2"] = {}
            for direction in sorted(df["fold"].unique()):
                sub = df[df["fold"] == direction]; t, j = protocol_table(sub, a.B, descriptive=False); c, jc = comparisons(sub, a.B)
                J["P2"][direction] = {"table": j, "comparisons": jc}
                t.to_csv(PAPER / "tables" / f"test_P2_{direction}.csv", index=False); c.to_csv(PAPER / "tables" / f"test_P2_{direction}_comparisons.csv", index=False)
                one = sub[(sub["model"] == "B0") & (sub["seed"] == sub["seed"].min())] if "B0" in set(sub["model"]) else sub[sub["model"] == sub["model"].iat[0]].pipe(lambda x: x[x["seed"] == x["seed"].min()])
                L += [f"### train on tractor {direction.replace('train', '')} → scored on the other tractor ({len(one)} units, {int(one['y_high'].sum())} High)", "", md_table(t), "", "Paired comparisons (seed 0; Holm over the pre-registered family):", "", md_table(c), ""]
            for name, _, _ in variants:
                if name in set(df["model"]) and "B5" in set(df["model"]):
                    signs = {d: J["P2"][d]["comparisons"].get(f"{name} − B5", {}).get("bootstrap_auprc", {}).get("diff", np.nan) for d in J["P2"]}
                    J[f"decision_{name}_P2"] = {"signs": signs, "direction_holds": bool(all(np.isfinite(v) and v >= 0 for v in signs.values()))}
                    L += [f"**A-system variant {name} on P2 (pre-specified criterion 'P2 direction holds'):** Δ AUPRC {name} − B5 by direction {dict((k, round(v, 3)) for k, v in signs.items())} → {'holds' if J[f'decision_{name}_P2']['direction_holds'] else 'does not hold'}.", ""]
        else:
            t, j = protocol_table(df, a.B, descriptive=True); c, jc = comparisons(df, a.B); J["P3"] = {"table": j, "comparisons": jc}
            t.to_csv(PAPER / "tables" / "test_P3.csv", index=False); c.to_csv(PAPER / "tables" / "test_P3_comparisons.csv", index=False)
            L += [f"## {title}", "", md_table(t), "", "Paired comparisons (seed 0; B1 = stored held-out predictions of the earlier episode Transformer, collapsed; Holm over the family):", "", md_table(c), ""]
    (REP / "test_results.md").write_text("\n".join(L) + "\n"); (RES / "report").mkdir(parents=True, exist_ok=True); (RES / "report" / "test_report.json").write_text(json.dumps(J, indent=1, default=float))
    print("wrote", REP / "test_results.md")


if __name__ == "__main__":
    main()
