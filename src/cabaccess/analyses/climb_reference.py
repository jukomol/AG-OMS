"""Sensitivity of the in-domain results to the climb reference label (evaluation only, no retraining). All labels are
from the same rater (the dashboard climb labels and the clip labels). The
stored out-of-fold predictions (seed 0, corrected runs) of the six main systems are re-scored with the label of the 94
development-pool climbs set to
  frozen        the reference in labels.parquet (dashboard save at the corpus freeze; = final save on 121 of 122 climbs)
  first_save    the first (pre-reveal) dashboard save
  clip_derived  the label derived from the same rater's clips (hand_labels rule), where one exists; otherwise frozen
Clip labels are unchanged. Also: agreement statistics between first save and clip-derived label on the climbs that have
both (binary kappa, PABAK, three-level kappa, confusion matrix, same/other view), with 95 % cluster-bootstrap intervals
over time blocks. Source of the per-climb labels: data/consolidated/climb_label_provenance.md (CSV section).
Writes additional/sensitivity_climb_reference.csv and additional/checks/climb_reference.json under the results root."""
from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from cabaccess.evaluation.metrics import cluster_bootstrap, proba_metrics
from cabaccess.evaluation.report import b1_predictions
from cabaccess.paths import DATA, RESULTS

OUT = RESULTS / "additional"
A = pd.read_parquet(DATA / "splits" / "assignments.parquet").set_index("uid")


def provenance() -> pd.DataFrame:
    t = (DATA / "consolidated" / "climb_label_provenance.md").read_text()
    body = t.split("```csv\n", 1)[1].split("```", 1)[0]
    return pd.read_csv(io.StringIO(body)).set_index("uid")


def oof(code: str) -> pd.DataFrame:
    import glob
    fs = sorted(glob.glob(str(RESULTS / "cv" / "main" / "P1" / code / "seed0" / "fold*" / "pred.parquet")))
    d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    return d[["uid", "p_high", "y_high"]].merge(A[["block", "unit"]], left_on="uid", right_index=True, how="left")


def score(d: pd.DataFrame) -> dict:
    m = proba_metrics(d["y_high"], d["p_high"]); ci = cluster_bootstrap(lambda x: proba_metrics(x["y_high"], x["p_high"])["auprc"], d, "block", B=1000)
    return {"n": int(len(d)), "n_high": int(d["y_high"].sum()), "auprc": m["auprc"], "lo": ci["lo"], "hi": ci["hi"], "auroc": m["auroc"]}


def binhigh(s: pd.Series) -> pd.Series:
    return (s.astype(str).str.upper() == "HIGH").astype(int)


def kappa_block(x: pd.Series, y: pd.Series, blocks: pd.Series, B: int = 1000) -> dict:
    df = pd.DataFrame({"x": x.values, "y": y.values, "b": blocks.values})
    k = cohen_kappa_score(df["x"], df["y"]) if df["x"].nunique() > 1 or df["y"].nunique() > 1 else np.nan
    rng = np.random.default_rng(20261013); bl = df["b"].unique(); ks = []
    for _ in range(B):
        s = pd.concat([df[df["b"] == b] for b in rng.choice(bl, len(bl))])
        if s["x"].nunique() > 1 or s["y"].nunique() > 1:
            ks.append(cohen_kappa_score(s["x"], s["y"]))
    return {"kappa": float(k), "lo": float(np.quantile(ks, 0.025)), "hi": float(np.quantile(ks, 0.975))}


def main() -> None:
    P = provenance()
    dev_climbs = A[(A["pool"] == "dev") & (A["unit"] == "episode")].index
    P = P.reindex(dev_climbs)
    refs = {"frozen": binhigh(P["reference_label3"]), "first_save": binhigh(P["R2_first"].fillna(P["reference_label3"])),
            "clip_derived": binhigh(P["R1_clip_derived"].fillna(P["reference_label3"]))}
    counts = {"climbs": int(len(P)), "with_first_save": int(P["R2_first"].notna().sum()), "with_clip_derived": int(P["R1_clip_derived"].notna().sum()),
              "changed_vs_frozen": {k: int((v != refs["frozen"]).sum()) for k, v in refs.items()}, "high": {k: int(v.sum()) for k, v in refs.items()}}
    rows = []
    systems = {"B0": "rule engine", "B3": "gradient boosting", "B2": "retrained episode Transformer", "B4": "mean pooling", "B5": "temporal model", "B6": "pretrained variant"}
    b1 = b1_predictions(set(A[A["pool"] == "dev"].index))
    for ref, lab in refs.items():
        for code, name in systems.items():
            d = oof(code); m = d["uid"].isin(lab.index)
            d.loc[m, "y_high"] = d.loc[m, "uid"].map(lab).astype(int)
            rows.append({"reference": ref, "system": name, "scope": "all units", **score(d)})
            rows.append({"reference": ref, "system": name, "scope": "whole climbs", **score(d[m])})
        if not b1.empty:
            e = b1[b1["uid"].isin(lab.index)].copy(); e["y_high"] = e["uid"].map(lab).astype(int)
            e = e.merge(A[["block"]], left_on="uid", right_index=True, how="left")
            rows.append({"reference": ref, "system": "episode Transformer as trained", "scope": "whole climbs", **score(e)})
    res = pd.DataFrame(rows); res.to_csv(OUT / "sensitivity_climb_reference.csv", index=False)
    both = P[P["R2_first"].notna() & P["R1_clip_derived"].notna()]
    allc = provenance(); allb = allc[allc["R2_first"].notna() & allc["R1_clip_derived"].notna() & allc["in_core"]]
    blk = A.reindex(allb.index)["block"]
    agree = {"n": int(len(allb)), "binary_first_vs_clip": kappa_block(binhigh(allb["R2_first"]), binhigh(allb["R1_clip_derived"]), blk),
             "binary_final_vs_clip": kappa_block(binhigh(allb["R2_final"]), binhigh(allb["R1_clip_derived"]), blk),
             "three_level_first_vs_clip": float(cohen_kappa_score(allb["R2_first"], allb["R1_clip_derived"])),
             "pabak_first_vs_clip": float(2 * (binhigh(allb["R2_first"]) == binhigh(allb["R1_clip_derived"])).mean() - 1),
             "confusion_first_rows_clip_cols": pd.crosstab(allb["R2_first"], allb["R1_clip_derived"]).to_dict(),
             "by_view": {v: {"n": int(len(g)), **kappa_block(binhigh(g["R2_first"]), binhigh(g["R1_clip_derived"]), A.reindex(g.index)["block"])} for v, g in allb.groupby("R1_view")}}
    out = {"note": "all labels are the same rater's; evaluation only", "counts": counts, "agreement_dashboard_vs_clip_derived": agree,
           "dev_climbs_with_both": int(len(both))}
    (OUT / "checks" / "climb_reference.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float)[:2500])
    print(res.pivot_table(index=["system", "scope"], columns="reference", values="auprc").round(3).to_string())


if __name__ == "__main__":
    main()
