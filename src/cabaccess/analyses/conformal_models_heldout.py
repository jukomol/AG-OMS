"""Held-out PR-AUC of the conformal-analysis models (temporal model, TCN configuration, first
seed, trained without the conformal calibration blocks) next to the Table 3 held-out models (third amendment).
Evaluation only. Writes results/additional/checks/conformal_models_heldout.json.
Run: python -m cabaccess.analyses.conformal_models_heldout"""
from __future__ import annotations

import json

import pandas as pd

from cabaccess.evaluation.metrics import cluster_bootstrap, proba_metrics
from cabaccess.paths import DATA, RESULTS

OUT = RESULTS / "additional" / "checks" / "conformal_models_heldout.json"
A = pd.read_parquet(DATA / "splits" / "assignments.parquet").set_index("uid")[["block"]]


def score(f) -> dict:
    d = pd.read_parquet(f); d = d.drop(columns=[c for c in ("block",) if c in d.columns]).merge(A, left_on="uid", right_index=True, how="left")
    pm = proba_metrics(d["y_high"], d["p_high"]); ci = cluster_bootstrap(lambda x: proba_metrics(x["y_high"], x["p_high"])["auprc"], d, "block", B=2000)
    return {"n": int(len(d)), "n_high": int(d["y_high"].sum()), "auprc": pm["auprc"], "lo": ci["lo"], "hi": ci["hi"], "auroc": pm["auroc"], "source": str(f.relative_to(RESULTS))}


def main() -> None:
    out = {"leave_one_camera_out": {}, "cross_tractor": {}}
    for cam in ("door_A", "door_B2", "mevo_A", "mevo_B"):
        out["leave_one_camera_out"][cam] = {"conformal_analysis_model": score(RESULTS / "cv" / "main_calib" / "P4" / "B5" / "seed0" / cam / "pred.parquet"),
                                            "table3_model": score(RESULTS / "cv" / "main" / "P4" / "B5" / "seed0" / cam / "pred.parquet")}
    for d in ("A", "B"):
        out["cross_tractor"][f"train{d}"] = {"conformal_analysis_model": score(RESULTS / "cv" / "test_B5cal" / "P2" / "B5" / "seed0" / d / "pred.parquet"),
                                             "table3_model": score(RESULTS / "cv" / "test" / "P2" / "B5" / "seed0" / d / "pred.parquet")}
    out["note"] = "temporal model (TCN configuration), first seed; conformal-analysis models trained without the conformal calibration blocks (the model trained on tractor B used its inner-validation set instead)"
    OUT.write_text(json.dumps(out, indent=1, default=float))
    for scope, v in out.items():
        if isinstance(v, dict):
            for k, r in v.items():
                print(scope, k, f"{r['conformal_analysis_model']['auprc']:.3f} vs {r['table3_model']['auprc']:.3f}")


if __name__ == "__main__":
    main()
