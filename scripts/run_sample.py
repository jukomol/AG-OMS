"""Run the pipeline end to end on the 20 synthetic sample units (CPU, under a minute).

Steps: perception output -> perception cache -> rule engine (every frame) -> feature layer (164 channels) ->
rule-engine scorer (Eq. 7), gradient boosting and the temporal model in five-fold cross-validation (temperature
calibration and the frozen threshold on inner validation) -> split conformal deferral on the out-of-fold scores.

The sample holds 20 artificial units (``scripts/make_synthetic_sample.py``), so the scores say nothing about the
method's accuracy; the run shows that the code runs and how its outputs look. Writes ``<work>/per_unit.csv`` and ``<work>/summary.json``
(default ``outputs/sample``).

Run: ``uv run python scripts/run_sample.py [--sample data/sample] [--work outputs/sample]``
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path


def prepare(sample: Path, work: Path) -> None:
    """Lay the sample out as the pipeline expects it under ``work/data``."""
    import pandas as pd

    raw = work / "data" / "processed" / "raw_perception"; raw.mkdir(parents=True, exist_ok=True)
    for f in sorted((sample / "perception").glob("*.jsonl")):
        shutil.copy(f, raw / f.name)
    interim = work / "data" / "interim"; interim.mkdir(parents=True, exist_ok=True)
    shutil.copy(sample / "geometry" / "zones.json", interim / "zones.json")
    pd.read_csv(sample / "geometry" / "sequences.csv").to_parquet(interim / "sequences.parquet", index=False)
    cons = work / "data" / "derived" / "features" / "consensus_masks"; cons.mkdir(parents=True, exist_ok=True)
    for f in sorted((sample / "consensus_masks").glob("*.npz")):              # computed from the whole recordings
        shutil.copy(f, cons / f.name)


def labels(sample: Path, n_folds: int):
    """Unit table in the layout of ``data/consolidated/labels.parquet``, with block-grouped folds (one unit per block)."""
    import numpy as np
    import pandas as pd

    u = pd.read_csv(sample / "units.csv", dtype={"track_ids": str})
    u["track_ids"] = u["track_ids"].where(u["track_ids"].notna(), None)
    u = u.assign(native_id=u["uid"], in_core=True, tractor=u["camera"].str.split("_").str[1].str[0], session=u["sequence_id"], operator_group="not recorded",
                 block=np.arange(len(u)), y3=np.where(u["y_high"] == 1, 2, 0), label3=np.where(u["y_high"] == 1, "HIGH", "LOW"))
    fold = np.zeros(len(u), int)                                       # stratified: high-risk units spread over the folds
    for cls in (1, 0):
        idx = np.flatnonzero(u["y_high"].to_numpy() == cls)
        fold[idx] = np.arange(len(idx)) % n_folds
    return u.assign(fold=fold)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the pipeline on the sample units.")
    ap.add_argument("--sample", default="data/sample")
    ap.add_argument("--work", default="outputs/sample")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    sample, work = Path(a.sample).resolve(), Path(a.work).resolve()
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    os.environ["CABACCESS_WORK"] = str(work)                           # read by cabaccess.paths at import

    import numpy as np
    import pandas as pd
    import torch

    from cabaccess.deferral.conformal import conformal_sets
    from cabaccess.evaluation.metrics import binary_metrics, proba_metrics
    from cabaccess.features import build
    from cabaccess.perception import cache
    from cabaccess.rules import raw_pass
    from cabaccess.training import cv

    t0 = time.time()
    prepare(sample, work)
    cache.DST.mkdir(parents=True, exist_ok=True)
    zones = {}
    for f in sorted(cache.SRC.glob("*.jsonl")):
        e = cache.convert(f)
        zones[e["zones"]["camera_id"]] = e["zones"]
    (cache.DST / "zones.json").write_text(json.dumps(zones, indent=1))
    raw_pass.run(workers=1)
    lab = labels(sample, a.folds)
    (work / "data" / "consolidated").mkdir(parents=True, exist_ok=True)
    lab.to_parquet(work / "data" / "consolidated" / "labels.parquet", index=False)
    splits = work / "data" / "splits"; splits.mkdir(parents=True, exist_ok=True)
    lab.assign(p1_fold=lab["fold"], pool="dev")[["uid", "block", "p1_fold", "pool", "camera", "y_high"]].to_parquet(splits / "assignments.parquet", index=False)
    (splits / "splits.json").write_text(json.dumps({"n_folds": a.folds, "folds": {str(k): lab.loc[lab["fold"] == k, "uid"].tolist() for k in range(a.folds)}}, indent=1))
    build.build(lab.drop(columns=["fold"]), workers=1)
    t_features = time.time() - t0

    # gradient boosting on 16 training units needs smaller leaves than the paper's defaults; the sample's settings are
    # passed the way searched settings are (results/tune/B3/fold<k>.json)
    for k in range(a.folds):
        d = cv.TUNE / "B3"; d.mkdir(parents=True, exist_ok=True)
        (d / f"fold{k}.json").write_text(json.dumps({"best_params": {"min_child_samples": 2, "num_leaves": 4}}))
    args = cv.build_parser().parse_args(["--models", "B5", "--epochs", str(a.epochs), "--cpu", "--tag", "sample"])
    args_b3 = cv.build_parser().parse_args(["--models", "B3", "--tuned", "--tag", "sample"])
    device = torch.device("cpu")
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    preds = []
    for k in range(a.folds):
        outer = lab[lab["fold"] == k]
        rest = lab[lab["fold"] != k]
        val_fold = (k + 1) % a.folds
        itr, iva = rest[rest["fold"] != val_fold], rest[rest["fold"] == val_fold]
        for m in ("B0", "B3", "B5"):
            out_dir = cv.RES / "cv" / "sample" / "P1" / m / f"seed{a.seed}" / f"fold{k}"
            if m == "B5":
                cv.Trainer(m, args, device).run_fold(itr, iva, outer, a.seed, out_dir, f"fold{k}")
            else:
                cv.run_baseline(m, itr, iva, outer, a.seed, out_dir, f"fold{k}", args_b3 if m == "B3" else args)
            preds.append(pd.read_parquet(out_dir / "pred.parquet").assign(model=m))
    P = pd.concat(preds, ignore_index=True)

    # split conformal deferral for the temporal model: each fold is calibrated on the other folds' out-of-fold scores
    tm = P[P["model"] == "B5"].copy(); tm["verdict"] = ""
    for k in sorted(tm["fold"].unique()):
        te, cal = tm["fold"] == k, tm["fold"] != k
        S = conformal_sets(tm.loc[cal, "p_high"].to_numpy(), tm.loc[cal, "y_high"].to_numpy(int), tm.loc[te, "p_high"].to_numpy(), alpha=0.10)
        tm.loc[te, "verdict"] = np.where(S.sum(1) == 1, np.where(S[:, 1], "high", "low"), "deferred")
    names = {"B0": "rule_engine", "B3": "gradient_boosting", "B5": "temporal_model"}
    wide = lab[["uid", "camera", "unit", "direction", "y_high"]].copy()
    for m, n in names.items():
        d = P[P["model"] == m].set_index("uid")
        wide[f"{n}_p_high"] = wide["uid"].map(d["p_high"]).round(4); wide[f"{n}_pred"] = wide["uid"].map(d["pred"]).astype(int)
    wide["temporal_model_conformal_verdict"] = wide["uid"].map(tm.set_index("uid")["verdict"])
    wide.to_csv(work / "per_unit.csv", index=False)
    summary = {"units": int(len(lab)), "high_risk_units": int(lab["y_high"].sum()), "folds": a.folds, "epochs": a.epochs,
               "seconds_features": round(t_features, 1), "seconds_total": round(time.time() - t0, 1),
               "note": "20 units: the values below show the outputs' form, not the method's accuracy", "systems": {}}
    for m, n in names.items():
        d = P[P["model"] == m]
        summary["systems"][n] = {**{k: round(float(v), 4) for k, v in proba_metrics(d["y_high"], d["p_high"]).items() if k in ("auprc", "auroc")},
                                 **{k: round(float(v), 4) for k, v in binary_metrics(d["y_high"], d["pred"]).items() if k in ("high_recall", "high_precision")}}
    summary["conformal_alpha_0.10"] = {"deferred": int((tm["verdict"] == "deferred").sum()), "single_label": int((tm["verdict"] != "deferred").sum())}
    (work / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
