"""The perception model-selection studies (instance segmentation and pose)
collected into one results file for Supplementary Tables S-P1 and S-P2. Read-only: every value comes from the selection
studies' stored job files and tables (no candidate is re-trained or re-evaluated).
Session-held-out validation (5 folds grouped by recording session over the 283 development frames): fold 0 from the
learning-rate sweep at the selected multiplier, folds 1-4 from the cv jobs; mean and 95 % t-interval over folds. Test:
the 37-frame test folder (shares two sessions with the development frames), mean of the 5 fold models, as used by the
selection rule. Latency and size from each study's selection table (batch 1, laptop GPU, faster precision; top-down pose
models include the person detector). Writes additional/perception/selection.json under the results root.
Run: python -m cabaccess.analyses.perception_selection"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import scipy.stats as sps

from cabaccess.paths import RESULTS, WORK

OUT = RESULTS / "additional" / "perception" / "selection.json"
STUDIES = WORK / "models" / "perception_selection"          # stored job files and selection tables of the two studies
STEPS = {"segmentation": ("segmentation", "segmentation", ["mask_AP", "mask_AP50", "AP_stairs", "AP_left_railing", "AP_right_railing"]),
         "pose": ("pose", "pose", ["oks_AP", "oks_AP50", "PCK_wrists", "PCK_ankles"])}


def lr_tag(m: float) -> str:
    return f"{m:g}"


def tci(v: list[float]) -> dict:
    a = np.asarray(v, float); m = float(a.mean()); h = float(sps.t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a)))
    return {"mean": m, "lo": m - h, "hi": m + h, "folds": [float(x) for x in a]}


def main() -> None:
    out = {}
    for task, (d, tag, keys) in STEPS.items():
        sel = pd.read_csv(STUDIES / d / "tables" / f"selection_{tag}.csv")
        rows = []
        for _, r in sel.iterrows():
            lr = lr_tag(float(r["lr_mult"])); jobs = STUDIES / d / "jobs"
            files = [jobs / f"{r['model']}__sweep__f0__lr{lr}.json"] + [jobs / f"{r['model']}__cv__f{k}__lr{lr}.json" for k in range(1, 5)]
            val = [json.loads(f.read_text())["metrics"]["val"] for f in files]
            rec = {"model": r["model"], "lr_mult": float(r["lr_mult"]), "val": {k: tci([v[k] for v in val]) for k in keys},
                   "val_n_images": [int(v["n_images"]) for v in val],
                   "test_mean_of_fold_models": {"AP": float(r["test_AP_mean"]), "lo": float(r["test_AP_lo"]), "hi": float(r["test_AP_hi"])},
                   "e2e_ms": float(r["e2e_ms"]), "precision": r["precision"], "topdown": bool(r["topdown"]), "params_m": float(r["params_m"]),
                   "gflops": None if str(r["gflops"]) in ("–", "nan") else float(r["gflops"]), "in_best_CI": bool(r["in_best_CI"]), "selected": bool(r["selected"]),
                   "sources": [str(f.relative_to(STUDIES)) for f in files] + [f"{d}/tables/selection_{tag}.csv"]}
            table_val = float(r["val_AP_mean"])
            assert abs(rec["val"][keys[0]]["mean"] - table_val) < 5e-4, (r["model"], rec["val"][keys[0]]["mean"], table_val)   # job files reproduce the selection table
            rows.append(rec)
        out[task] = rows
    out["selection_rule"] = {"text": "among candidates whose mean test AP lies inside the best model's 95% CI, pick the fastest end-to-end; ties go to fewer parameters; segmentation + pose at most 70 ms",
                             "note": "the 37-image test folder was used by this rule although the plan reserved it",
                             "chosen": json.loads((STUDIES / "selection.json").read_text())}
    out["hardware"] = "NVIDIA RTX PRO 5000 Blackwell laptop GPU, 24 GB; batch 1, 50 warm-up + 500 timed runs (efficiency tables)"
    out["classes"] = "stairs, left railing, right railing (no door class)"
    OUT.write_text(json.dumps(out, indent=1))
    for task in STEPS:
        for r in out[task]:
            k = STEPS[task][2][0]
            print(task, r["model"], f"val {r['val'][k]['mean']:.3f} [{r['val'][k]['lo']:.3f}, {r['val'][k]['hi']:.3f}]", f"test {r['test_mean_of_fold_models']['AP']:.3f}", f"{r['e2e_ms']:.1f} ms", r["selected"])


if __name__ == "__main__":
    main()
