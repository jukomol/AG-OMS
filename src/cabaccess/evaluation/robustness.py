"""Robustness to perception noise (pre-specified in the analysis plan): keypoint jitter and joint dropout are injected
**before** feature derivation — the perception cache's keypoints are perturbed, the feature layer is rerun on
the development-pool units, and the saved cross-validation models are scored unchanged on the perturbed features of their own
held-out folds. Levels: jitter σ ∈ {0.01, 0.02, 0.05} box heights; dropout p ∈ {0.1, 0.3} (confidence set to 0, which
the feature layer treats as missing). Systems: B3 (saved booster) and B5 (saved weights); A-system variants with per-mount
statistics are not reconstructible from a single checkpoint and are excluded (stated in the report).
Outputs: data/derived/features_noise/<level>/, results/report/robustness.json, paper/tables/robustness.csv,
paper/figures/fig_robustness.png. Run: ``python -m cabaccess.evaluation.robustness [--tag main]``"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import cabaccess.features.build as build
from cabaccess.evaluation.metrics import cluster_bootstrap, proba_metrics
from cabaccess.models.baselines import SUMMARY_DROP
from cabaccess.models.encoders import build_encoder
from cabaccess.models.heads import RiskModel
from cabaccess.paths import DATA, RESULTS

RES = RESULTS
PAPER = RES / "paper_assets"
NOISE = DATA / "derived" / "features_noise"
LEVELS = {"clean": (0.0, 0.0), "jitter_0.01": (0.01, 0.0), "jitter_0.02": (0.02, 0.0), "jitter_0.05": (0.05, 0.0), "dropout_0.1": (0.0, 0.1), "dropout_0.3": (0.0, 0.3)}
SEED = 20261013
_ORIG_UNIT_ARRAYS = build.unit_arrays
_LEVEL = (0.0, 0.0)


def perturbed_unit_arrays(persons, assign, slots):
    kp, box, det, valid = _ORIG_UNIT_ARRAYS(persons, assign, slots)
    sigma, p = _LEVEL
    if (sigma > 0 or p > 0) and valid.any():
        rng = np.random.default_rng(SEED + int(slots[0]) * 7919 + len(slots))
        h = np.nan_to_num(box[:, 3] - box[:, 1], nan=1.0)[:, None]
        if sigma > 0:
            kp[:, :, 0] = kp[:, :, 0] + rng.normal(0, sigma, kp.shape[:2]) * h
            kp[:, :, 1] = kp[:, :, 1] + rng.normal(0, sigma, kp.shape[:2]) * h
        if p > 0:
            drop = rng.random(kp.shape[:2]) < p
            kp[:, :, 2] = np.where(drop, 0.0, kp[:, :, 2])
    return kp, box, det, valid


def _worker(args):
    level, sid, units = args
    global _LEVEL
    _LEVEL = level; build.unit_arrays = perturbed_unit_arrays
    return build.process_sequence(sid, units)


def rebuild(level_name: str, units: pd.DataFrame, workers: int) -> Path:
    out = NOISE / level_name
    if (out / "frames.npz").exists() and (out / "clip_summary.parquet").exists():
        return out
    out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    by_seq = {sid: g.to_dict("records") for sid, g in units.groupby("sequence_id")}
    arrays, summary = {}, []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
        for r in ex.map(_worker, [(LEVELS[level_name], sid, by_seq[sid]) for sid in sorted(by_seq, key=lambda s: -len(by_seq[s]))]):
            arrays.update(r["arrays"]); summary += r["summary"]
    np.savez_compressed(out / "frames.npz", **{f"{u}|X": X for u, (X, v, s) in arrays.items()}, **{f"{u}|valid": v for u, (X, v, s) in arrays.items()})
    pd.DataFrame(summary).to_parquet(out / "clip_summary.parquet", index=False)
    (out / "info.json").write_text(json.dumps({"level": level_name, "sigma_box_heights": LEVELS[level_name][0], "dropout_p": LEVELS[level_name][1], "units": len(arrays), "seconds": round(time.time() - t0, 1), "seed": SEED}, indent=1))
    print(f"[robustness] rebuilt {level_name}: {len(arrays)} units in {time.time() - t0:.0f} s", flush=True)
    return out


def score_b5(ck: dict, frames: dict, uids: list[str], dev: torch.device) -> np.ndarray:
    """Scores exactly as ``cabaccess.training.cv.Trainer.predict`` does (UnitDataset + collate, batches of 64 in the fold's unit
    order), because the encoders' outputs depend on the padding of co-batched units (checked: batch 1 vs 64 differs by
    up to 0.08 in probability); the clean level therefore reproduces the saved predictions to < 1e-3."""
    import cabaccess.training.data as data
    from cabaccess.training.data import Standardiser, UnitDataset, collate
    enc = build_encoder(ck["system"]["encoder"], len(ck["keep"]), ck["encoder_cfg"], causal=bool(ck.get("causal")))
    model = RiskModel(enc, pooling=ck["system"]["pooling"], aux=bool(ck["system"]["aux"])).to(dev); model.load_state_dict(ck["state_dict"]); model.eval()
    std = Standardiser(ck["idx"], prep=ck.get("prep", "original")); std.mean, std.std = ck["mean"], ck["std"]; std.colmask = ck.get("colmask")
    orig = data.frames; data.frames = lambda: frames                                              # the perturbed features stand in for frames.npz
    try:
        lab = pd.DataFrame({"uid": uids, "y_high": 0.0, "y3": -1})
        ds = UnitDataset(uids, lab, std, ck["keep"], 600)
        dl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False, collate_fn=collate, num_workers=0)
        out = {}
        with torch.no_grad():
            for b in dl:
                p = torch.sigmoid(model(b["x"].to(dev), b["pad"].to(dev))["logit"] / float(ck["temperature"])).cpu().numpy()
                for i, u in enumerate(b["uid"]):
                    out[u] = float(p[i])
    finally:
        data.frames = orig
    return np.array([out[u] for u in uids])


def score_b3(model_file: Path, T: float, summary: pd.DataFrame, uids: list[str]) -> np.ndarray:
    import lightgbm as lgb
    cs = summary.set_index("uid")
    cols = [c for c in cs.columns if c not in SUMMARY_DROP and cs[c].dtype.kind in "fib"]
    X = cs.reindex(uids)[cols].astype(float); X["masks_reliable"] = cs.reindex(uids)["masks_reliable"].astype(float)
    booster = lgb.Booster(model_file=str(model_file))
    z = np.clip(booster.predict(np.nan_to_num(X.to_numpy(float)), num_iteration=booster.best_iteration or None), 1e-6, 1 - 1e-6)
    return 1 / (1 + np.exp(-np.log(z / (1 - z)) / T))


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="main"); ap.add_argument("--systems", nargs="+", default=["B3", "B5"]); ap.add_argument("--folds", nargs="+", default=["0", "1", "2", "3", "4"])
    ap.add_argument("--levels", nargs="+", default=list(LEVELS)); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--cpu", action="store_true"); ap.add_argument("--B", type=int, default=1000)
    a = ap.parse_args()
    dev = torch.device("cpu") if a.cpu else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assign = pd.read_parquet(DATA / "splits" / "assignments.parquet")
    units = assign[assign["pool"] == "dev"].copy()
    ep = pd.read_parquet(DATA / "consolidated" / "episode_tracks.parquet")[["episode_id", "track_ids"]]
    units = units.merge(ep.rename(columns={"episode_id": "native_id"}), on="native_id", how="left")
    blocks = assign.set_index("uid")["block"]
    rows, J = [], {"tag": a.tag, "levels": {k: LEVELS[k] for k in a.levels}, "systems": {}}
    for level in a.levels:
        out = rebuild(level, units, a.workers)
        z = np.load(out / "frames.npz"); frames = {k.split("|")[0]: (z[k], z[k.replace("|X", "|valid")]) for k in z.files if k.endswith("|X")}
        summ = pd.read_parquet(out / "clip_summary.parquet")
        for sysname in a.systems:
            parts = []
            for k in a.folds:
                d = RES / "cv" / a.tag / "P1" / sysname / "seed0" / f"fold{k}"
                if not (d / "pred.parquet").exists():
                    continue
                pe = pd.read_parquet(d / "pred.parquet"); uids = pe["uid"].tolist()
                if sysname == "B3":
                    info = json.loads((d / "info.json").read_text())
                    if not (d / "model.txt").exists():
                        continue
                    p = score_b3(d / "model.txt", float(info.get("temperature", 1.0)), summ, uids)
                else:
                    ck = torch.load(d / "model.pt", map_location=dev, weights_only=False)
                    if ck.get("stability") or ck.get("extra"):
                        continue
                    info = json.loads((d / "info.json").read_text())
                    if "encoder_cfg" in info:                                                   # tuned width/depth (older checkpoints stored the default config)
                        ck["encoder_cfg"] = info["encoder_cfg"]; ck["system"] = {**ck["system"], "encoder": info.get("encoder", ck["system"]["encoder"])}
                    p = score_b5(ck, frames, uids, dev)
                parts.append(pd.DataFrame({"uid": uids, "y_high": pe["y_high"].to_numpy(float), "p_high": p, "p_saved": pe["p_high"].to_numpy(float), "fold": k, "block": blocks.reindex(uids).to_numpy()}))
            if not parts:
                continue
            df = pd.concat(parts, ignore_index=True)
            pm = proba_metrics(df["y_high"], df["p_high"]); ci = cluster_bootstrap(lambda d: proba_metrics(d["y_high"], d["p_high"])["auprc"], df, "block", B=a.B)
            per_fold = df.groupby("fold").apply(lambda g: proba_metrics(g["y_high"], g["p_high"])["auprc"], include_groups=False)
            rec = {"system": sysname, "level": level, "auprc": pm["auprc"], "lo": ci["lo"], "hi": ci["hi"], "auroc": pm["auroc"], "per_fold": per_fold.round(3).to_dict(), "max_abs_dp_vs_saved": float(np.abs(df["p_high"] - df["p_saved"]).max()), "n": int(len(df))}
            J["systems"].setdefault(sysname, {})[level] = rec; rows.append(rec)
            print(f"[robustness] {sysname} {level}: AUPRC {pm['auprc']:.3f} [{ci['lo']:.3f}, {ci['hi']:.3f}] (clean check max|Δp| {rec['max_abs_dp_vs_saved']:.3f})", flush=True)
    t = pd.DataFrame(rows); (PAPER / "tables").mkdir(parents=True, exist_ok=True); t.to_csv(PAPER / "tables" / "robustness.csv", index=False)
    (RES / "report").mkdir(parents=True, exist_ok=True); (RES / "report" / "robustness.json").write_text(json.dumps(J, indent=1, default=float))
    if len(t):
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 3.4))
        for s, g in t.groupby("system"):
            g = g.set_index("level").reindex([l for l in a.levels if l in set(g["level"])])
            ax.errorbar(range(len(g)), g["auprc"], yerr=[g["auprc"] - g["lo"], g["hi"] - g["auprc"]], marker="o", capsize=3, label=s)
        ax.set_xticks(range(len(a.levels))); ax.set_xticklabels(a.levels, rotation=20, fontsize=8); ax.set_ylabel("AUPRC (pooled OOF, seed 0)"); ax.grid(alpha=0.3); ax.legend()
        ax.set_title("Keypoint noise injected before feature derivation (A4)")
        (PAPER / "figures").mkdir(parents=True, exist_ok=True); fig.savefig(PAPER / "figures" / "fig_robustness.png", dpi=200, bbox_inches="tight"); fig.savefig(PAPER / "figures" / "fig_robustness.pdf", bbox_inches="tight")
    print(t.to_string(index=False) if len(t) else "no systems scored")


if __name__ == "__main__":
    main()
