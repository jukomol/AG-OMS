"""Frozen, group-aware splits for the consolidated units.

Grouping keys (all recorded per unit): per-camera session, cross-camera session cluster (sessions whose recordings
overlap in time), tractor (A / B from the mount name), 10 s cross-camera time block (a new block after ≥ 10 s without
any labelled unit on any camera; overlap groups and both camera views of an event never split), operator group
(appearance clustering of the last development stage, where one of its episodes contains the unit), and membership of the
fixed test set's held-out blocks (by time containment of its five test blocks).

Protocols:
  P1  development cross-validation: StratifiedGroupKFold(5) over blocks on the development pool = core units outside
      the fixed test set's blocks; an inner StratifiedGroupKFold(4) over blocks inside each training part gives the inner
      validation blocks (tuning, early stopping, calibration, threshold).
  P2  cross-tractor hold-out: tractor A core units vs tractor B core units, each direction scored once; nested
      selection inside the training tractor (inner blocks).
  P3  the fixed test set, reused: its 63 labelled test episodes with their binary labels, scored once; the
      training units for it are the P1 development pool (declared: shares sessions and operators with the test blocks).
Outputs: ``data/splits/assignments.parquet``, ``splits.json`` (seeds, blocks, inner validation blocks, counts, flags),
``p1_folds.csv``. Run: ``python -m cabaccess.evaluation.splits`` (refuses to overwrite a frozen split without --force).
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedGroupKFold

from cabaccess.paths import CONFIGS, DATA

EARLIER = DATA / "earlier_stage"          # splits and episodes of the last development stage (fixed test set)
OUT = DATA / "splits"
CFG = yaml.safe_load((CONFIGS / "splits.yaml").read_text())


def time_blocks(df: pd.DataFrame, gap_s: float) -> pd.Series:
    """Cross-camera blocks over overlap groups (never split), ordered by absolute time."""
    og = df.groupby("overlap_group").agg(t0=("t_abs_start", "min"), t1=("t_abs_end", "max")).sort_values("t0")
    block, cur_end, bid = {}, -np.inf, -1
    for g, r in og.iterrows():
        if r.t0 - cur_end >= gap_s:
            bid += 1
        cur_end = max(cur_end, r.t1)
        block[g] = f"b{bid:03d}"
    return df["overlap_group"].map(block)


def inner_validation_blocks(trn: pd.DataFrame, seed: int, frac: float = 0.2, max_block_share: float = 0.12, min_high_frac: float = 0.12) -> list[str]:
    """Inner validation = a random set of the smaller blocks of a training part: blocks are added (smallest-share
    eligible blocks, shuffled) until they hold ≥ ``frac`` of the units, then, if needed, blocks with High units until
    ≥ ``min_high_frac`` of the High units; blocks holding more than ``max_block_share`` of the training units stay in
    inner training (the two continuous bouts would otherwise be the whole validation set)."""
    rng = np.random.default_rng(seed)
    bt = trn.groupby("block").agg(n=("uid", "size"), high=("y_high", lambda s: int((s == 1).sum())))
    eligible = bt[bt["n"] <= max_block_share * len(trn)]
    order = eligible.index.to_numpy()
    rng.shuffle(order)
    n_target, h_target = frac * len(trn), min_high_frac * int((trn["y_high"] == 1).sum())
    chosen, n, h = [], 0, 0
    for b in order:
        if n >= n_target:
            break
        chosen.append(b); n += int(bt.loc[b, "n"]); h += int(bt.loc[b, "high"])
    for b in order:
        if h >= h_target:
            break
        if b not in chosen and bt.loc[b, "high"] > 0:
            chosen.append(b); n += int(bt.loc[b, "n"]); h += int(bt.loc[b, "high"])
    return sorted(chosen)


def v4_test_spans() -> list[tuple[float, float, str]]:
    a = pd.read_parquet(EARLIER / "assignments.parquet")
    e = pd.read_parquet(EARLIER / "episodes.parquet")[["episode_id", "t_abs_start", "t_abs_end"]]
    t = a[a["split"] == "test"].merge(e, on="episode_id")
    return [(float(g["t_abs_start"].min()), float(g["t_abs_end"].max()), b) for b, g in t.groupby("block")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "splits.json").exists() and json.loads((OUT / "splits.json").read_text()).get("frozen") and not args.force:
        raise SystemExit("splits are frozen; pass --force and record the reason to re-cut")
    rng_seed = int(CFG["seed"])
    lab = pd.read_parquet(DATA / "consolidated" / "labels.parquet")
    df = lab[lab["unit"].isin(["clip", "episode"])].copy()
    df["block"] = time_blocks(df, float(CFG["block_gap_s"]))
    # Fixed-test-set membership by time containment of the five test blocks (margin configurable)
    spans = v4_test_spans()
    m = float(CFG["v4_test_margin_s"])
    inside, straddle, tb = [], [], []
    for r in df.itertuples():
        hit = [b for (t0, t1, b) in spans if r.t_abs_start >= t0 - m and r.t_abs_end <= t1 + m]
        touch = [b for (t0, t1, b) in spans if r.t_abs_end >= t0 - m and r.t_abs_start <= t1 + m]
        inside.append(bool(hit)); straddle.append(bool(touch) and not bool(hit)); tb.append(hit[0] if hit else (touch[0] if touch else None))
    df["v4_test_unit"], df["v4_test_straddler"], df["v4_test_block"] = inside, straddle, tb
    v4a = pd.read_parquet(EARLIER / "assignments.parquet").set_index("episode_id")
    df["v4_test_episode"] = (df["unit"] == "episode") & df["native_id"].map(v4a["split"]).eq("test")
    df["v4_y_high"] = df["native_id"].map(v4a["y_high"]).fillna(-1).astype(int)
    core = df["in_core"]
    df["pool"] = np.select([core & df["v4_test_unit"], core & df["v4_test_straddler"], core], ["v4test", "straddler", "dev"], "noncore")
    # ---- P1 folds on the development pool ------------------------------------------------------------------------
    dev = df[df["pool"] == "dev"].copy()
    sgkf = StratifiedGroupKFold(n_splits=int(CFG["n_folds"]), shuffle=True, random_state=rng_seed)
    fold = pd.Series(-1, index=dev.index)
    for k, (_, va) in enumerate(sgkf.split(dev, dev["y_high"], groups=dev["block"])):
        fold.iloc[va] = k
    dev["p1_fold"] = fold.to_numpy()
    inner = {}
    for k in range(int(CFG["n_folds"])):
        trn = dev[dev["p1_fold"] != k]
        inner[str(k)] = inner_validation_blocks(trn, rng_seed + k)
    df["p1_fold"] = -1
    df.loc[dev.index, "p1_fold"] = dev["p1_fold"]
    # ---- P2 cross-tractor (all core units) + inner blocks inside each training tractor -------------------------------
    df["p2_test_tractor"] = np.where(core, df["tractor"], None)
    inner_p2 = {}
    for tr in ("A", "B"):
        trn = df[core & (df["tractor"] == tr)]
        inner_p2[f"train_{tr}"] = inner_validation_blocks(trn, rng_seed)
    # ---- assertions --------------------------------------------------------------------------------------------------
    assert (df.groupby("overlap_group")["block"].nunique() == 1).all()
    ev = df[df["event_id"].notna()]
    assert (ev.groupby("event_id")["block"].nunique() == 1).all(), "an event spans two blocks"
    d = df[df["p1_fold"] >= 0]
    assert (d.groupby("block")["p1_fold"].nunique() == 1).all(), "a block appears in two P1 folds"
    for k, blocks in inner.items():
        assert not set(blocks) & set(d[d["p1_fold"] == int(k)]["block"]), "inner validation block inside its outer fold"
        assert blocks and set(blocks) <= set(d[d["p1_fold"] != int(k)]["block"])
    assert not set(d["uid"]) & set(df[df["pool"] == "v4test"]["uid"])
    # ---- counts ------------------------------------------------------------------------------------------------------
    def cnt(g: pd.DataFrame) -> dict:
        return {"units": int(len(g)), "clips": int((g["unit"] == "clip").sum()), "episodes": int((g["unit"] == "episode").sum()), "High": int((g["y_high"] == 1).sum()), "Low": int((g["y_high"] == 0).sum()),
                "blocks": int(g["block"].nunique()), "sessions": int(g["session"].nunique()), "cameras": g["camera"].value_counts().to_dict(), "operators": g["operator_group"].value_counts().to_dict()}
    counts = {"core": cnt(df[core]), "dev_pool": cnt(df[df["pool"] == "dev"]), "v4_test_units": cnt(df[df["pool"] == "v4test"]), "straddlers_excluded": cnt(df[df["pool"] == "straddler"]),
              "v4_test_episodes_labelled": int((df["v4_test_episode"] & (df["v4_y_high"] >= 0)).sum()), "v4_test_episodes_High": int((df["v4_test_episode"] & (df["v4_y_high"] == 1)).sum()),
              **{f"P1_fold{k}": cnt(d[d["p1_fold"] == k]) for k in range(int(CFG["n_folds"]))},
              **{f"P2_test_{tr}": cnt(df[core & (df["tractor"] == tr)]) for tr in ("A", "B")}}
    unstable = [k for k in counts if k.startswith("P1_fold") and counts[k]["High"] < int(CFG["min_high_per_fold"])]
    meta = {"created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "seed": rng_seed, "config": CFG, "frozen": True, "n_blocks": int(df[core]["block"].nunique()),
            "inner_validation_blocks_P1": inner, "inner_validation_blocks_P2": inner_p2, "v4_test_spans": [{"block": b, "t0": t0, "t1": t1} for (t0, t1, b) in spans],
            "inner_validation_counts_P1": {k: {"units": int(d[d["block"].isin(v)].shape[0]), "High": int((d[d["block"].isin(v)]["y_high"] == 1).sum()), "blocks": len(v)} for k, v in inner.items()},
            "counts": counts, "unstable_folds": unstable, "sessions_shared_between_v4test_and_dev": sorted(set(df[df["pool"] == "v4test"]["session"]) & set(df[df["pool"] == "dev"]["session"])),
            "operators_shared_between_v4test_and_dev": sorted(set(df[df["pool"] == "v4test"]["operator_group"]) & set(df[df["pool"] == "dev"]["operator_group"]) - {"unknown"}),
            "note": "P1 folds and inner blocks are frozen before any model is fitted; P2 and P3 are scored once, at the end."}
    keep = ["uid", "unit", "in_core", "source_version", "native_id", "sequence_id", "session", "session_cluster", "camera", "tractor", "block", "overlap_group", "event_id", "operator_group", "direction",
            "label3", "label2", "y_high", "pool", "p1_fold", "p2_test_tractor", "v4_test_unit", "v4_test_straddler", "v4_test_block", "v4_test_episode", "v4_y_high", "t_abs_start", "t_abs_end", "start_slot", "end_slot"]
    df[keep].to_parquet(OUT / "assignments.parquet", index=False)
    (OUT / "splits.json").write_text(json.dumps(meta, indent=1, default=str))
    d[["uid", "block", "p1_fold", "y_high"]].to_csv(OUT / "p1_folds.csv", index=False)
    print(json.dumps({k: v for k, v in meta.items() if k not in ("inner_validation_blocks_P1", "inner_validation_blocks_P2", "config", "v4_test_spans")}, indent=1, default=str))


if __name__ == "__main__":
    main()
