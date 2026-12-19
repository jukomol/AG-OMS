"""Third amendment, input-coding diagnostics: for every training set (P1 folds, leave-one-camera-out splits, cross-tractor
directions) the per-channel training statistics under the original and the corrected input coding, and on the
scored set the largest |z|, its 99th percentile and the share of frames with |z| > 5. Statistics are fitted on the
inner training part, exactly as the runs do. Output: results/zscore_diagnostics/<split>.csv and
summary.json (channels whose scored-set max |z| exceeds 10 under the original coding).
Run: python -m cabaccess.analyses.input_scale"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from cabaccess.paths import RESULTS
from cabaccess.training.cv import fold_sets, load_units
from cabaccess.training.data import Standardiser, binary_channels, channel_index, frames

OUT = RESULTS / "zscore_diagnostics"


def coded(std: Standardiser, uids: list[str]) -> np.ndarray:
    fr = frames()
    return np.concatenate([std(fr[u][0], u)[fr[u][1]] for u in uids if fr[u][1].any()], 0)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    a, meta = load_units(); idx, keep = channel_index(())
    splits = [("P1", str(k)) for k in range(5)] + [("LOCO", c) for c in ("door_A", "door_B2", "mevo_A", "mevo_B")] + [("P2", "A"), ("P2", "B")]
    summary = {"preprocessing_versions": ["original", "d1"], "splits": {}}
    for proto, k in splits:
        itr, iva, ev, name = fold_sets(a, meta, proto, k)
        rows = {}
        for prep in ("original", "d1"):
            s = Standardiser(idx, prep=prep).fit(itr["uid"].tolist())
            Z = coded(s, ev["uid"].tolist()); names = s.kept(keep); absz = np.abs(Z)
            for j, c in enumerate(keep):
                r = rows.setdefault(c, {"channel": c, "binary": c in binary_channels()})
                if prep == "original":
                    r.update({"train_mean": float(s.mean[j]), "train_sd": float(s.std[j] - 1e-6)})
                if c in names:
                    jj = names.index(c)
                    r.update({f"{prep}_max_abs_z": float(absz[:, jj].max()), f"{prep}_p99_abs_z": float(np.percentile(absz[:, jj], 99)), f"{prep}_frac_abs_z_gt5": float((absz[:, jj] > 5).mean()), f"{prep}_dropped": False})
                else:
                    r.update({f"{prep}_max_abs_z": np.nan, f"{prep}_p99_abs_z": np.nan, f"{prep}_frac_abs_z_gt5": np.nan, f"{prep}_dropped": True})
        df = pd.DataFrame(rows.values()); df.insert(0, "split", name); df.to_csv(OUT / f"{name}.csv", index=False)
        big = df[df["original_max_abs_z"] > 10].sort_values("original_max_abs_z", ascending=False)
        summary["splits"][name] = {"n_train_units": int(len(itr)), "n_scored_units": int(len(ev)), "n_scored_frames": int(sum(frames()[u][1].sum() for u in ev["uid"])),
                                   "channels_original_max_abs_z_gt10": big[["channel", "binary", "train_mean", "train_sd", "original_max_abs_z", "original_frac_abs_z_gt5", "d1_max_abs_z", "d1_dropped"]].to_dict("records"),
                                   "d1_dropped": df.loc[df["d1_dropped"], "channel"].tolist(), "d1_max_abs_z_overall": float(df["d1_max_abs_z"].max())}
        print(f"{name}: {len(big)} channels with original max|z| > 10 ({', '.join(f'{r.channel} {r.original_max_abs_z:.3g}' for r in big.head(5).itertuples())}); corrected max |z| {df['d1_max_abs_z'].max():.1f}; dropped {summary['splits'][name]['d1_dropped']}", flush=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
