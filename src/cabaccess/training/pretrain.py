"""B6: masked-channel self-supervised pretraining of the B5 encoder on unlabelled footage.
Pool = pseudo-unit windows over the whole perception cache (``cabaccess.features.build --pseudo``) + the labelled units'
frames with labels unused, minus everything inside the held-out P1 fold's time blocks and the fixed test set's blocks (± 10 s).
Objective: 30 % of frames and 20 % of channel groups are zeroed; a linear head on the encoder output reconstructs the
standardised values at the masked positions (MSE). The encoder architecture follows the fold's tuned B5 family so the
weights load into the fine-tuning run. Output: results/pretrain/<family>/fold<k>/encoder.pt.
Run: ``python -m cabaccess.training.pretrain --folds 0 1 2 3 4``"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from cabaccess.models.encoders import build_encoder
from cabaccess.paths import DATA, RESULTS
from cabaccess.training.cv import CFG, RES, load_units
from cabaccess.training.data import Standardiser, channel_index, channels, frames

FEAT = DATA / "derived" / "features"
MARGIN_S = 10.0


TRACTOR_OF = {"door_A": "A", "mevo_A": "A", "door_B1": "B", "door_B2": "B", "mevo_B": "B"}


def pretraining_pool(fold: str, tractor: str | None = None) -> tuple[list[str], dict, dict]:
    """uids of the pool: for a P1 fold, the labelled units of the training folds + pseudo windows outside the held-out
    and fixed-test-set block spans; for a P2 training tractor (``tractor`` = A | B, fold ignored), the labelled core units and
    pseudo windows of that tractor's cameras only (no unlabelled footage of the held-out tractor). Returns the uids,
    the arrays {uid: (X, valid)} and the exclusion record."""
    a, meta = load_units()
    pu = pd.read_parquet(FEAT / "pseudo_units.parquet")
    z = np.load(FEAT / "pseudo_frames.npz")
    if tractor:
        lab_ok = a[a["in_core"] & (a["tractor"] == tractor)]["uid"].tolist()
        keep = pu[pu["camera"].map(TRACTOR_OF) == tractor]
        spans = []
    else:
        held = a[(a["p1_fold"].astype(str) == str(fold)) | (a["pool"].isin(["v4test", "straddler"]))]
        spans = [(float(g["t_abs_start"].min()) - MARGIN_S, float(g["t_abs_end"].max()) + MARGIN_S) for _, g in held.groupby("block")]
        lab_ok = a[(a["pool"] == "dev") & (a["p1_fold"].astype(str) != str(fold))]["uid"].tolist()
        keep = pu[[not any(r.t_abs_end >= s0 and r.t_abs_start <= s1 for s0, s1 in spans) for r in pu.itertuples()]]
    arrays = {u: frames()[u] for u in lab_ok}
    for r in keep.itertuples():
        arrays[r.uid] = (z[f"{r.uid}|X"], z[f"{r.uid}|valid"])
    rec = {"fold": fold, "tractor": tractor, "n_labelled_units": len(lab_ok), "n_pseudo_windows": int(len(keep)), "n_pseudo_excluded": int(len(pu) - len(keep)), "held_out_spans": len(spans)}
    return lab_ok + keep["uid"].tolist(), arrays, rec


class Windows(torch.utils.data.Dataset):
    def __init__(self, uids, arrays, std: Standardiser, max_len: int = 128):
        self.uids, self.arrays, self.std, self.max_len = uids, arrays, std, max_len

    def __len__(self):
        return len(self.uids)

    def __getitem__(self, i):
        u = self.uids[i]; X, v = self.arrays[u]
        x = self.std(X, u).astype(np.float32); x[~v] = 0.0
        if len(x) > self.max_len:
            s = np.random.randint(0, len(x) - self.max_len + 1); x, v = x[s:s + self.max_len], v[s:s + self.max_len]
        return torch.from_numpy(x), torch.from_numpy(v.astype(bool))


def collate(batch):
    xs, vs = zip(*batch); T = max(len(x) for x in xs); B, D = len(xs), xs[0].shape[1]
    X = torch.zeros(B, T, D); V = torch.zeros(B, T, dtype=torch.bool)
    for i, (x, v) in enumerate(zip(xs, vs)):
        X[i, : len(x)] = x; V[i, : len(v)] = v
    return X, V


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", default=["0", "1", "2", "3", "4"])
    ap.add_argument("--family", default="chosen", help="tcn | gru | transformer | chosen (results/tune/choice.json)")
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--batch", type=int, default=64); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--mask-frames", type=float, default=0.3); ap.add_argument("--mask-groups", type=float, default=0.2)
    ap.add_argument("--cpu", action="store_true"); ap.add_argument("--skip-done", action="store_true"); ap.add_argument("--max-windows", type=int, default=None)
    ap.add_argument("--tractor", default=None, help="P2 pretraining: A or B (pool restricted to that tractor's cameras; output results/pretrain/<family>/p2_train<X>/)")
    ap.add_argument("--prep", default="d1", choices=["original", "d1"], help="input coding (third amendment); 'original' reproduces the encoders of the original analysis")
    a = ap.parse_args()
    global OUT
    OUT = RES if a.prep == "original" else RESULTS
    dev = torch.device("cpu") if a.cpu else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups = channels()["groups"]; idx, keep = channel_index(())
    gidx = [[keep.index(c) for c in cols if c in keep] for cols in groups.values()]
    for k in (["0"] if a.tractor else a.folds):                                                 # P2: one run per tractor, fold-0 tuned choices
        fam = a.family
        hp = {}
        if fam == "chosen":
            fam = json.loads((RES / "tune" / "choice.json").read_text())[str(k)]["family"]
        tf = RESULTS / "tune" / {"tcn": "B5_tcn", "gru": "B5_gru", "transformer": "B5_tr"}[fam] / f"fold{k}.json"     # tuning directory 'B5_tr', not 'B5_transformer'
        if a.prep != "original" and not tf.exists():
            raise FileNotFoundError(f"no searched configuration for {fam} fold {k}: {tf}")
        if tf.exists():
            hp = json.loads(tf.read_text())["best_params"]
        out = OUT / "pretrain" / fam / (f"p2_train{a.tractor}" if a.tractor else f"fold{k}") / "encoder.pt"
        if a.skip_done and out.exists():
            continue
        t0 = time.time(); torch.manual_seed(0); np.random.seed(0)
        uids, arrays, rec = pretraining_pool(k, tractor=a.tractor)
        if a.max_windows:
            uids = uids[: a.max_windows]
        std = Standardiser(idx, prep=a.prep)
        fr = frames(); rows = np.concatenate([arrays[u][0][arrays[u][1]][:, idx] for u in uids if arrays[u][1].any()], 0); std._set_stats(rows)
        if std.colmask is not None and not std.colmask.all():                                     # the corrected coding dropped a constant continuous channel: not supported here
            raise RuntimeError(f"pretraining pool has constant continuous channels {std.dropped}; the encoder input width would differ from fine-tuning")
        dl = torch.utils.data.DataLoader(Windows(uids, arrays, std), batch_size=a.batch, shuffle=True, collate_fn=collate, num_workers=2, drop_last=True)
        cfg = dict(CFG["encoders"][fam])
        for key in ("d_model", "dropout"):
            if key in hp:
                cfg[key] = hp[key]
        if "depth" in hp:
            cfg["n_blocks" if "n_blocks" in cfg else "n_layers"] = int(hp["depth"])
        enc = build_encoder(fam, len(keep), cfg).to(dev); head = nn.Linear(enc.d_model, len(keep)).to(dev)
        opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=a.lr, weight_decay=0.05)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
        hist = []
        for ep in range(a.epochs):
            enc.train(); tl, nb = 0.0, 0
            for X, V in dl:
                X, V = X.to(dev), V.to(dev); pad = ~V
                mf = (torch.rand(X.shape[:2], device=dev) < a.mask_frames) & V                        # masked frames
                mc = torch.zeros(X.shape[2], dtype=torch.bool, device=dev)
                for gi in gidx:
                    if np.random.rand() < a.mask_groups:
                        mc[gi] = True
                m = mf.unsqueeze(-1) | (mc.view(1, 1, -1) & V.unsqueeze(-1))                           # [B, T, D] positions to reconstruct
                xin = X.masked_fill(m, 0.0)
                h = enc(xin, pad); pred = head(h)
                loss = F.mse_loss(pred[m], X[m]) if m.any() else pred.sum() * 0
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0); opt.step()
                tl += loss.item(); nb += 1
            sched.step(); hist.append({"epoch": ep, "loss": tl / max(nb, 1)})
            print(f"[pretrain] {fam} fold{k} epoch {ep}: masked MSE {tl / max(nb, 1):.4f}", flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"encoder": enc.state_dict(), "family": fam, "encoder_cfg": cfg, "fold": k, "keep": keep, "mean": std.mean, "std": std.std, "prep": a.prep, "pool": rec, "history": hist, "args": vars(a),
                    "seconds": round(time.time() - t0, 1), "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, out)
        (out.parent / "info.json").write_text(json.dumps({"family": fam, "encoder_cfg": cfg, "fold": k, "pool": rec, "history": hist, "seconds": round(time.time() - t0, 1)}, indent=1))
        print(f"[pretrain] wrote {out} ({rec}, {round(time.time() - t0, 1)} s)", flush=True)


if __name__ == "__main__":
    main()
