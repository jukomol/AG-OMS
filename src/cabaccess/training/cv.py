"""Nested, group-aware training and evaluation of every learned system.

Protocols (``data/splits/``): P1 development CV (outer fold k = ``p1_fold``; inner validation = the fold's inner blocks),
P2 cross-tractor (train one tractor, evaluate the other; inner blocks inside the training tractor), P3 the fixed
test set (train on the development pool with fold 0's inner blocks). Per outer fold and seed: standardise on the
inner training part, train with early stopping on inner-validation AUPRC, temperature-scale on the inner validation,
freeze the decision threshold for the High-recall target, then score the outer units once.

Systems: ``configs/train.yaml: systems`` (neural: encoder family, pooling, auxiliary heads, dropped channel groups),
plus ``B0`` (rule engine, no fitting) and ``B3`` (LightGBM on clip summaries). Exploratory switches: ``--soft-medium q``
(former MEDIUM units get target q), ``--rule-loss w`` (High verdicts must be covered by rule evidence somewhere in
the unit), ``--observe r`` (precursor: only the first fraction r of every unit is visible at evaluation; training
truncates randomly), ``--eval-noise s1,s2`` (keypoint jitter in torso units at evaluation only).

Outputs: ``results/cv/<tag>/<model>/seed<s>/fold<k>/{pred.parquet, attn.npz, info.json}``; ``results/runs/*.json``.
Run: ``python -m cabaccess.training.cv --protocol P1 --models B4_tcn B5_tcn --seeds 0 --folds 0 1 2 3 4``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler

from cabaccess.evaluation.metrics import binary_metrics, choose_threshold, proba_metrics
from cabaccess.models.baselines import LGBMBaseline, b0_scores, keypoint_summary_matrix, summary_matrix
from cabaccess.models.encoders import build_encoder
from cabaccess.models.heads import RiskModel
from cabaccess.paths import CONFIGS, DATA, RESULTS
from cabaccess.training.data import Standardiser, UnitDataset, channel_index, channels, collate, frames

SPL = DATA / "splits"
RES = RESULTS
CFG = yaml.safe_load((CONFIGS / "train.yaml").read_text())
CODE3 = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
TUNE = RESULTS / "tune"                     # searched hyper-parameters (read only; the corrected runs use no new search)
FAMILY_KEY = {"tcn": "B5_tcn", "gru": "B5_gru", "transformer": "B5_tr"}     # family -> tuning directory


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()[:16]


def data_version() -> dict:
    return {"labels": sha(DATA / "consolidated" / "labels.parquet"), "frames": sha(DATA / "derived" / "features" / "frames.npz"), "splits": sha(SPL / "splits.json")}


def load_units() -> tuple[pd.DataFrame, dict]:
    a = pd.read_parquet(SPL / "assignments.parquet")
    a["y3"] = a["label3"].map(CODE3).fillna(-1).astype(int)
    meta = json.loads((SPL / "splits.json").read_text())
    return a, meta


def fold_sets(a: pd.DataFrame, meta: dict, protocol: str, k) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """(inner_train, inner_val, outer_eval, fold_name)."""
    core = a[a["in_core"]]
    if protocol == "P1":
        dev = core[core["pool"] == "dev"]
        trn, ev = dev[dev["p1_fold"] != int(k)], dev[dev["p1_fold"] == int(k)]
        inner = set(meta["inner_validation_blocks_P1"][str(k)])
        return trn[~trn["block"].isin(inner)], trn[trn["block"].isin(inner)], ev, f"fold{k}"
    if protocol == "P2":
        tr_tractor = "A" if k in ("A", "AtoB") else "B"
        trn, ev = core[core["tractor"] == tr_tractor], core[core["tractor"] != tr_tractor]
        inner = set(meta["inner_validation_blocks_P2"][f"train_{tr_tractor}"])
        return trn[~trn["block"].isin(inner)], trn[trn["block"].isin(inner)], ev, f"train{tr_tractor}"
    if protocol == "LOCO":
        trn, ev = core[core["camera"] != k], core[core["camera"] == k]
        from cabaccess.evaluation.splits import inner_validation_blocks
        inner = set(inner_validation_blocks(trn, 20261013))
        return trn[~trn["block"].isin(inner)], trn[trn["block"].isin(inner)], ev, f"holdout_{k}"
    if protocol == "P3":
        dev = core[core["pool"] == "dev"]
        inner = set(meta["inner_validation_blocks_P1"]["0"])
        ev = a[a["v4_test_episode"] & (a["v4_y_high"] >= 0)].copy()
        ev["y_high"] = ev["v4_y_high"]
        return dev[~dev["block"].isin(inner)], dev[dev["block"].isin(inner)], ev, "v4test"
    raise KeyError(protocol)


def deployable_camera_stats(std, outer: pd.DataFrame, minutes) -> dict:
    """Third amendment, deployable normalization: per-camera statistics for each scored camera from unlabelled footage only - the cached pseudo
    windows of that camera that lie at least 10 s from every labelled unit - taking windows in time order until the
    requested amount of footage (minutes, or 'all') is reached. Labels are never used."""
    feat = DATA / "derived" / "features"
    pu = pd.read_parquet(feat / "pseudo_units.parquet"); z = np.load(feat / "pseudo_frames.npz")
    lab = pd.read_parquet(DATA / "consolidated" / "labels.parquet"); core = lab[lab["in_core"]]
    info = {}
    for cam in sorted(outer["camera"].unique()):
        L = core[core["camera"] == cam]; s0, s1 = L["t_abs_start"].to_numpy() - 10.0, L["t_abs_end"].to_numpy() + 10.0
        g = pu[pu["camera"] == cam].sort_values("t_abs_start")
        g = g[[not ((r.t_abs_end >= s0) & (r.t_abs_start <= s1)).any() for r in g.itertuples()]]
        rows, secs = [], set()
        for r in g.itertuples():
            if minutes != "all" and len(secs) / 600.0 >= float(minutes):
                break
            X, v = z[f"{r.uid}|X"], z[f"{r.uid}|valid"]
            if v.any():
                rows.append(std.raw(X)[v]); secs.update(range(int(r.t_abs_start * 10), int(r.t_abs_end * 10)))
        if not rows:
            raise RuntimeError(f"A8: no unlabelled footage at least 10 s from labelled units on {cam}")
        std.per_camera[cam] = std._cam_stats(np.concatenate(rows, 0))
        info[cam] = {"requested_minutes": minutes, "used_minutes": round(len(secs) / 600.0, 3), "windows": len(rows), "frames": int(sum(len(x) for x in rows)),
                     "reached_request": minutes == "all" or len(secs) / 600.0 >= float(minutes)}
    return info


def split_calibration(trn: pd.DataFrame, training_part: pd.DataFrame, frac: float = 0.15, min_high: int = 30, seed: int = 20261013):
    """Third amendment: carve dedicated conformal calibration blocks out of the inner-training blocks. Blocks are drawn
    in a fixed random order, skipping any block larger than 20 % of the training part, until the calibration set holds at
    least ``frac`` of the training part's units and ``min_high`` high-risk units. Returns (training, calibration, info);
    calibration is None when the target cannot be reached (the caller then falls back to inner validation)."""
    rng = np.random.default_rng(seed)
    sizes = trn.groupby("block").agg(n=("uid", "size"), high=("y_high", "sum"))
    order = list(sizes.index); rng.shuffle(order)
    total = len(training_part); chosen, n, h = [], 0, 0
    for b in order:
        if sizes.at[b, "n"] > 0.2 * total:
            continue
        chosen.append(b); n += int(sizes.at[b, "n"]); h += int(sizes.at[b, "high"])
        if n >= frac * total and h >= min_high:
            break
    info = {"target_fraction": frac, "min_high": min_high, "n_blocks": len(chosen), "n_units": n, "n_high": h, "blocks": chosen}
    if n < frac * total or h < min_high:
        info["used"] = "inner_validation_fallback"; info["reason"] = f"only {n} units / {h} high-risk reachable in eligible blocks"
        return trn, None, info
    info["used"] = "dedicated_calibration_blocks"
    return trn[~trn["block"].isin(chosen)], trn[trn["block"].isin(chosen)], info


def rule_evidence(uids: list[str]) -> dict[str, float]:
    """Max over valid frames of rule evidence (facing out, below three contacts on the steps, airborne) from the raw channels."""
    ch = channels()["channels"]; i_fo, i_cu, i_os, i_air = ch.index("facing_out"), ch.index("contact_upper"), ch.index("on_steps"), ch.index("airborne")
    out = {}
    for u in uids:
        X, v = frames()[u]
        if not v.any():
            out[u] = 0.0; continue
        e = np.maximum.reduce([X[v, i_fo], ((X[v, i_cu] < 3) & (X[v, i_os] > 0)).astype(np.float32), X[v, i_air]])
        out[u] = float(e.max())
    return out


def family_key(family: str, args) -> str:
    """Tuning directory of an encoder family. --prep original keeps the original (defective) lookup 'B5_<family>' so that
    the archived runs stay reproducible; every corrected run uses the corrected mapping."""
    return f"B5_{family}" if getattr(args, "prep", "original") == "original" else FAMILY_KEY[family]


def tuned_hp(model: str, fold_name: str, args) -> dict:
    """Per-fold hyper-parameters chosen on the inner split (``cabaccess.training.tune`` → results/tune/<key>/fold<k>.json).
    Systems with ``encoder: chosen`` take the B5 family that won the fold's inner comparison (results/tune/choice.json)."""
    if not getattr(args, "tuned", False) or model == "B0":
        return {}
    sysc = CFG["systems"].get(model, {"encoder": None})                                         # B3 (LightGBM) has no neural system entry
    own = str(getattr(args, "tuned_fold", "0")) == "own"                                      # amendment 4: each held-out split's own search
    k = fold_name.replace("fold", "") if fold_name.startswith("fold") else (fold_name if own else str(getattr(args, "tuned_fold", 0)))   # P2/P4: fold-0 choices
    root = Path(args.tune_root) if getattr(args, "tune_root", None) else TUNE
    hp: dict = {}
    if own and (sysc["encoder"] == "chosen" or getattr(args, "encoder_family", None) == "chosen"):
        hp["family"] = "tcn"; key = family_key("tcn", args)                                      # held-out sets use the TCN configuration
    elif sysc["encoder"] == "chosen" or getattr(args, "encoder_family", None) == "chosen":
        choice = json.loads((TUNE / "choice.json").read_text())
        hp["family"] = choice[str(k)]["family"]; key = family_key(hp["family"], args)
    elif model in ("B3", "B2", "stgcn") or model.startswith("B5_"):                              # stgcn: amendment 5, own search key
        key = model
    else:
        key = family_key(sysc["encoder"], args)
    f = root / key / (f"{k}.json" if own else f"fold{k}.json")
    if f.exists():
        hp.update(json.loads(f.read_text())["best_params"])
    elif getattr(args, "prep", "original") != "original":
        # third amendment: the original lookup built 'B5_transformer' while the search wrote 'B5_tr', so the fold whose
        # inner comparison chose the Transformer silently ran with family defaults. A missing tuning file now stops the run.
        raise FileNotFoundError(f"--tuned: no searched configuration for {model} ({key}) fold {k}: {f}")
    hp["tune_key"] = key
    return hp


class Trainer:
    def __init__(self, system: str, args, device: torch.device, hp: dict | None = None):
        self.sys = dict(CFG["systems"][system]); self.name = system; self.args = args; self.dev = device
        self.hp = dict(hp or {})
        fam = self.hp.get("family") or (getattr(args, "encoder_family", None) if getattr(args, "encoder_family", None) not in (None, "chosen") else None)
        if self.sys["encoder"] == "chosen" or fam:
            self.sys["encoder"] = fam or "tcn"
        self.imbalance = self.hp.get("imbalance", args.imbalance)
        self.aux_weight = float(self.hp.get("aux_weight", CFG["aux_weight"]))
        self.lr = float(self.hp.get("lr", CFG["lr"])); self.wd = float(self.hp.get("weight_decay", CFG["weight_decay"]))

    def encoder_cfg(self) -> dict:
        cfg = dict(CFG["encoders"][self.sys["encoder"]])
        for k in ("d_model", "dropout"):
            if k in self.hp:
                cfg[k] = self.hp[k]
        if "depth" in self.hp:
            cfg["n_blocks" if "n_blocks" in cfg else "n_layers"] = int(self.hp["depth"])
        return cfg

    def check_searched_config(self) -> None:
        """Third amendment: the configuration that is built must equal the searched one, for every fold and family."""
        if "tune_key" not in self.hp or not any(k in self.hp for k in ("d_model", "dropout", "depth")):
            return
        cfg = self.encoder_cfg()
        for k in ("d_model", "dropout"):
            if k in self.hp:
                assert cfg[k] == self.hp[k], f"{self.name}: built {k}={cfg[k]} but searched {self.hp[k]} ({self.hp['tune_key']})"
        if "depth" in self.hp:
            assert cfg.get("n_blocks", cfg.get("n_layers")) == int(self.hp["depth"]), f"{self.name}: depth differs from the search"
        if "lr" in self.hp:
            assert self.lr == float(self.hp["lr"]), f"{self.name}: learning rate differs from the search"
        if "imbalance" in self.hp:
            assert self.imbalance == self.hp["imbalance"], f"{self.name}: imbalance handling differs from the search"

    def build(self, in_dim: int, seed: int) -> RiskModel:
        torch.manual_seed(seed); np.random.seed(seed)
        if getattr(self.args, "prep", "original") != "original":                                   # corrected runs: repeatable
            torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
        enc = build_encoder(self.sys["encoder"], in_dim, self.encoder_cfg(), causal=bool(self.args.causal))
        model = RiskModel(enc, pooling=self.sys["pooling"], aux=bool(self.sys["aux"])).to(self.dev)
        init = getattr(self.args, "init_encoder", None)
        if init and self.sys.get("pretrained"):
            f = Path(init.format(family=self.sys["encoder"], fold=self.hp.get("_fold", "0")))
            sd = torch.load(f, map_location=self.dev, weights_only=False)["encoder"]                # our own checkpoint (numpy statistics inside)
            missing, unexpected = model.encoder.load_state_dict(sd, strict=False)
            self.hp["init_encoder_file"] = str(f); self.hp["init_missing"] = len(missing); self.hp["init_unexpected"] = len(unexpected)
        return model

    def loss(self, out: dict, b: dict, pos_weight: torch.Tensor, evid: torch.Tensor | None) -> torch.Tensor:
        y = b["y"].to(self.dev)
        logit = out["logit"]
        if self.imbalance == "focal":
            p = torch.sigmoid(logit); pt = torch.where(y > 0.5, p, 1 - p)
            loss = (-(1 - pt) ** CFG["focal_gamma"] * torch.log(pt.clamp_min(1e-6))).mean()
        else:
            w = torch.where(y > 0.5, pos_weight, torch.ones_like(y)) if self.imbalance != "class_balanced" else torch.ones_like(y)
            loss = F.binary_cross_entropy_with_logits(logit, y, weight=w)
        if self.sys["aux"]:
            y3 = b["y3"].to(self.dev); m3 = y3 >= 0
            aux = F.cross_entropy(out["logit3"][m3], y3[m3]) if m3.any() else logit.new_zeros(())
            valid = b["valid"].to(self.dev)
            if valid.any():
                aux = aux + F.cross_entropy(out["contact"][valid], b["contact"].to(self.dev)[valid]) + F.binary_cross_entropy_with_logits(out["viol"][valid], b["viol"].to(self.dev)[valid])
            loss = loss + self.aux_weight * aux
        if evid is not None and self.args.rule_loss > 0:
            loss = loss + self.args.rule_loss * F.relu(torch.sigmoid(logit) - evid).mean()
        return loss

    @torch.no_grad()
    def predict(self, model: RiskModel, dl: DataLoader, T: float = 1.0, noise: float = 0.0, kx=None, ky=None, kc=None, observe: float | None = None) -> pd.DataFrame:
        model.eval(); rows, attns = [], {}
        g = torch.Generator(device="cpu").manual_seed(0)
        for b in dl:
            x, pad = b["x"].clone(), b["pad"].clone()
            if observe is not None:
                L = (~pad).sum(1); keep = (torch.arange(x.shape[1])[None, :] < (L.float() * observe).ceil().clamp_min(3)[:, None])
                pad = pad | ~keep; x[pad] = 0.0
            if noise > 0 and kx:
                x[:, :, kx] += noise * torch.randn(x[:, :, kx].shape, generator=g); x[:, :, ky] += noise * torch.randn(x[:, :, ky].shape, generator=g)
            out = model(x.to(self.dev), pad.to(self.dev), mb=b["mb"].to(self.dev))
            p = torch.sigmoid(out["logit"] / T).cpu().numpy()
            for i, u in enumerate(b["uid"]):
                rows.append({"uid": u, "p_high": float(p[i]), "y_high": float(b["y"][i])}); attns[u] = out["attn"][i].cpu().numpy()[: int((~pad[i]).sum())]
        return pd.DataFrame(rows), attns

    def run_fold(self, inner_trn: pd.DataFrame, inner_val: pd.DataFrame, outer: pd.DataFrame, seed: int, out_dir: Path, fold_name: str) -> dict:
        t0 = time.time()
        prep = getattr(self.args, "prep", "original")
        if getattr(self.args, "tuned", False) and prep != "original":
            self.check_searched_config()
        calib, calib_info = None, None
        if getattr(self.args, "calib", False):                                                       # dedicated conformal calibration blocks
            inner_trn, calib, calib_info = split_calibration(inner_trn, pd.concat([inner_trn, inner_val]))
            if calib is None:
                calib = inner_val; calib_info["used"] = "inner_validation_fallback"
        idx, keep = channel_index(tuple(self.sys.get("drop_groups", [])))
        std = Standardiser(idx, stability=bool(self.args.stability), extra=self.args.extra, prep=prep).fit(inner_trn["uid"].tolist())
        self.hp["_fold"] = fold_name.replace("fold", "")
        if self.args.std_per_camera or self.args.mount_mix > 0:                                     # per-mount statistics
            trn_units = pd.concat([inner_trn, inner_val])
            deploy = getattr(self.args, "cam_stats_minutes", None) is not None
            pool = trn_units if deploy else (pd.concat([trn_units, outer]) if self.args.std_per_camera else trn_units)   # transductive (held-out mount's own unlabelled frames) vs inductive
            std.fit_per_camera(pool["uid"].tolist(), dict(zip(pool["uid"], pool["camera"])))
            std.mix_cams, std.mix_p = sorted(set(trn_units["camera"])), float(self.args.mount_mix)
            if deploy:                                                                              # deployable statistics for the scored cameras
                self.cam_stats_info = deployable_camera_stats(std, outer, self.args.cam_stats_minutes)
                std.camera_of.update(dict(zip(outer["uid"], outer["camera"])))
        if self.args.norm_groups or self.args.unit_norm:
            std.set_scope(keep, norm_groups=self.args.norm_groups, unit_groups=self.args.unit_norm)
        if getattr(self.args, "clip_std", None):
            std.clip = float(self.args.clip_std)
        if self.args.stability:
            keep = keep + ["stab_margin", "stab_n_support", "stab_outside"]
        if self.args.extra:
            keep = keep + [f"{self.args.extra}_{i}" for i in range(len(std.mean) - len(keep))]
        keep = std.kept(keep)                                                                       # corrected coding: constant continuous channels dropped
        use_mb = self.sys["encoder"].startswith("motionbert")
        max_len = min(CFG["max_len"], 243) if use_mb else CFG["max_len"]
        aug = CFG["augment"] if not self.args.no_augment else None
        ds_tr = UnitDataset(inner_trn["uid"].tolist(), inner_trn, std, keep, max_len, augment=aug, soft_medium=self.args.soft_medium, mb=use_mb)
        ds_va = UnitDataset(inner_val["uid"].tolist(), inner_val, std, keep, max_len, mb=use_mb)
        ds_ev = UnitDataset(outer["uid"].tolist(), outer, std, keep, max_len, mb=use_mb)
        bs, accum = (self.args.batch or CFG["batch_size"]), max(1, int(self.args.accum))            # --batch/--accum: memory-bound encoders (fine-tuned MotionBERT) keep the effective batch
        if self.imbalance == "class_balanced":
            w = np.where(inner_trn["y_high"].to_numpy() == 1, 1.0 / max(1, (inner_trn["y_high"] == 1).sum()), 1.0 / max(1, (inner_trn["y_high"] == 0).sum()))
            sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.double), num_samples=len(ds_tr), replacement=True, generator=torch.Generator().manual_seed(seed))
            dl_tr = DataLoader(ds_tr, batch_size=bs, sampler=sampler, collate_fn=collate, num_workers=2)
        else:
            dl_tr = DataLoader(ds_tr, batch_size=bs, shuffle=True, collate_fn=collate, num_workers=2, generator=torch.Generator().manual_seed(seed))
        dl_va = DataLoader(ds_va, batch_size=64, shuffle=False, collate_fn=collate, num_workers=2)
        dl_ev = DataLoader(ds_ev, batch_size=64, shuffle=False, collate_fn=collate, num_workers=2)
        model = self.build(len(keep), seed)
        n_pos, n_neg = int((inner_trn["y_high"] == 1).sum()), int((inner_trn["y_high"] == 0).sum())
        pos_weight = torch.tensor(min(CFG["pos_weight_cap"], n_neg / max(1, n_pos)), device=self.dev)
        evid = rule_evidence(inner_trn["uid"].tolist()) if self.args.rule_loss > 0 else None
        bb = [p for n, p in model.named_parameters() if n.startswith("encoder.backbone") and p.requires_grad]
        rest = [p for n, p in model.named_parameters() if not n.startswith("encoder.backbone") and p.requires_grad]
        opt = torch.optim.AdamW(([{"params": bb, "lr": 0.1 * self.lr}] if bb else []) + [{"params": rest, "lr": self.lr}], lr=self.lr, weight_decay=self.wd)
        epochs = self.args.epochs or CFG["max_epochs"]; patience = int(getattr(self.args, "patience", None) or CFG["patience"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        best, best_state, best_ep, bad, hist = -1.0, None, -1, 0, []
        kx = [keep.index(f"kp_{j}_x") for j in ("nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_sh", "r_sh", "l_el", "r_el", "l_wr", "r_wr", "l_hip", "r_hip", "l_kn", "r_kn", "l_an", "r_an")] if "kp_nose_x" in keep else []
        ky = [i + 1 for i in kx] if kx else []
        kc = [keep.index(f"kpc_{j}") for j in ("nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_sh", "r_sh", "l_el", "r_el", "l_wr", "r_wr", "l_hip", "r_hip", "l_kn", "r_kn", "l_an", "r_an")] if kx else []
        for ep in range(epochs):
            model.train(); tl, nb = 0.0, 0
            opt.zero_grad()
            for b in dl_tr:
                x, pad = b["x"], b["pad"]
                if self.args.observe is not None:
                    r = float(np.random.uniform(0.3, 1.0)); L = (~pad).sum(1)
                    keepm = torch.arange(x.shape[1])[None, :] < (L.float() * r).ceil().clamp_min(3)[:, None]
                    pad = pad | ~keepm; x = x.clone(); x[pad] = 0.0
                out = model(x.to(self.dev), pad.to(self.dev), mb=b["mb"].to(self.dev))
                ev_t = torch.tensor([evid[u] for u in b["uid"]], device=self.dev) if evid is not None else None
                loss = self.loss(out, b, pos_weight, ev_t)
                (loss / accum).backward()
                tl += loss.item(); nb += 1
                if nb % accum == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"]); opt.step(); opt.zero_grad()
            if nb % accum != 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"]); opt.step(); opt.zero_grad()
            sched.step()
            pv, _ = self.predict(model, dl_va, observe=self.args.observe)
            auprc = proba_metrics(pv["y_high"], pv["p_high"])["auprc"] if pv["y_high"].sum() > 0 else -float(np.mean((pv["p_high"] - pv["y_high"]) ** 2))
            hist.append({"epoch": ep, "train_loss": tl / max(nb, 1), "val_auprc": auprc})
            if auprc > best:
                best, best_ep, bad = auprc, ep, 0; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        if getattr(self.args, "inner_only", False):                                                 # tuning: return the inner result, write nothing
            return {"best_inner_auprc": best, "best_epoch": best_ep, "epochs_run": len(hist), "n_params": model.n_params(), "seconds": round(time.time() - t0, 1)}
        model.load_state_dict(best_state)
        pv, _ = self.predict(model, dl_va, observe=self.args.observe)
        z = np.log(np.clip(pv["p_high"], 1e-6, 1 - 1e-6) / np.clip(1 - pv["p_high"], 1e-6, 1)); yv = pv["y_high"].to_numpy()
        Ts = np.linspace(0.5, 3.0, 26); nll = [-np.mean(yv * np.log(np.clip(1 / (1 + np.exp(-z / T)), 1e-9, 1)) + (1 - yv) * np.log(np.clip(1 - 1 / (1 + np.exp(-z / T)), 1e-9, 1))) for T in Ts]
        T = float(Ts[int(np.argmin(nll))])
        pcal = 1 / (1 + np.exp(-z / T)); thr = choose_threshold(pcal, yv, CFG["recall_target"])
        pe, attn = self.predict(model, dl_ev, T=T, observe=self.args.observe)
        if calib is not None:                                                                       # model k's calibrated scores on its own calibration blocks
            dl_ca = DataLoader(UnitDataset(calib["uid"].tolist(), calib, std, keep, max_len, mb=use_mb), batch_size=64, shuffle=False, collate_fn=collate, num_workers=2)
            pc, _ = self.predict(model, dl_ca, T=T, observe=self.args.observe)
            pc = pc.merge(calib[["uid", "block", "camera", "unit"]], on="uid", how="left"); out_dir.mkdir(parents=True, exist_ok=True); pc.to_parquet(out_dir / "calib.parquet", index=False)
        pe["pred"] = (pe["p_high"] >= thr).astype(int); pe["threshold"] = thr; pe["temperature"] = T; pe["model"] = self.name; pe["seed"] = seed; pe["fold"] = fold_name
        pe = pe.merge(outer[["uid", "y3", "block", "camera", "tractor", "session", "operator_group", "direction", "unit"]], on="uid", how="left")
        out_dir.mkdir(parents=True, exist_ok=True)
        pe.to_parquet(out_dir / "pred.parquet", index=False)
        np.savez_compressed(out_dir / "attn.npz", **{u: a for u, a in attn.items()})
        torch.save({"state_dict": model.state_dict(), "keep": keep, "mean": std.mean, "std": std.std, "idx": std.idx, "prep": prep, "colmask": std.colmask, "system": self.sys, "encoder_cfg": self.encoder_cfg(), "hp": self.hp,
                    "temperature": T, "threshold": thr, "causal": bool(self.args.causal), "stability": bool(self.args.stability), "extra": self.args.extra}, out_dir / "model.pt")
        noise = {}
        for s in self.args.eval_noise:
            pn, _ = self.predict(model, dl_ev, T=T, noise=float(s), kx=kx, ky=ky, kc=kc, observe=self.args.observe)
            noise[str(s)] = proba_metrics(pn["y_high"], pn["p_high"])["auprc"]
        info = {"model": self.name, "system": self.sys, "fold": fold_name, "seed": seed, "n_inner_train": len(inner_trn), "n_inner_val": len(inner_val), "n_outer": len(outer), "n_params": model.n_params(),
                "best_inner_auprc": best, "best_epoch": best_ep, "epochs_run": len(hist), "temperature": T, "threshold": thr, "pos_weight": float(pos_weight), "seconds": round(time.time() - t0, 1),
                "hp": self.hp, "encoder": self.sys["encoder"], "encoder_cfg": self.encoder_cfg(), "imbalance": self.imbalance, "lr": self.lr, "weight_decay": self.wd, "aux_weight": self.aux_weight,
                "per_camera_stats": sorted(std.per_camera) if std.per_camera else None, "norm_groups": self.args.norm_groups, "unit_norm": self.args.unit_norm, "mount_mix": self.args.mount_mix, "clip_std": getattr(self.args, "clip_std", None),
                "preprocessing": prep, "dropped_channels": std.dropped, "calibration": calib_info, "deployable_camera_stats": getattr(self, "cam_stats_info", None),
                "args": vars(self.args), "config": CFG, "data_version": data_version(), "device": str(self.dev), "gpu": torch.cuda.get_device_name(0) if self.dev.type == "cuda" else None,
                "torch": torch.__version__, "history": hist, "eval_noise_auprc": noise, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        (out_dir / "info.json").write_text(json.dumps(info, indent=1, default=str))
        return info


def run_baseline(name: str, inner_trn: pd.DataFrame, inner_val: pd.DataFrame, outer: pd.DataFrame, seed: int, out_dir: Path, fold_name: str, args) -> dict:
    t0 = time.time()
    if name == "B0":
        pe = b0_scores(outer["uid"].tolist()); pe["y_high"] = outer["y_high"].to_numpy(float); info = {"n_params": 0}
        T = 1.0
    elif name in ("B3", "B3_kp"):
        sm = keypoint_summary_matrix if name == "B3_kp" else summary_matrix                     # B3_kp: exploratory keypoint-only summaries (B3's searched settings)
        Xtr, cols = sm(inner_trn["uid"].tolist()); Xva, _ = sm(inner_val["uid"].tolist()); Xev, _ = sm(outer["uid"].tolist())
        ytr, yva = inner_trn["y_high"].to_numpy(int), inner_val["y_high"].to_numpy(int)
        if args.soft_medium is not None:
            pass    # LightGBM takes hard labels; the soft-label option applies to neural models only
        hp = {k: v for k, v in tuned_hp("B3", fold_name, args).items() if k not in ("tune_key", "family")}      # B3_kp reuses B3's searched settings (no new search)
        m = LGBMBaseline(seed=seed, params=hp).fit(np.nan_to_num(Xtr), ytr, np.nan_to_num(Xva), yva)
        T = m.calibrate(np.nan_to_num(Xva), yva)
        pv = m.predict_proba(np.nan_to_num(Xva)); thr = choose_threshold(pv, yva, CFG["recall_target"])
        p = m.predict_proba(np.nan_to_num(Xev))
        pe = pd.DataFrame({"uid": outer["uid"].to_numpy(), "p_high": p, "pred": (p >= thr).astype(int), "threshold": thr, "y_high": outer["y_high"].to_numpy(float)})
        imp = pd.Series(m.model.feature_importance("gain"), index=cols).sort_values(ascending=False)
        info = {"n_params": int(m.model.num_trees()), "best_iteration": int(m.model.best_iteration), "feature_importance_top20": imp.head(20).round(1).to_dict(), "n_features": len(cols), "hp": hp}
    else:
        raise KeyError(name)
    pe["temperature"] = T; pe["model"] = name; pe["seed"] = seed; pe["fold"] = fold_name
    pe = pe.merge(outer[["uid", "y3", "block", "camera", "tractor", "session", "operator_group", "direction", "unit"]], on="uid", how="left")
    out_dir.mkdir(parents=True, exist_ok=True); pe.to_parquet(out_dir / "pred.parquet", index=False)
    if name in ("B3", "B3_kp"):
        m.model.save_model(str(out_dir / "model.txt")); info["temperature"] = float(T); info["threshold"] = float(thr)          # booster kept for the robustness analysis
    info.update({"preprocessing": "not applicable (no neural input coding)" if name == "B0" else "not applicable (tree ensemble on summaries)", "model": name, "fold": fold_name, "seed": seed, "n_inner_train": len(inner_trn), "n_inner_val": len(inner_val), "n_outer": len(outer), "seconds": round(time.time() - t0, 1), "args": vars(args), "data_version": data_version(), "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    (out_dir / "info.json").write_text(json.dumps(info, indent=1, default=str))
    return info


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Nested, group-aware training and one-time scoring of the learned systems.")
    ap.add_argument("--protocol", default="P1", choices=["P1", "P2", "P3", "P4", "LOCO"], help="P4 = leave-one-camera-out (LOCO is an alias)")
    ap.add_argument("--tuned", action="store_true", help="use the per-fold hyper-parameters from results/tune/ and the chosen B5 family for 'chosen' systems")
    ap.add_argument("--tuned-fold", default="0", help="P2/P4: which P1 fold's tuned choices to use (default 0)")
    ap.add_argument("--tune-root", default=None, help="amendment 4: directory of per-split searches (with --tuned-fold own: <root>/<key>/<fold name>.json)")
    ap.add_argument("--encoder-family", default=None, help="override the system's encoder: tcn | gru | transformer | chosen (per-fold winner of the B5 tuning)")
    ap.add_argument("--init-encoder", default=None, help="B6: encoder weights pattern, e.g. results/pretrain/{family}/fold{fold}/encoder.pt")
    ap.add_argument("--norm-groups", default=None, help="comma-separated channel groups that take the per-mount statistics (default all)")
    ap.add_argument("--unit-norm", default=None, help="inductive: comma-separated channel groups z-scored within each unit")
    ap.add_argument("--mount-mix", type=float, default=0.0, help="inductive: probability of standardising a training unit with another training mount's statistics")
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--clip-std", type=float, default=None, help="post hoc: clip standardised inputs to ±value (robust to unseen constant channels)")
    ap.add_argument("--inner-only", action="store_true", help="tuning: train on the inner split and return its AUPRC, write nothing")
    ap.add_argument("--stability", action="store_true", help="append support-polygon stability channels (exploratory)")
    ap.add_argument("--extra", default=None, help="name of an extra per-unit channel file in data/derived/features (e.g. mb3d)")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--folds", nargs="+", default=["0", "1", "2", "3", "4"])
    ap.add_argument("--tag", default="main")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None, help="training batch size override (default configs/train.yaml batch_size)")
    ap.add_argument("--accum", type=int, default=1, help="gradient-accumulation steps (effective batch = batch x accum)")
    ap.add_argument("--imbalance", default=CFG["imbalance"])
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--soft-medium", type=float, default=None)
    ap.add_argument("--rule-loss", type=float, default=0.0)
    ap.add_argument("--causal", action="store_true")
    ap.add_argument("--observe", type=float, default=None)
    ap.add_argument("--eval-noise", nargs="*", type=float, default=[])
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("--std-per-camera", action="store_true", help="per-camera channel statistics from all units' frames of the protocol (labels unused; transductive for a held-out camera)")
    ap.add_argument("--cpu", action="store_true", help="train on the CPU (exploratory runs that must not share the GPU with a running service)")
    ap.add_argument("--prep", default="d1", choices=["original", "d1"], help="input coding: 'original' (original analysis) or 'd1' (corrected coding: indicators unstandardized, constant continuous channels dropped)")
    ap.add_argument("--out-root", default=None, help="results root for this run (default results/, or results/original_analysis/ with --prep original)")
    ap.add_argument("--cam-stats-minutes", default=None, help="deployable normalization (with --std-per-camera): statistics for the scored cameras from this many minutes of unlabelled footage at least 10 s from labelled units ('all' = everything available)")
    ap.add_argument("--calib", action="store_true", help="hold out dedicated conformal calibration blocks (about 15 %%, at least 30 high-risk units) from the training part and save model k's calibration scores")
    return ap


def main() -> None:
    args = build_parser().parse_args()
    args.norm_groups = args.norm_groups.split(",") if args.norm_groups else None
    args.unit_norm = args.unit_norm.split(",") if args.unit_norm else None
    if args.protocol == "P4":
        args.protocol, out_protocol = "LOCO", "P4"
    else:
        out_protocol = args.protocol
    global RES
    RES = Path(args.out_root) if args.out_root else (RESULTS if args.prep == "d1" else RESULTS / "original_analysis")
    a, meta = load_units()
    device = torch.device("cpu") if args.cpu else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folds = args.folds if args.protocol == "P1" else (["A", "B"] if args.protocol == "P2" else ["door_A", "door_B2", "mevo_A", "mevo_B"] if args.protocol == "LOCO" else ["v4test"])
    log = []
    for m in args.models:
        for seed in args.seeds:
            for k in folds:
                out_dir = RES / "cv" / args.tag / out_protocol / m / f"seed{seed}" / (f"fold{k}" if args.protocol == "P1" else str(k))
                if args.skip_done and (out_dir / "pred.parquet").exists():
                    continue
                itr, iva, ev, fname = fold_sets(a, meta, args.protocol, k)
                if m in ("B0", "B3", "B3_kp"):
                    info = run_baseline(m, itr, iva, ev, seed, out_dir, fname, args)
                else:
                    info = Trainer(m, args, device, hp=tuned_hp(m, fname, args)).run_fold(itr, iva, ev, seed, out_dir, fname)
                pe = pd.read_parquet(out_dir / "pred.parquet")
                pm = proba_metrics(pe["y_high"], pe["p_high"]); bm = binary_metrics(pe["y_high"], pe["pred"])
                print(f"[{args.tag}/{out_protocol}] {m} seed {seed} {fname}: AUPRC {pm['auprc']:.3f} AUROC {pm['auroc']:.3f} recall {bm['high_recall']:.2f} prec {bm['high_precision']:.2f} "
                      f"(n {len(pe)}, High {int(pe['y_high'].sum())}; inner {info.get('best_inner_auprc', float('nan')):.3f}; {info['seconds']} s; params {info.get('n_params')})", flush=True)
                log.append({"model": m, "seed": seed, "fold": fname, **pm, **{k2: v for k2, v in bm.items() if k2 in ("high_recall", "high_precision", "high_f1")}, "seconds": info["seconds"]})
    (RES / "runs").mkdir(parents=True, exist_ok=True)
    (RES / "runs" / f"{args.tag}_{args.protocol}_{int(time.time())}.json").write_text(json.dumps({"args": vars(args), "runs": log, "data_version": data_version()}, indent=1, default=str))


if __name__ == "__main__":
    main()
