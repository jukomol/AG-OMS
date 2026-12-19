"""Datasets for the temporal models: per-unit [T, D] arrays from ``data/derived/features/frames.npz`` with padding
masks, per-channel standardisation fitted on the inner training part, channel-group dropping for ablations, and
keypoint-level augmentation (temporal crop, speed change, rotation / scale of the normalised keypoints, keypoint
dropout, left–right flip with joint relabelling) applied to training units only.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from cabaccess.paths import CONFIGS, DATA

FEAT = DATA / "derived" / "features"
JOINTS = ("nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_sh", "r_sh", "l_el", "r_el", "l_wr", "r_wr", "l_hip", "r_hip", "l_kn", "r_kn", "l_an", "r_an")
FLIP = (0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15)


@lru_cache(maxsize=1)
def channels() -> dict:
    return json.loads((FEAT / "channels.json").read_text())


@lru_cache(maxsize=4)
def extra_npz(name: str) -> dict[str, np.ndarray]:
    z = np.load(FEAT / f"{name}.npz")
    return {k: z[k] for k in z.files}


@lru_cache(maxsize=1)
def frames() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    z = np.load(FEAT / "frames.npz")
    out = {}
    for k in z.files:
        uid, part = k.rsplit("|", 1)
        if part == "X":
            out[uid] = (z[k], z[f"{uid}|valid"])
    return out


def channel_index(drop_groups: tuple[str, ...] = ()) -> tuple[list[int], list[str]]:
    ch = channels()
    keep = [c for g, cols in ch["groups"].items() if g not in drop_groups for c in cols]
    idx = [ch["channels"].index(c) for c in keep]
    return idx, keep


def stability_channels(X: np.ndarray) -> np.ndarray:
    """Support-polygon stability margin from the existing channels: the support points are the
    joints currently in contact (wrists on rails, ankles on stairs/ground), in hip-centred torso-scaled coordinates
    (the hip is at x = 0). margin = signed distance of the hip from the lateral span of the support points (≥ 0 inside;
    −1 when fewer than two support points), n_support, outside flag. [T, 3]."""
    ch = channels()["channels"]
    pts = [("LH_contact", "kp_l_wr_x"), ("RH_contact", "kp_r_wr_x"), ("LF_contact", "kp_l_an_x"), ("RF_contact", "kp_r_an_x")]
    xs = np.stack([np.where(X[:, ch.index(c)] > 0.5, X[:, ch.index(k)], np.nan) for c, k in pts], 1)
    n = np.isfinite(xs).sum(1)
    lo, hi = np.nanmin(np.where(np.isfinite(xs), xs, np.inf), 1), np.nanmax(np.where(np.isfinite(xs), xs, -np.inf), 1)
    margin = np.where(n >= 2, np.minimum(0.0 - lo, hi - 0.0), -1.0)
    margin = np.where(np.isfinite(margin), margin, -1.0)
    return np.stack([np.clip(margin, -3, 3), n.astype(float), (n >= 2) & (margin < 0)], 1).astype(np.float32)


PREPROCESSING = ("original", "d1")
SIGMA_MIN = 1e-8


@lru_cache(maxsize=1)
def binary_channels() -> frozenset:
    """Indicator channels (values in {0, 1} by construction; configs/channel_types.yaml, third amendment)."""
    import yaml
    return frozenset(yaml.safe_load((CONFIGS / "channel_types.yaml").read_text())["binary"])


class Standardiser:
    """Per-channel input coding fitted on the inner training part.

    prep = "original": every channel, indicator flags included, becomes (x - mean) / (std + 1e-6). A channel that is
        constant in training (std = 0) therefore maps an unseen value to about +-1e6 (the defect behind the corrected coding).
    prep = "d1" (third amendment, corrected coding): indicator channels pass through unstandardized as {0, 1};
        continuous channels become (x - mean) / std; a continuous channel whose training std < 1e-8 is dropped from the
        model input and listed in ``self.dropped``. Clipping (``self.clip``) stays a separate variant."""

    def __init__(self, idx: list[int], stability: bool = False, extra: str | None = None, prep: str = "original", names: list[str] | None = None):
        assert prep in PREPROCESSING, prep
        self.idx, self.mean, self.std, self.stability, self.extra = idx, None, None, stability, extra
        self.prep = prep
        self.per_camera, self.camera_of = None, None          # optional per-camera statistics (camera-agnostic variants)
        self.norm_mask = None                                 # bool [D']: channels that take the per-camera statistics (None = all)
        self.unit_mask = None                                 # bool [D']: channels z-scored within each unit (inductive scale-free coding)
        self.mix_cams, self.mix_p = [], 0.0                   # mount-mixing augmentation (training only): standardise with a random training mount
        self.clip = None                                      # robust coding (post hoc variant): standardised values clipped to ±clip
        all_names = names if names is not None else channels()["channels"]
        self.names = [all_names[i] for i in idx]
        self.is_binary = np.array([n in binary_channels() for n in self.names], bool) if prep == "d1" else None
        self.colmask = None                                   # d1: columns kept after dropping constant continuous channels
        self.dropped: list[str] = []

    def raw(self, X: np.ndarray, uid: str | None = None) -> np.ndarray:
        Z = X[:, self.idx]
        if self.stability:
            Z = np.concatenate([Z, stability_channels(X)], 1)
        if self.extra:
            E = extra_npz(self.extra)[uid].reshape(len(X), -1)
            Z = np.concatenate([Z, E[: len(Z)]], 1)
        return Z

    def _binary_full(self, D: int) -> np.ndarray:
        b = np.zeros(D, bool)
        if self.is_binary is not None:
            b[: len(self.is_binary)] = self.is_binary           # appended channels (stability, extra) count as continuous
        return b

    def _set_stats(self, rows: np.ndarray) -> None:
        if self.prep == "original":
            self.mean, self.std = rows.mean(0), rows.std(0) + 1e-6
            return
        b = self._binary_full(rows.shape[1])
        vals = rows[:, b]
        bad = ~np.isin(vals, (0.0, 1.0)).all(0) if b.any() else np.zeros(0, bool)
        if bad.any():
            raise ValueError(f"channels declared binary take other values: {[n for n, x in zip(np.array(self.names)[b[: len(self.names)]], bad) if x]}")
        mu, sd = rows.mean(0), rows.std(0)
        self.mean = np.where(b, 0.0, mu).astype(rows.dtype)
        self.std = np.where(b, 1.0, np.where(sd < SIGMA_MIN, 1.0, sd)).astype(rows.dtype)
        self.colmask = b | (sd >= SIGMA_MIN)
        names = self.names + [f"extra_{i}" for i in range(rows.shape[1] - len(self.names))]
        self.dropped = [n for n, keep in zip(names, self.colmask) if not keep]

    def fit(self, uids: list[str]) -> "Standardiser":
        fr = frames()
        rows = np.concatenate([self.raw(fr[u][0], u)[fr[u][1]] for u in uids if fr[u][1].any()], axis=0)
        self._set_stats(rows)
        return self

    def kept(self, keep: list[str]) -> list[str]:
        """The channel names the model sees (d1 drops constant continuous channels)."""
        return list(keep) if self.colmask is None else [c for c, m in zip(keep, self.colmask) if m]

    def _cam_stats(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.prep == "original":
            return rows.mean(0), rows.std(0) + 1e-6
        b = self._binary_full(rows.shape[1]); mu, sd = rows.mean(0), rows.std(0)
        return np.where(b, 0.0, mu), np.where(b, 1.0, sd)       # sd may be 0: handled in __call__ (value equals the mean -> 0)

    def fit_per_camera(self, uids: list[str], camera_of: dict[str, str]) -> "Standardiser":
        """Per-camera channel statistics from the given units' frames. Labels are never used; when the held-out camera's
        units are included this is transductive (unsupervised adaptation to a new mount) and is declared as such."""
        fr = frames(); self.per_camera, self.camera_of = {}, dict(camera_of)
        by: dict[str, list[str]] = {}
        for u in uids:
            by.setdefault(camera_of[u], []).append(u)
        for cam, us in by.items():
            rows = np.concatenate([self.raw(fr[u][0], u)[fr[u][1]] for u in us if fr[u][1].any()], axis=0)
            self.per_camera[cam] = self._cam_stats(rows)
        return self

    def set_scope(self, keep: list[str], norm_groups: list[str] | None = None, unit_groups: list[str] | None = None) -> "Standardiser":
        """Restrict the per-camera statistics to channel groups (``norm_groups``) and/or z-score groups within each unit
        (``unit_groups``); group membership from channels.json; extra appended channels keep the pool statistics."""
        groups = channels()["groups"]; D = len(keep)
        def mask(gs):
            cols = {c for g in gs for c in groups.get(g, [])}
            m = np.zeros(D, bool)
            for i, c in enumerate(keep):
                m[i] = c in cols
            return m
        self.norm_mask = mask(norm_groups) if norm_groups else None
        self.unit_mask = mask(unit_groups) if unit_groups else None
        return self

    @staticmethod
    def _z(Z: np.ndarray, m: np.ndarray, s: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(s >= SIGMA_MIN, (Z - m) / np.where(s >= SIGMA_MIN, s, 1.0), 0.0)

    def __call__(self, X: np.ndarray, uid: str | None = None, valid: np.ndarray | None = None, rng: np.random.Generator | None = None) -> np.ndarray:
        Z = self.raw(X, uid)
        d1 = self.prep == "d1"
        out = (Z - self.mean) / self.std
        cam = self.camera_of.get(uid) if self.camera_of else None
        if rng is not None and self.mix_p > 0 and self.mix_cams and rng.random() < self.mix_p:
            cam = str(rng.choice(self.mix_cams))
        if self.per_camera is not None and cam in self.per_camera:
            m, s = self.per_camera[cam]; pc = self._z(Z, m, s) if d1 else (Z - m) / s
            out = np.where(self.norm_mask[None, :], pc, out) if self.norm_mask is not None else pc
        if self.unit_mask is not None:
            v = valid if valid is not None else np.ones(len(Z), bool)
            if v.sum() >= 2:
                mu, sd = Z[v].mean(0), Z[v].std(0)
                un = self._z(Z, mu, sd) if d1 else (Z - mu) / (sd + 1e-6)
                um = self.unit_mask & ~self._binary_full(Z.shape[1]) if d1 else self.unit_mask
                out = np.where(um[None, :], un, out)
        if self.clip:
            out = np.clip(out, -self.clip, self.clip)
        if self.colmask is not None:
            out = out[:, self.colmask]
        return out


class UnitDataset(Dataset):
    """One item = (x [T, D'] standardised, valid [T], y_high, y3, frame targets, uid)."""

    def __init__(self, uids: list[str], labels: pd.DataFrame, std: Standardiser, keep: list[str], max_len: int, augment: dict | None = None, soft_medium: float | None = None, mb: bool = False):
        self.uids, self.std, self.max_len, self.aug, self.mb = list(uids), std, max_len, augment, mb
        self.seeded = getattr(std, "prep", "original") != "original"                          # corrected runs: repeatable augmentation
        self.keep = keep
        self.lab = labels.set_index("uid")
        self.soft_medium = soft_medium
        ch = channels()["channels"]
        self.i_cc = ch.index("contact_count"); self.i_viol = ch.index("eng_risk_HIGH")
        self.kx = [keep.index(f"kp_{j}_x") for j in JOINTS] if f"kp_{JOINTS[0]}_x" in keep else []
        self.ky = [keep.index(f"kp_{j}_y") for j in JOINTS] if self.kx else []
        self.kc = [keep.index(f"kpc_{j}") for j in JOINTS] if self.kx else []

    def __len__(self) -> int:
        return len(self.uids)

    def _augment(self, x: np.ndarray, v: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        a, T = self.aug, len(x)
        if T >= 10:
            L = int(max(5, round(T * rng.uniform(a["temporal_crop_min"], 1.0))))
            s = int(rng.integers(0, T - L + 1)); x, v = x[s:s + L], v[s:s + L]
            sp = float(rng.uniform(*a["speed"]))
            L2 = int(max(5, round(len(x) / sp)))
            src = np.linspace(0, len(x) - 1, L2)
            x = np.stack([np.interp(src, np.arange(len(x)), x[:, c]) for c in range(x.shape[1])], 1).astype(np.float32)
            v = np.interp(src, np.arange(len(v)), v.astype(float)) > 0.5
        if self.kx:
            x = x.copy()
            th = math.radians(rng.uniform(-a["rot_deg"], a["rot_deg"])); sc = float(rng.uniform(1 - a["scale"], 1 + a["scale"]))
            kx, ky = x[:, self.kx], x[:, self.ky]
            x[:, self.kx] = sc * (math.cos(th) * kx - math.sin(th) * ky); x[:, self.ky] = sc * (math.sin(th) * kx + math.cos(th) * ky)
            drop = rng.random((len(x), 17)) < a["kp_dropout"]
            for j in range(17):
                x[drop[:, j], self.kx[j]] = 0.0; x[drop[:, j], self.ky[j]] = 0.0; x[drop[:, j], self.kc[j]] = 0.0
            if a.get("flip") and rng.random() < 0.5:
                order = list(FLIP)
                x[:, self.kx] = -x[:, [self.kx[j] for j in order]]; x[:, self.ky] = x[:, [self.ky[j] for j in order]]; x[:, self.kc] = x[:, [self.kc[j] for j in order]]
        return x, v

    def __getitem__(self, i: int):
        uid = self.uids[i]
        X, v = frames()[uid]
        y3 = int(self.lab.loc[uid, "y3"]) if "y3" in self.lab.columns else -1
        y = float(self.lab.loc[uid, "y_high"])
        if self.soft_medium is not None and y3 == 1:
            y = float(self.soft_medium)
        cc = np.clip(X[:, self.i_cc], 0, 4).astype(np.int64); viol = (X[:, self.i_viol] > 0.5).astype(np.float32)
        # third amendment: augmentation draws were unseeded in the original runs (training not repeatable); corrected runs seed
        # them from the DataLoader's per-epoch base seed (itself drawn from the seeded loader generator) and the item index
        rng_item = (np.random.default_rng([torch.initial_seed() % (2 ** 32), i]) if self.seeded else np.random.default_rng()) if self.aug is not None else None
        x = self.std(X, uid, valid=v, rng=rng_item).astype(np.float32)
        x[~v] = 0.0
        mb = extra_npz("mb_inputs")[uid].astype(np.float32) if self.mb else np.zeros((len(x), 1, 1), np.float32)
        if len(x) > self.max_len:
            s = (len(x) - self.max_len) // 2
            x, v, cc, viol, mb = x[s:s + self.max_len], v[s:s + self.max_len], cc[s:s + self.max_len], viol[s:s + self.max_len], mb[s:s + self.max_len]
        if self.aug is not None and not self.mb:
            x, v = self._augment(x, v, rng_item)
            cc, viol = cc[: len(x)] if len(cc) >= len(x) else np.pad(cc, (0, len(x) - len(cc))), viol[: len(x)] if len(viol) >= len(x) else np.pad(viol, (0, len(x) - len(viol)))
            mb = np.zeros((len(x), 1, 1), np.float32)                      # dummy keypoint tensor follows the augmented length
        return torch.from_numpy(x), torch.from_numpy(v.astype(bool)), torch.tensor(y), torch.tensor(y3), torch.from_numpy(cc), torch.from_numpy(viol), uid, torch.from_numpy(mb)


def collate(batch):
    xs, vs, ys, y3s, ccs, vls, uids, mbs = zip(*batch)
    T = max(len(x) for x in xs); B = len(xs); D = xs[0].shape[1]
    X = torch.zeros(B, T, D); V = torch.zeros(B, T, dtype=torch.bool); P = torch.ones(B, T, dtype=torch.bool); CC = torch.zeros(B, T, dtype=torch.long); VL = torch.zeros(B, T)
    MBt = torch.zeros(B, T, *mbs[0].shape[1:])
    for i, (x, v, cc, vl, mb) in enumerate(zip(xs, vs, ccs, vls, mbs)):
        n = len(x); X[i, :n] = x; V[i, :n] = v; P[i, :n] = False; CC[i, :n] = cc[:n]; VL[i, :n] = vl[:n]; MBt[i, :n] = mb[:n]
    return {"x": X, "valid": V, "pad": P, "y": torch.stack(ys), "y3": torch.stack(y3s), "contact": CC, "viol": VL, "uid": list(uids), "mb": MBt}
