"""Counterfactual explanations for a trained risk model: the smallest change in the contact / facing sequence that
flips a High verdict to Low (training feedback: "which limb, which second").

Greedy search over interventions on the raw (unstandardised) channels of one unit: for each 1 s window and each
intervention (set facing_out → 0 and chest_cos → +|chest_cos|; set a limb's contact → 1 and its distance → 0, which
raises contact_count / contact_upper; set airborne → 0), apply, re-standardise, re-score, and keep the intervention
with the largest drop in P(High); stop when P(High) < threshold or after ``max_steps``. Metrics: validity (flipped),
sparsity (number of window × intervention edits), plausibility proxy (edits touch only frames where the person is on
the structure). Run: ``python -m cabaccess.deferral.counterfactual --tag pilot --model B5_tcn --fold 0``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cabaccess.models.encoders import build_encoder
from cabaccess.models.heads import RiskModel
from cabaccess.paths import RESULTS
from cabaccess.training.data import channels, frames, stability_channels

RES = RESULTS      # the corrected runs read and write results/
FPS = 10


def load_model(d: Path, device):
    ck = torch.load(d / "model.pt", map_location=device, weights_only=False)
    enc = build_encoder(ck["system"]["encoder"], len(ck["keep"]), ck["encoder_cfg"], causal=ck.get("causal", False))
    m = RiskModel(enc, pooling=ck["system"]["pooling"], aux=bool(ck["system"]["aux"])).to(device)
    m.load_state_dict(ck["state_dict"]); m.eval()
    return m, ck


def score(m, ck, X: np.ndarray, v: np.ndarray, device) -> float:
    Z = X[:, ck["idx"]]
    if ck.get("stability"):
        Z = np.concatenate([Z, stability_channels(X)], 1)
    x = (Z - ck["mean"]) / ck["std"]
    if ck.get("colmask") is not None:                                                         # corrected coding: constant continuous channels dropped
        x = x[:, ck["colmask"]]
    x[~v] = 0.0
    xt = torch.from_numpy(x.astype(np.float32))[None].to(device); pad = torch.from_numpy(~v)[None].to(device)
    with torch.no_grad():
        return float(torch.sigmoid(m(xt, pad)["logit"] / ck["temperature"]).item())


def interventions(ch: list[str]) -> dict[str, callable]:
    i = {c: k for k, c in enumerate(ch)}
    def face(X, s, e):
        X[s:e, i["facing_out"]] = 0.0; X[s:e, i["chest_cos"]] = np.abs(X[s:e, i["chest_cos"]]); X[s:e, i["head_away"]] = 0.0; X[s:e, i["eng_rule_R3_torso_away"]] = 0.0; X[s:e, i["eng_risk_HIGH"]] = 0.0; X[s:e, i["eng_risk_ordinal"]] = np.minimum(X[s:e, i["eng_risk_ordinal"]], 1)
    def limb(name):
        def f(X, s, e):
            X[s:e, i[f"{name}_contact"]] = 1.0; X[s:e, i[f"{name}_dist"]] = 0.0; X[s:e, i[f"{name}_hidden"]] = 0.0
            c = X[s:e, i["LH_contact"]] + X[s:e, i["RH_contact"]] + X[s:e, i["LF_contact"]] + X[s:e, i["RF_contact"]]
            X[s:e, i["contact_count"]] = c; X[s:e, i["contact_upper"]] = np.maximum(X[s:e, i["contact_upper"]], c)
        return f
    def air(X, s, e):
        X[s:e, i["airborne"]] = 0.0
    return {"face_machine": face, "LH_contact": limb("LH"), "RH_contact": limb("RH"), "LF_contact": limb("LF"), "RF_contact": limb("RF"), "no_airborne": air}


def explain(m, ck, X0: np.ndarray, v: np.ndarray, thr: float, device, max_steps: int = 6, win: int = FPS) -> dict:
    ch = channels()["channels"]; ops = interventions(ch); i_on = ch.index("on_structure")
    X = X0.copy(); p0 = score(m, ck, X, v, device); edits = []; p = p0
    T = len(X); starts = list(range(0, T, win))
    for _ in range(max_steps):
        if p < thr:
            break
        best = None
        for s in starts:
            e = min(T, s + win)
            if not v[s:e].any():
                continue
            for name, op in ops.items():
                Xc = X.copy(); op(Xc, s, e)
                pc = score(m, ck, Xc, v, device)
                if best is None or pc < best[0]:
                    best = (pc, name, s, e, Xc)
        if best is None or best[0] >= p - 1e-4:
            break
        p, name, s, e, X = best
        edits.append({"t_start_s": s / FPS, "t_end_s": e / FPS, "intervention": name, "p_after": p, "on_structure_frac": float(X0[s:e, i_on][v[s:e]].mean()) if v[s:e].any() else 0.0})
    return {"p_before": p0, "p_after": p, "threshold": thr, "flipped": bool(p < thr), "n_edits": len(edits), "edits": edits}


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="pilot"); ap.add_argument("--model", default="B5_tcn"); ap.add_argument("--fold", default="0"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--max-units", type=int, default=40)
    a = ap.parse_args()
    d = RES / "cv" / a.tag / "P1" / a.model / f"seed{a.seed}" / f"fold{a.fold}"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m, ck = load_model(d, device)
    pe = pd.read_parquet(d / "pred.parquet")
    highs = pe[pe["pred"] == 1].sort_values("p_high", ascending=False)
    rows = []
    for r in highs.head(a.max_units).itertuples():
        X, v = frames()[r.uid]
        res = explain(m, ck, X, v, float(r.threshold), device)
        rows.append({"uid": r.uid, "y_high": int(r.y_high), "true_high": int(r.y_high) == 1, **{k: res[k] for k in ("p_before", "p_after", "flipped", "n_edits")},
                     "first_edit": res["edits"][0]["intervention"] if res["edits"] else None, "first_edit_t_s": res["edits"][0]["t_start_s"] if res["edits"] else None,
                     "edits_on_structure_frac": float(np.mean([e["on_structure_frac"] for e in res["edits"]])) if res["edits"] else np.nan, "edits": json.dumps(res["edits"])})
    df = pd.DataFrame(rows)
    out = RES / "pilots"; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"counterfactual_{a.tag}_{a.model}_fold{a.fold}.csv", index=False)
    summ = {"n_explained": int(len(df)), "validity": float(df["flipped"].mean()) if len(df) else np.nan, "sparsity_mean_edits": float(df["n_edits"].mean()) if len(df) else np.nan,
            "sparsity_median_edits": float(df["n_edits"].median()) if len(df) else np.nan, "plausibility_edits_on_structure": float(df["edits_on_structure_frac"].mean()) if len(df) else np.nan,
            "first_edit_counts": df["first_edit"].value_counts().to_dict() if len(df) else {}, "validity_true_high": float(df[df["true_high"]]["flipped"].mean()) if df["true_high"].any() else np.nan,
            "validity_false_high": float(df[~df["true_high"]]["flipped"].mean()) if (~df["true_high"]).any() else np.nan}
    (out / f"counterfactual_{a.tag}_{a.model}_fold{a.fold}.json").write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps(summ, indent=1, default=float))


if __name__ == "__main__":
    main()
