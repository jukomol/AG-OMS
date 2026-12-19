"""Hyper-parameter search: Optuna TPE, 20 trials per model family per outer P1 fold, on the
inner split only (objective = inner-validation AUPRC). Trials train with the final-run protocol except a shorter cap
(50 epochs, patience 8) to bound the budget; the final runs use 80 / 12 with the chosen values.
Outputs: results/tune/<model>/fold<k>.json (best params, every trial) and results/tune/choice.json (per fold, the B5
encoder family with the best inner AUPRC → systems with ``encoder: chosen``). Resumable: Optuna storage in
results/tune/optuna.db. Run: ``python -m cabaccess.training.tune --models B3 B2 B5_tcn B5_gru B5_tr``"""

from __future__ import annotations

import argparse
import json
import time
from types import SimpleNamespace

import numpy as np
import optuna
import torch

from cabaccess.evaluation.metrics import proba_metrics
from cabaccess.models.baselines import LGBMBaseline, summary_matrix
from cabaccess.training.cv import CFG, RES, Trainer, fold_sets, load_units

optuna.logging.set_verbosity(optuna.logging.WARNING)
FAMILY = {"B5_tcn": "tcn", "B5_gru": "gru", "B5_tr": "transformer"}


def default_args(**kw) -> SimpleNamespace:
    a = SimpleNamespace(imbalance=CFG["imbalance"], causal=False, stability=False, extra=None, soft_medium=None, rule_loss=0.0, observe=None, no_augment=False,
                        eval_noise=[], std_per_camera=False, mount_mix=0.0, norm_groups=None, unit_norm=None, batch=None, accum=1, epochs=None, patience=None,
                        inner_only=True, tuned=False, tuned_fold="0", encoder_family=None, init_encoder=None, skip_done=False, prep="original")
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def sample_neural(trial: optuna.Trial, model: str) -> dict:
    hp = {"lr": trial.suggest_float("lr", 1e-4, 1e-3, log=True), "weight_decay": trial.suggest_categorical("weight_decay", [0.01, 0.05, 0.1]),
          "dropout": trial.suggest_float("dropout", 0.1, 0.4), "imbalance": trial.suggest_categorical("imbalance", ["class_weighted_bce", "focal", "class_balanced"])}
    if model != "B2":                                                                   # B2 keeps the architecture of the episode Transformer of the last development stage (d 128 × 4 layers)
        hp["d_model"] = trial.suggest_categorical("d_model", [64, 96, 128]); hp["depth"] = trial.suggest_int("depth", 2, 4)
    if CFG["systems"][model]["aux"]:
        hp["aux_weight"] = trial.suggest_categorical("aux_weight", [0.1, 0.3])
    return hp


def sample_b3(trial: optuna.Trial) -> dict:
    return {"num_leaves": trial.suggest_int("num_leaves", 7, 63, log=True), "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 50), "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
            "lambda_l2": trial.suggest_float("lambda_l2", 0.1, 10.0, log=True)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["B3", "B2", "B5_tcn", "B5_gru", "B5_tr"])
    ap.add_argument("--folds", nargs="+", default=None, help="P1: 0-4 (default); LOCO: camera names; P2: A B")
    ap.add_argument("--protocol", default="P1", choices=["P1", "LOCO", "P2"], help="fourth amendment: search on a held-out split's own training data (LOCO / P2)")
    ap.add_argument("--prep", default="original", choices=["original", "d1"], help="input coding used by the trials (the fourth amendment uses d1)")
    ap.add_argument("--trials", type=int, default=int(CFG["optuna_trials"]))
    ap.add_argument("--epochs", type=int, default=50); ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--storage", default=None); ap.add_argument("--cpu", action="store_true"); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.folds is None:
        a.folds = {"P1": ["0", "1", "2", "3", "4"], "LOCO": ["door_A", "door_B2", "mevo_A", "mevo_B"], "P2": ["A", "B"]}[a.protocol]
    out_root = RES / "tune" if a.out is None else __import__("pathlib").Path(a.out)
    out_root.mkdir(parents=True, exist_ok=True)
    storage = a.storage or f"sqlite:///{out_root / 'optuna.db'}"
    device = torch.device("cpu") if a.cpu else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    units, meta = load_units()
    for model in a.models:
        for k in a.folds:
            itr, iva, ev, fname = fold_sets(units, meta, a.protocol, k)
            if a.protocol != "P1":
                ev = iva                                                                        # held-out units are never touched while searching
            study = optuna.create_study(study_name=f"{model}_fold{k}" if a.protocol == "P1" else f"{model}_{fname}", direction="maximize", sampler=optuna.samplers.TPESampler(seed=0), storage=storage, load_if_exists=True)
            done = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
            if model == "B3":
                Xtr, cols = summary_matrix(itr["uid"].tolist()); Xva, _ = summary_matrix(iva["uid"].tolist())
                ytr, yva = itr["y_high"].to_numpy(int), iva["y_high"].to_numpy(int)

                def objective(trial: optuna.Trial) -> float:
                    t0 = time.time(); hp = sample_b3(trial)
                    m = LGBMBaseline(seed=0, params=hp).fit(np.nan_to_num(Xtr), ytr, np.nan_to_num(Xva), yva)
                    v = proba_metrics(yva, m.predict_proba(np.nan_to_num(Xva)))["auprc"]
                    trial.set_user_attr("seconds", round(time.time() - t0, 1)); return float(v)
            else:
                def objective(trial: optuna.Trial, model=model, itr=itr, iva=iva, ev=ev, fname=fname) -> float:
                    t0 = time.time(); hp = sample_neural(trial, model)
                    args = default_args(epochs=a.epochs, patience=a.patience, imbalance=hp["imbalance"], prep=a.prep)
                    try:
                        info = Trainer(model, args, device, hp=hp).run_fold(itr, iva, ev, 0, out_root / "_tmp", fname)
                    except torch.OutOfMemoryError:
                        torch.cuda.empty_cache(); return 0.0
                    trial.set_user_attr("seconds", info["seconds"]); trial.set_user_attr("best_epoch", info["best_epoch"]); trial.set_user_attr("n_params", info["n_params"])
                    return float(info["best_inner_auprc"])
            if done < a.trials:
                study.optimize(objective, n_trials=a.trials - done, gc_after_trial=True)
            trials = [{"number": t.number, "value": t.value, "params": t.params, **t.user_attrs} for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
            rec = {"model": model, "fold": k, "n_trials": len(trials), "best_value": study.best_value, "best_params": study.best_params, "inner_train": len(itr), "inner_val": len(iva),
                   "epochs_cap": a.epochs, "patience": a.patience, "device": str(device), "protocol": a.protocol, "prep": a.prep, "fold_name": fname, "trials": trials, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
            d = out_root / model; d.mkdir(parents=True, exist_ok=True); (d / (f"fold{k}.json" if a.protocol == "P1" else f"{fname}.json")).write_text(json.dumps(rec, indent=1, default=float))
            print(f"[tune] {model} fold{k}: best inner AUPRC {study.best_value:.3f} after {len(trials)} trials; {study.best_params}", flush=True)
    # ---- per-fold B5 family choice -----------------------------------------------------------------------------------
    choice = {}
    for k in (a.folds if a.protocol == "P1" else []):
        cands = {}
        for m, fam in FAMILY.items():
            f = out_root / m / f"fold{k}.json"
            if f.exists():
                cands[fam] = json.loads(f.read_text())["best_value"]
        if cands:
            fam = max(cands, key=cands.get); choice[str(k)] = {"family": fam, "inner_auprc": cands, "rule": "argmax inner AUPRC over B5 families"}
    if choice:
        (out_root / "choice.json").write_text(json.dumps(choice, indent=1)); print("[tune] choice:", {k: v["family"] for k, v in choice.items()})


if __name__ == "__main__":
    main()
