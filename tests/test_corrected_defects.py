"""The three defects corrected under the third amendment (Supplementary Section S8). Each test fails on the original
code path and passes on the fix: (i) indicator flags pass through unstandardized and constant continuous channels are
dropped, (ii) the Transformer's searched configuration is found under its tuning key, (iii) training is
deterministic."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import cabaccess.training.data as data
from cabaccess.training import cv
from cabaccess.training.data import Standardiser

NAMES = ["flag", "cont", "const"]


@pytest.fixture
def toy(monkeypatch):
    rng = np.random.default_rng(0)

    def unit(flag, n=50):
        X = np.stack([np.full(n, flag, np.float32), rng.normal(2.0, 0.5, n).astype(np.float32), np.full(n, 5.0, np.float32)], 1)
        return X, np.ones(n, bool)
    fr = {f"tr{i}": unit(1.0) for i in range(4)}            # the flag is 1 on every training frame (sigma = 0)
    fr["test"] = unit(0.0)                                  # ... and 0 on the scored camera
    monkeypatch.setattr(data, "frames", lambda: fr)
    monkeypatch.setattr(data, "binary_channels", lambda: frozenset({"flag"}))
    return fr


def coded(prep, fr):
    s = Standardiser([0, 1, 2], prep=prep, names=NAMES).fit([f"tr{i}" for i in range(4)])
    return s, s(fr["test"][0])


# ---- (i) input coding
def test_unseen_flag_value_is_bounded(toy):
    s, z = coded("d1", toy)
    flag = z[:, s.kept(NAMES).index("flag")]
    assert np.isfinite(z).all() and np.abs(flag).max() <= 1.0


def test_original_coding_explodes_on_unseen_flag(toy):
    """Documents the defect: the original coding maps the unseen flag value to about -1e6."""
    s, z = coded("original", toy)
    assert np.abs(z[:, 0]).max() > 1e5


def test_constant_continuous_channel_is_dropped_and_logged(toy):
    s, z = coded("d1", toy)
    assert s.dropped == ["const"] and s.kept(NAMES) == ["flag", "cont"] and z.shape[1] == 2
    _, z0 = coded("original", toy)
    assert z0.shape[1] == 3                                   # the original coding keeps it


def test_declared_flag_with_other_values_is_rejected(toy):
    toy["tr0"][0][:, 0] = 0.5
    with pytest.raises(ValueError):
        Standardiser([0, 1, 2], prep="d1", names=NAMES).fit(["tr0"])


# ---- (ii) tuning-key lookup
def test_transformer_fold_loads_searched_configuration(monkeypatch, tmp_path):
    """The search wrote the Transformer's settings under 'B5_tr'; the original lookup asked for 'B5_transformer'."""
    monkeypatch.setattr(cv, "TUNE", tmp_path)
    (tmp_path / "choice.json").write_text('{"3": {"family": "transformer"}}')
    (tmp_path / "B5_tr").mkdir()
    (tmp_path / "B5_tr" / "fold3.json").write_text('{"best_params": {"d_model": 128, "depth": 3}}')
    old = cv.tuned_hp("B5", "fold3", SimpleNamespace(tuned=True, prep="original"))
    new = cv.tuned_hp("B5", "fold3", SimpleNamespace(tuned=True, prep="d1"))
    assert "d_model" not in old                               # original lookup: nothing loaded, family defaults used
    assert new["tune_key"] == "B5_tr" and new["d_model"] == 128 and new["depth"] == 3


def test_missing_tuning_file_fails_loudly(monkeypatch, tmp_path):
    monkeypatch.setattr(cv, "TUNE", tmp_path)
    (tmp_path / "choice.json").write_text('{"0": {"family": "tcn"}}')
    with pytest.raises(FileNotFoundError):
        cv.tuned_hp("B5", "fold0", SimpleNamespace(tuned=True, prep="d1"))


def test_trainer_asserts_built_equals_searched():
    t = cv.Trainer("B5", SimpleNamespace(imbalance="class_weighted_bce", encoder_family=None, causal=False), None,
                   hp={"family": "transformer", "tune_key": "B5_tr", "d_model": 128, "depth": 3, "dropout": 0.3, "lr": 1e-3, "imbalance": "focal"})
    t.check_searched_config()                                 # consistent: passes
    t.hp["d_model"] = 64; cfg = t.encoder_cfg; t.encoder_cfg = lambda: {**cfg(), "d_model": 96}
    with pytest.raises(AssertionError):
        t.check_searched_config()


# ---- (iii) determinism
def test_training_is_deterministic(sample_run, tmp_path):
    """Two runs of one configuration with the same seed give identical per-unit predictions (corrected coding)."""
    import torch
    lab = pd.read_parquet(sample_run["work"] / "data" / "consolidated" / "labels.parquet")
    args = cv.build_parser().parse_args(["--models", "B5", "--epochs", "3", "--cpu"])
    outer, rest = lab[lab["fold"] == 0], lab[lab["fold"] != 0]
    itr, iva = rest[rest["fold"] != 1], rest[rest["fold"] == 1]
    runs = []
    for r in range(2):
        out = tmp_path / f"run{r}"
        cv.Trainer("B5", args, torch.device("cpu")).run_fold(itr, iva, outer, 0, out, "fold0")
        runs.append(pd.read_parquet(out / "pred.parquet").sort_values("uid")["p_high"].to_numpy())
    assert np.array_equal(runs[0], runs[1])


def test_calibration_blocks_are_disjoint_and_large_enough():
    rng = np.random.default_rng(1)
    rows = [{"uid": f"u{b}_{i}", "block": f"b{b:02d}", "y_high": int(rng.random() < 0.2)} for b in range(40) for i in range(rng.integers(10, 40))]
    trn = pd.DataFrame(rows)
    tr, ca, info = cv.split_calibration(trn, trn)
    assert info["used"] == "dedicated_calibration_blocks" and ca["y_high"].sum() >= 30 and len(ca) >= 0.15 * len(trn)
    assert set(tr["block"]).isdisjoint(set(ca["block"])) and len(tr) + len(ca) == len(trn)
    small = trn[trn["block"].isin(["b00", "b01"])]
    _, ca2, info2 = cv.split_calibration(small, small)
    assert ca2 is None and info2["used"] == "inner_validation_fallback"
