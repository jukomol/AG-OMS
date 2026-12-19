"""Fourth amendment: held-out runs read their own split's searched settings, and the temporal model keeps the TCN family."""
import json
from types import SimpleNamespace

from cabaccess.training.cv import tuned_hp


def test_own_split_settings_are_read(tmp_path):
    for key, params in (("B3", {"num_leaves": 9}), ("B5_tcn", {"d_model": 96, "depth": 3})):
        (tmp_path / key).mkdir()
        (tmp_path / key / "holdout_mevo_B.json").write_text(json.dumps({"best_params": params}))
    args = SimpleNamespace(tuned=True, tuned_fold="own", tune_root=str(tmp_path), prep="d1", encoder_family=None)
    assert tuned_hp("B3", "holdout_mevo_B", args)["num_leaves"] == 9
    hp = tuned_hp("B5", "holdout_mevo_B", args)
    assert hp["family"] == "tcn" and hp["d_model"] == 96 and hp["tune_key"] == "B5_tcn"


def test_missing_own_settings_stop_the_run(tmp_path):
    args = SimpleNamespace(tuned=True, tuned_fold="own", tune_root=str(tmp_path), prep="d1", encoder_family=None)
    try:
        tuned_hp("B3", "trainA", args)
    except FileNotFoundError:
        return
    raise AssertionError("a missing per-split search must stop the run")


def test_default_lookup_unchanged():
    args = SimpleNamespace(tuned=True, tuned_fold="0", tune_root=None, prep="d1", encoder_family=None)
    assert tuned_hp("B3", "holdout_mevo_B", args)["tune_key"] == "B3"
