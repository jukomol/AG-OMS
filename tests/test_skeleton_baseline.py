"""Fifth amendment: the ST-GCN-style skeleton baseline reads its own searched settings, keeps padded frames at zero, and the held-out
stage refuses a second run."""
import json
import sys
from types import SimpleNamespace

import pytest
import torch

from cabaccess.models.encoders import build_encoder
from cabaccess.training.cv import tuned_hp


def test_stgcn_settings_are_read(tmp_path):
    (tmp_path / "stgcn").mkdir()
    (tmp_path / "stgcn" / "fold2.json").write_text(json.dumps({"best_params": {"d_model": 96, "depth": 2}}))
    (tmp_path / "stgcn" / "holdout_mevo_B.json").write_text(json.dumps({"best_params": {"d_model": 128, "depth": 4}}))
    p1 = tuned_hp("stgcn", "fold2", SimpleNamespace(tuned=True, tuned_fold="0", tune_root=str(tmp_path), prep="d1", encoder_family=None))
    own = tuned_hp("stgcn", "holdout_mevo_B", SimpleNamespace(tuned=True, tuned_fold="own", tune_root=str(tmp_path), prep="d1", encoder_family=None))
    assert p1["d_model"] == 96 and p1["tune_key"] == "stgcn" and "family" not in p1
    assert own["d_model"] == 128 and own["depth"] == 4


def test_stgcn_masks_padding():
    enc = build_encoder("stgcn", 51, {"d_model": 64, "n_blocks": 2, "kernel": 9, "dropout": 0.0})
    x = torch.randn(2, 30, 51); pad = torch.zeros(2, 30, dtype=torch.bool); pad[0, 20:] = True
    h = enc(x, pad)
    assert h.shape == (2, 30, 64) and float(h[0, 20:].detach().abs().sum()) == 0.0


def test_heldout_stage_refuses_second_run(tmp_path, monkeypatch):
    import cabaccess.evaluation.amendment5 as a5
    monkeypatch.setattr(a5, "TEST", tmp_path)                                               # an existing directory = already scored
    monkeypatch.setattr(sys, "argv", ["amendment5", "--stage", "heldout", "--approval", "x"])
    with pytest.raises(SystemExit):
        a5.main()
