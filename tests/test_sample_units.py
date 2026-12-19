"""The pipeline on the 20 synthetic sample units (``data/sample/``, written by ``scripts/make_synthetic_sample.py``):
164 feature channels in every frame of every unit, the rule engine's facing-away alert and Eq. (7) score on the units
drawn facing away, the primary track when a second person is in view, the consensus masks of a fixed structure, and a
run time of a few minutes on a CPU. The sample is artificial, so these checks test the code, not the article's results."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
SAMPLE = REPO / "data" / "sample"


@pytest.fixture(scope="module")
def features(sample_run):
    feat = sample_run["work"] / "data" / "derived" / "features"
    return {"ch": json.loads((feat / "channels.json").read_text())["channels"], "z": np.load(feat / "frames.npz"),
            "summary": pd.read_parquet(feat / "clip_summary.parquet").set_index("uid"),
            "primary": pd.read_parquet(feat / "primary_selection.parquet")}


def test_sample_is_reproducible(tmp_path):
    subprocess.run([sys.executable, str(REPO / "scripts" / "make_synthetic_sample.py"), "--out", str(tmp_path / "s")], check=True, capture_output=True)
    for f in sorted(p for p in SAMPLE.rglob("*") if p.is_file()):
        g = tmp_path / "s" / f.relative_to(SAMPLE)
        if f.suffix == ".npz":
            a, b = np.load(f), np.load(g)
            assert a.files == b.files and all(np.array_equal(a[k], b[k]) for k in a.files), f.name
        else:
            assert f.read_bytes() == g.read_bytes(), f.name


def test_every_unit_has_164_channels(features):
    units = pd.read_csv(SAMPLE / "units.csv")
    assert len(features["ch"]) == 164
    for u in units.itertuples():
        X = features["z"][f"{u.uid}|X"]
        assert X.shape == (u.n_frames, 164), u.uid
        assert np.isfinite(X[features["z"][f"{u.uid}|valid"]]).all(), u.uid


def test_rule_engine_flags_the_units_drawn_facing_away(features):
    """Every high-risk unit faces away for most of the climb, so the rule engine's highest alert fires, and its Eq. (7)
    score (0.5 + 0.5 x the share of frames with that alert) is above that of every low-risk unit."""
    units = pd.read_csv(SAMPLE / "units.csv").set_index("uid")
    s = features["summary"]
    score = np.where(s["eng_any_high"].astype(bool), 0.5 + 0.5 * s["eng_high_frac"], 0.0)
    score = pd.Series(score, index=s.index)
    high, low = units.index[units["y_high"] == 1], units.index[units["y_high"] == 0]
    assert s.loc[high, "eng_any_high"].astype(bool).all()
    assert score[high].min() > score[low].max()


def test_primary_track_is_the_climber(features):
    p = features["primary"]
    for u in pd.read_csv(SAMPLE / "units.csv").itertuples():
        recs = [json.loads(line) for line in open(SAMPLE / "perception" / f"{u.sequence_id}.jsonl")]
        climber = recs[u.start_slot]["frame"]["persons"][0]["track_id"]
        assert p.loc[p["uid"] == u.uid, "track_id"].mode().iat[0] == climber, u.uid
    assert any(len(json.loads(open(SAMPLE / "perception" / f"{s}.jsonl").readline())["frame"]["persons"]) >= 2
               for s in pd.read_csv(SAMPLE / "units.csv")["sequence_id"])


def test_consensus_keeps_a_fixed_structure(sample_run):
    from cabaccess.features.geometry import mount_masks
    for cam in pd.read_csv(SAMPLE / "units.csv")["camera"].unique():
        m = mount_masks(cam)
        assert m["stairs"].any() and m["left_railing"].any() and m["right_railing"].any(), cam


def test_sample_run_is_fast_on_cpu(sample_run):
    assert sample_run["seconds"] < 300
    summary = json.loads((sample_run["work"] / "summary.json").read_text())
    assert set(summary["systems"]) == {"rule_engine", "gradient_boosting", "temporal_model"}
    assert summary["units"] == 20 and summary["high_risk_units"] == 6
