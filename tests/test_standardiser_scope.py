"""Standardiser scopes of the camera-adaptation variants: per-camera statistics for chosen channel groups, within-unit
z-scoring, mount mixing, and the pool fallback for an unknown camera."""
import numpy as np

from cabaccess.training.data import Standardiser, channel_index, channels


def _fake_frames(monkeypatch, X_by_uid):
    import cabaccess.training.data as d
    monkeypatch.setattr(d, "frames", lambda: {u: (X, np.ones(len(X), bool)) for u, X in X_by_uid.items()})


def test_standardiser_scope_unit_norm_and_mount_mix(monkeypatch, sample_run):
    rng = np.random.default_rng(0)
    D = channels()["D"]; idx, keep = channel_index(())
    Xa = rng.normal(0, 1, (40, D)).astype(np.float32); Xb = rng.normal(5, 2, (40, D)).astype(np.float32)
    _fake_frames(monkeypatch, {"a": Xa, "b": Xb})
    std = Standardiser(idx).fit(["a"])
    std.fit_per_camera(["a", "b"], {"a": "camA", "b": "camB"})
    std.set_scope(keep, norm_groups=["keypoints"], unit_groups=["context"])
    out = std(Xb, "b", valid=np.ones(40, bool))
    kp = std.norm_mask; ctx = std.unit_mask
    assert kp.sum() == 51 and ctx.sum() == 6 and not (kp & ctx).any()
    per_cam = (Xb - std.per_camera["camB"][0]) / std.per_camera["camB"][1]
    pool = (Xb - std.mean) / std.std
    assert np.allclose(out[:, kp], per_cam[:, kp], atol=1e-5)
    other = ~kp & ~ctx
    assert np.allclose(out[:, other], pool[:, other], atol=1e-5)
    assert np.allclose(out[:, ctx].mean(0), 0, atol=1e-4) and np.allclose(out[:, ctx].std(0), 1, atol=1e-2)
    # mount mixing: with probability 1 a training unit is standardised with another mount's statistics
    std.mix_cams, std.mix_p = ["camA"], 1.0
    mixed = std(Xb, "b", valid=np.ones(40, bool), rng=np.random.default_rng(1))
    per_a = (Xb - std.per_camera["camA"][0]) / std.per_camera["camA"][1]
    assert np.allclose(mixed[:, kp], per_a[:, kp], atol=1e-5)
    # unknown camera falls back to the pool statistics (inductive use on a held-out mount)
    std.mix_p = 0.0; std.camera_of["c"] = "camZ"
    assert np.allclose(std(Xb, "c")[:, kp], pool[:, kp], atol=1e-5)
