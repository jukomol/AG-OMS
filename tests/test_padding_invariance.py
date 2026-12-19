"""Every encoder (and the pooled model) must give the same output for a unit whether or not it is padded to a longer
batch length; otherwise out-of-fold predictions depend on which units share a batch."""
import pytest
import torch

from cabaccess.models.encoders import build_encoder
from cabaccess.models.heads import RiskModel

CFGS = {"tcn": {"d_model": 32, "n_blocks": 3, "kernel": 3, "dropout": 0.2}, "gru": {"d_model": 32, "n_layers": 1, "dropout": 0.2},
        "transformer": {"d_model": 32, "n_layers": 2, "n_heads": 4, "dropout": 0.2}, "b2": {"d_model": 32, "n_layers": 2, "n_heads": 4, "dropout": 0.2}}


@pytest.mark.parametrize("name", list(CFGS))
@pytest.mark.parametrize("pooling", ["attention", "mean"])
def test_padding_invariance(name, pooling):
    torch.manual_seed(0)
    enc = build_encoder(name, 20, CFGS[name]); m = RiskModel(enc, pooling, True).eval()
    x = torch.randn(1, 31, 20); pad0 = torch.zeros(1, 31, dtype=torch.bool)
    xp = torch.cat([x, torch.zeros(1, 100, 20)], 1); padp = torch.cat([pad0, torch.ones(1, 100, dtype=torch.bool)], 1)
    with torch.no_grad():
        h0, hp = enc(x, pad0), enc(xp, padp)[:, :31]
        assert (h0 - hp).abs().max().item() < 1e-4
        o0, op = m(x, pad0)["logit"], m(xp, padp)["logit"]
        assert (o0 - op).abs().item() < 1e-4
        # a second, longer unit in the batch must not change the first unit's output
        xb = torch.cat([xp, torch.randn(1, 131, 20)], 0); padb = torch.cat([padp, torch.zeros(1, 131, dtype=torch.bool)], 0)
        assert (m(xb, padb)["logit"][0] - o0.squeeze()).abs().item() < 1e-4
