"""Pooling and heads: gated-attention multiple-instance pooling (Ilse et al., 2018) or masked mean pooling over
frames, one logit for P(High), and auxiliary heads (three-class unit label; per-frame contact count 0–4; per-frame
engine-violation flag)."""

from __future__ import annotations

import torch
import torch.nn as nn


class AttentionPool(nn.Module):
    def __init__(self, d: int, d_attn: int = 64):
        super().__init__()
        self.V, self.U, self.w = nn.Linear(d, d_attn), nn.Linear(d, d_attn), nn.Linear(d_attn, 1)

    def forward(self, h: torch.Tensor, pad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:   # h [B, T, d] → pooled [B, d], attn [B, T]
        s = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))).squeeze(-1)
        s = s.masked_fill(pad, float("-inf"))
        a = torch.softmax(s, dim=1)
        a = torch.nan_to_num(a, nan=0.0)
        return torch.einsum("bt,btd->bd", a, h), a


class MeanPool(nn.Module):
    def forward(self, h: torch.Tensor, pad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m = (~pad).float()
        a = m / m.sum(1, keepdim=True).clamp_min(1.0)
        return torch.einsum("bt,btd->bd", a, h), a


class RiskModel(nn.Module):
    def __init__(self, encoder: nn.Module, pooling: str = "attention", aux: bool = True, dropout: float = 0.2):
        super().__init__()
        d = encoder.d_model
        self.encoder = encoder
        self.pool = AttentionPool(d) if pooling == "attention" else MeanPool()
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, 1))
        self.aux = aux
        if aux:
            self.head3 = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, 3))
            self.head_contact = nn.Linear(d, 5)
            self.head_viol = nn.Linear(d, 1)

    def forward(self, x: torch.Tensor, pad: torch.Tensor, mb: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        h = self.encoder(x, pad, mb=mb) if getattr(self.encoder, "needs_mb", False) else self.encoder(x, pad)                                                            # [B, T, d]
        z, attn = self.pool(h, pad)                                                         # [B, d], [B, T]
        out = {"logit": self.head(z).squeeze(-1), "attn": attn, "frame": h}
        if self.aux:
            out["logit3"] = self.head3(z)                                                   # [B, 3]
            out["contact"] = self.head_contact(h)                                           # [B, T, 5]
            out["viol"] = self.head_viol(h).squeeze(-1)                                     # [B, T]
        return out

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
