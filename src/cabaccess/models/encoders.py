"""Temporal encoders over [B, T, D] frame features with a padding mask → [B, T, d]. Shapes are noted inline.

* ``TCN``: non-causal dilated residual 1-D convolutions (dilations 1, 2, 4, 8 …), receptive field ≈ 2·Σdilations·(k−1)+1 frames.
* ``GRUEncoder``: bidirectional GRU on packed sequences.
* ``TransformerEncoder``: pre-norm Transformer with sinusoidal positions and key-padding mask (the family of the episode Transformer of the last development stage; ``b2`` = its size).
* ``causal=True`` (TCN / Transformer) for the precursor-forecasting variant.
* ``STGCN``: ST-GCN-style skeleton encoder (Yan et al., 2018) on the 17 keypoints only (fifth amendment, exploratory): spatial
  graph convolution over the COCO-17 skeleton (self / inward / outward partitions, learnable edge importance) followed
  by a temporal convolution, residual blocks; joints averaged per frame → [B, T, d].
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TCN(nn.Module):
    def __init__(self, in_dim: int, d_model: int = 96, n_blocks: int = 4, kernel: int = 3, dropout: float = 0.2, causal: bool = False):
        super().__init__()
        self.inp = nn.Linear(in_dim, d_model)
        self.blocks = nn.ModuleList()
        self.causal, self.kernel = causal, kernel
        for b in range(n_blocks):
            dil = 2 ** b
            self.blocks.append(nn.ModuleDict({"conv1": nn.Conv1d(d_model, d_model, kernel, dilation=dil), "conv2": nn.Conv1d(d_model, d_model, kernel, dilation=dil),
                                              "norm": nn.LayerNorm(d_model), "drop": nn.Dropout(dropout)}))
        self.dils = [2 ** b for b in range(n_blocks)]
        self.out_norm = nn.LayerNorm(d_model)
        self.d_model = d_model

    def _conv(self, conv: nn.Conv1d, h: torch.Tensor, dil: int) -> torch.Tensor:           # h: [B, d, T]
        pad = dil * (self.kernel - 1)
        h = F.pad(h, (pad, 0)) if self.causal else F.pad(h, (pad // 2, pad - pad // 2))
        return conv(h)

    def forward(self, x: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:                 # x: [B, T, D], pad: [B, T] True where padded
        keep = (~pad).float().unsqueeze(-1)                                                 # [B, T, 1]
        h = self.inp(x) * keep                                                              # [B, T, d]
        for blk, dil in zip(self.blocks, self.dils):
            r = h
            z = h.transpose(1, 2)                                                           # [B, d, T]
            z = F.gelu(self._conv(blk["conv1"], z, dil)) * keep.transpose(1, 2)              # masked between the convolutions: padded positions must stay zero
            z = blk["drop"](z)
            z = self._conv(blk["conv2"], z, dil).transpose(1, 2)                            # [B, T, d]
            h = blk["norm"](r + z) * keep
        return self.out_norm(h) * keep


class GRUEncoder(nn.Module):
    def __init__(self, in_dim: int, d_model: int = 64, n_layers: int = 1, dropout: float = 0.2, causal: bool = False):
        super().__init__()
        self.inp = nn.Linear(in_dim, d_model)
        self.gru = nn.GRU(d_model, d_model, num_layers=n_layers, batch_first=True, bidirectional=not causal, dropout=dropout if n_layers > 1 else 0.0)
        self.proj = nn.Linear(d_model * (1 if causal else 2), d_model)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.d_model = d_model

    def forward(self, x: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        lengths = (~pad).sum(1).clamp_min(1).cpu()
        h = self.drop(F.gelu(self.inp(x)))                                                  # [B, T, d]
        packed = nn.utils.rnn.pack_padded_sequence(h, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])   # [B, T, 2d]
        return self.norm(self.proj(out)) * (~pad).float().unsqueeze(-1)


class SinusoidalPE(nn.Module):
    def __init__(self, d: int, max_len: int = 4096):
        super().__init__()
        pe = torch.zeros(max_len, d); pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[: x.shape[1]].unsqueeze(0)


class TransformerEncoder(nn.Module):
    def __init__(self, in_dim: int, d_model: int = 96, n_layers: int = 2, n_heads: int = 4, dropout: float = 0.2, causal: bool = False):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, d_model), nn.LayerNorm(d_model))
        self.pe = SinusoidalPE(d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout, batch_first=True, norm_first=True, activation="gelu")
        self.layers = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.causal, self.d_model = causal, d_model

    def forward(self, x: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        h = self.pe(self.inp(x))                                                            # [B, T, d]
        mask = torch.triu(torch.ones(x.shape[1], x.shape[1], dtype=torch.bool, device=x.device), 1) if self.causal else None
        pad = pad.clone()
        pad[:, 0] = False                                                                   # never mask every key of a row
        h = self.layers(h, mask=mask, src_key_padding_mask=pad)
        return self.norm(h) * (~pad).float().unsqueeze(-1)


COCO_INWARD = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 5), (12, 6), (9, 7), (7, 5), (10, 8), (8, 6), (5, 0), (6, 0), (1, 0), (3, 1), (2, 0), (4, 2)]   # child → parent, centre = nose (COCO-17 layout of common ST-GCN implementations)


def coco_spatial_graph() -> torch.Tensor:
    """[3, 17, 17] adjacency: self links, inward and outward edges, each column-normalized by in-degree (spatial partitioning)."""
    def mat(edges):
        A = torch.zeros(17, 17)
        for i, j in edges:
            A[j, i] = 1.0
        return A

    def norm(A):
        d = A.sum(0)
        return A @ torch.diag(torch.where(d > 0, 1.0 / d.clamp_min(1e-9), torch.zeros_like(d)))
    return torch.stack([mat([(i, i) for i in range(17)]), norm(mat(COCO_INWARD)), norm(mat([(j, i) for i, j in COCO_INWARD]))])


class STGCN(nn.Module):
    """Input channels: the keypoint group in feature-layer order, 17 (x, y) pairs then 17 confidences (51 channels).
    Layer normalization over channels replaces batch normalization because sequences are padded."""

    def __init__(self, in_dim: int, d_model: int = 64, n_blocks: int = 3, kernel: int = 9, dropout: float = 0.2, causal: bool = False):
        super().__init__()
        assert in_dim == 51, f"STGCN expects the 51 keypoint channels, got {in_dim}"
        assert not causal, "STGCN: causal variant not implemented"
        self.register_buffer("A", coco_spatial_graph())
        self.blocks = nn.ModuleList()
        c_in = 3
        for _ in range(n_blocks):
            self.blocks.append(nn.ModuleDict({"gcn": nn.Conv2d(c_in, d_model * 3, 1), "imp": nn.ParameterList([nn.Parameter(torch.ones(3, 17, 17))]),
                                              "n1": nn.LayerNorm(d_model), "tcn": nn.Conv2d(d_model, d_model, (kernel, 1), padding=(kernel // 2, 0)),
                                              "n2": nn.LayerNorm(d_model), "drop": nn.Dropout(dropout),
                                              "res": nn.Conv2d(c_in, d_model, 1) if c_in != d_model else nn.Identity()}))
            c_in = d_model
        self.d_model = d_model

    @staticmethod
    def _ln(norm: nn.LayerNorm, h: torch.Tensor) -> torch.Tensor:                          # h: [B, C, T, V], normalized over C
        return norm(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

    def forward(self, x: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:                 # x: [B, T, 51], pad: [B, T]
        B, T, _ = x.shape
        keep = (~pad).float().view(B, 1, T, 1)                                              # [B, 1, T, 1]
        xy = x[..., :34].reshape(B, T, 17, 2); conf = x[..., 34:51].unsqueeze(-1)          # [B, T, 17, 2], [B, T, 17, 1]
        h = torch.cat([xy, conf], -1).permute(0, 3, 1, 2) * keep                           # [B, 3, T, 17]
        for blk in self.blocks:
            r = blk["res"](h)
            z = blk["gcn"](h).view(B, 3, -1, T, 17)                                         # [B, K=3, d, T, V]
            z = torch.einsum("bkctv,kvw->bctw", z, self.A * blk["imp"][0])                  # [B, d, T, V]
            z = F.relu(self._ln(blk["n1"], z)) * keep
            z = blk["drop"](self._ln(blk["n2"], blk["tcn"](z)))
            h = F.relu(z + r) * keep                                                        # padded frames stay zero
        return h.mean(-1).transpose(1, 2)                                                   # [B, T, d] (joints averaged)


def build_encoder(name: str, in_dim: int, cfg: dict, causal: bool = False) -> nn.Module:
    c = dict(cfg)
    if name.startswith("motionbert"):
        from cabaccess.models.motionbert_model import MotionBERTEncoder
        m = MotionBERTEncoder(in_dim, causal=causal, **c)
        m.needs_mb = True
        return m
    if name == "tcn":
        return TCN(in_dim, causal=causal, **c)
    if name == "gru":
        return GRUEncoder(in_dim, causal=causal, **c)
    if name == "stgcn":
        return STGCN(in_dim, causal=causal, **c)
    if name in ("transformer", "b2"):
        return TransformerEncoder(in_dim, causal=causal, **c)
    raise KeyError(name)
