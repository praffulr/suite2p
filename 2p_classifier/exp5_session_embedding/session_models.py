"""Experiment 5, phase 1: whole-session encoders (one forward pass over a full recording day of one cell).

SessionEncoder
  1. stem: 3 InceptionTime modules at the full frame rate (kernels 39/19/9 + max-pool branch, 32 filters each,
     residual shortcut), GroupNorm instead of BatchNorm, so each session is normalized on its own and sessions of
     any length are processed one at a time without padding
  2. learned downsampling: two strided convolutions (kernel 8, stride 4) -> 16x fewer steps, about 1 token per second
     at 15.5 Hz, d channels
  3. context over the whole session (the only place where the session's parts interact):
       attn  2 transformer layers (4 heads, pre-norm), sinusoidal positions, padded tokens masked
       tcn   10 residual dilated convolutions (dilations 1-512, kernel 3): receptive field 2047 tokens (about 34 min)
       none  no context layer (control: equivalent to averaging local features)
  4. pooling over the session: attn (learned attention weights, masked) or mean (masked)
  5. head: dropout + linear -> one logit (> 0 = SST)
The embedding is the pooled d-dimensional vector before the head.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence


def _groups(c: int) -> int:
    return 8 if c % 8 == 0 else 1


class InceptionModuleGN(nn.Module):
    def __init__(self, cin: int, nf: int = 32, kernels=(39, 19, 9), bottleneck: int = 32):
        super().__init__()
        self.bottleneck = nn.Conv1d(cin, bottleneck, 1, bias=False) if cin > 1 else nn.Identity()
        cb = bottleneck if cin > 1 else cin
        self.convs = nn.ModuleList([nn.Conv1d(cb, nf, k, padding=k // 2, bias=False) for k in kernels])
        self.pool = nn.Sequential(nn.MaxPool1d(3, stride=1, padding=1), nn.Conv1d(cin, nf, 1, bias=False))
        c = nf * (len(kernels) + 1)
        self.norm = nn.GroupNorm(_groups(c), c)

    def forward(self, x):
        b = self.bottleneck(x)
        return F.relu(self.norm(torch.cat([c(b) for c in self.convs] + [self.pool(x)], 1)))


class Stem(nn.Module):
    """3 Inception modules with one residual shortcut, then 16x learned downsampling to d channels."""

    def __init__(self, cin: int, d: int, nf: int = 32):
        super().__init__()
        c = nf * 4
        self.mods = nn.Sequential(InceptionModuleGN(cin, nf), InceptionModuleGN(c, nf), InceptionModuleGN(c, nf))
        self.short = nn.Sequential(nn.Conv1d(cin, c, 1, bias=False), nn.GroupNorm(_groups(c), c))
        self.down = nn.Sequential(nn.Conv1d(c, d, 8, stride=4, padding=2), nn.GroupNorm(_groups(d), d), nn.ReLU(),
                                  nn.Conv1d(d, d, 8, stride=4, padding=2), nn.GroupNorm(_groups(d), d), nn.ReLU())

    def forward(self, x):                                       # (1, C, T) -> (1, d, ~T/16)
        return self.down(F.relu(self.mods(x) + self.short(x)))


class TCN(nn.Module):
    def __init__(self, d: int, n_blocks: int = 10, dropout: float = 0.1):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Sequential(nn.Conv1d(d, d, 3, dilation=2 ** i, padding=2 ** i),
                                                   nn.GroupNorm(_groups(d), d), nn.ReLU(), nn.Dropout(dropout))
                                     for i in range(n_blocks)])

    def forward(self, x):                                       # (1, d, L)
        for b in self.blocks:
            x = x + b(x)
        return x


def sinusoidal(n: int, d: int, device) -> torch.Tensor:
    pos = torch.arange(n, device=device, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, d, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / d))
    pe = torch.zeros(n, d, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class SessionEncoder(nn.Module):
    def __init__(self, cin: int, d: int = 64, context: str = "attn", pool: str = "attn", n_layers: int = 2,
                 n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert context in ("attn", "tcn", "none") and pool in ("attn", "mean")
        self.context, self.pool_kind, self.dim = context, pool, d
        self.stem = Stem(cin, d)
        if context == "attn":
            layer = nn.TransformerEncoderLayer(d, n_heads, dim_feedforward=2 * d, dropout=dropout, batch_first=True,
                                               norm_first=True)
            self.ctx = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        elif context == "tcn":
            self.ctx = TCN(d, dropout=dropout)
        if pool == "attn":
            self.score = nn.Sequential(nn.Linear(d, d // 2), nn.Tanh(), nn.Linear(d // 2, 1))
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(d, 1))

    def embed(self, xs: list[torch.Tensor]) -> torch.Tensor:
        """xs: list of (C, T_i) sessions -> (B, d)."""
        toks = []
        for x in xs:
            t = self.stem(x[None])                              # (1, d, L_i)
            if self.context == "tcn":
                t = self.ctx(t)
            toks.append(t[0].T)                                 # (L_i, d)
        lens = torch.tensor([len(t) for t in toks], device=toks[0].device)
        H = pad_sequence(toks, batch_first=True)                # (B, L, d)
        pad = torch.arange(H.shape[1], device=H.device)[None] >= lens[:, None]
        if self.context == "attn":
            H = self.ctx(H + sinusoidal(H.shape[1], self.dim, H.device)[None], src_key_padding_mask=pad)
        if self.pool_kind == "attn":
            w = self.score(H).squeeze(-1).masked_fill(pad, float("-inf")).softmax(1)
        else:
            w = (~pad).float() / lens[:, None]
        return (w[..., None] * H).sum(1)

    def forward(self, xs: list[torch.Tensor]) -> torch.Tensor:
        return self.head(self.embed(xs)).squeeze(-1)
