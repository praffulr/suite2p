"""Experiment 6: a session encoder whose context layer is a bidirectional LSTM (one embedding per recording day).

LSTMSessionEncoder (input: one session, (C, T) with T = 12k-47k frames)
  1. light convolutional front end (CPU-affordable; replaces exp5's 128-channel Inception stem):
       Conv1d k 9 at the full frame rate, C -> 16, GroupNorm, ReLU
       Conv1d k 8 stride 4, 16 -> 32, GroupNorm, ReLU
       Conv1d k 8 stride 4, 32 -> d,  GroupNorm, ReLU          -> d x T/16 tokens (1 per 1.03 s, as in exp5)
     receptive field per token: 9 + 7 + 7*4 = 44 frames... see RECEPTIVE_FIELD below
  2. bidirectional LSTM over the tokens (packed, so padding of shorter sessions is skipped), hidden d/2 per
     direction -> d per token. This is the only place where different moments of the day interact.
  3. attention pooling (as exp5: linear d -> d/2, tanh, linear -> 1, masked softmax over tokens) -> d embedding
  4. head: dropout 0.2 + linear d -> 1 (> 0 = SST)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

# frames seen by one token: conv k9 (stride 1) -> k8 s4 -> k8 s4
RECEPTIVE_FIELD = 9 + (8 - 1) * 1 + (8 - 1) * 4


def _gn(c: int) -> nn.GroupNorm:
    return nn.GroupNorm(4 if c % 4 == 0 else 1, c)


class LSTMSessionEncoder(nn.Module):
    def __init__(self, cin: int, d: int = 32, stem: int = 16, layers: int = 1, dropout: float = 0.1):
        super().__init__()
        assert d % 2 == 0
        self.dim = d
        self.stem = nn.Sequential(
            nn.Conv1d(cin, stem, 9, padding=4), _gn(stem), nn.ReLU(),
            nn.Conv1d(stem, 32, 8, stride=4, padding=2), _gn(32), nn.ReLU(),
            nn.Conv1d(32, d, 8, stride=4, padding=2), _gn(d), nn.ReLU())
        self.lstm = nn.LSTM(d, d // 2, num_layers=layers, batch_first=True, bidirectional=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.score = nn.Sequential(nn.Linear(d, d // 2), nn.Tanh(), nn.Linear(d // 2, 1))
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(d, 1))

    def embed(self, xs: list[torch.Tensor]) -> torch.Tensor:
        """xs: list of (C, T_i) sessions -> (B, d)."""
        toks = [self.stem(x[None])[0].T for x in xs]                 # (L_i, d), each session normalized on its own
        lens = torch.tensor([len(t) for t in toks])
        H = pad_sequence(toks, batch_first=True)                     # (B, L, d)
        out, _ = self.lstm(pack_padded_sequence(H, lens, batch_first=True, enforce_sorted=False))
        H, _ = pad_packed_sequence(out, batch_first=True, total_length=H.shape[1])
        pad = torch.arange(H.shape[1], device=H.device)[None] >= lens.to(H.device)[:, None]
        w = self.score(H).squeeze(-1).masked_fill(pad, float("-inf")).softmax(1)
        return (w[..., None] * H).sum(1)

    def forward(self, xs: list[torch.Tensor]) -> torch.Tensor:
        return self.head(self.embed(xs)).squeeze(-1)
