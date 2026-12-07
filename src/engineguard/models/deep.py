"""Sequence models for RUL regression. Every model maps [batch, length, channels] -> [batch].

The architectures follow the families used on N-CMAPSS in the literature; the
exact layer sizes are ours and live in ``configs/benchmark.yaml``:

- ``mlp``: flattened window, the no-structure baseline.
- ``cnn``: stacked 1D convolutions over time, the family the N-CMAPSS dataset
  paper benchmarked (Arias Chao et al., 2021).
- ``bilstm``: bidirectional LSTM.
- ``dilated_glu``: dilated causal convolutions with gated linear units and
  residual skips, the ingredients of the PHM 2021 Data Challenge winner.
- ``transformer``: a small pre-norm transformer encoder.
"""

from __future__ import annotations

import torch
from torch import nn


def _head(d_in: int, hidden: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout),
                         nn.Linear(hidden, 1))


class MLP(nn.Module):
    def __init__(self, n_ch: int, length: int, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(n_ch * length, hidden), nn.ReLU(),
                                 nn.Dropout(dropout), _head(hidden, hidden // 2, dropout))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class CNN1D(nn.Module):
    def __init__(self, n_ch: int, length: int, filters: int = 10, kernel: int = 9,
                 layers: int = 4, fc: int = 100, dropout: float = 0.1):
        super().__init__()
        convs, c_in = [], n_ch
        for _ in range(layers):
            convs += [nn.Conv1d(c_in, filters, kernel, padding="same"), nn.Tanh()]
            c_in = filters
        self.convs = nn.Sequential(*convs)
        self.head = _head(filters * length, fc, dropout)

    def forward(self, x):
        h = self.convs(x.transpose(1, 2))           # [B, filters, L]
        return self.head(h.flatten(1)).squeeze(-1)


class BiLSTM(nn.Module):
    def __init__(self, n_ch: int, length: int, hidden: int = 64, layers: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(n_ch, hidden, num_layers=layers, batch_first=True,
                            bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.head = _head(2 * hidden, hidden, dropout)

    def forward(self, x):
        out, _ = self.lstm(x)                       # [B, L, 2H]
        return self.head(out[:, -1]).squeeze(-1)


class _GLUBlock(nn.Module):
    def __init__(self, ch: int, kernel: int, dilation: int, dropout: float):
        super().__init__()
        self.pad = (kernel - 1) * dilation          # left padding only: causal
        self.conv = nn.Conv1d(ch, 2 * ch, kernel, dilation=dilation)
        self.out = nn.Conv1d(ch, ch, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, h):
        z = self.conv(nn.functional.pad(h, (self.pad, 0)))
        z = nn.functional.glu(z, dim=1)
        return h + self.drop(self.out(z))


class DilatedGLU(nn.Module):
    def __init__(self, n_ch: int, length: int, channels: int = 64,
                 dilations: tuple[int, ...] = (1, 2, 4, 8, 16), kernel: int = 3,
                 dropout: float = 0.1):
        super().__init__()
        self.inp = nn.Conv1d(n_ch, channels, 1)
        self.blocks = nn.Sequential(*[_GLUBlock(channels, kernel, d, dropout) for d in dilations])
        self.head = _head(channels, channels, dropout)

    def forward(self, x):
        h = self.blocks(self.inp(x.transpose(1, 2)))  # [B, C, L]
        return self.head(h[:, :, -1]).squeeze(-1)


class TransformerRegressor(nn.Module):
    def __init__(self, n_ch: int, length: int, d_model: int = 64, heads: int = 4,
                 layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Linear(n_ch, d_model)
        self.pos = nn.Parameter(torch.zeros(1, length, d_model))
        layer = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = _head(d_model, d_model, dropout)

    def forward(self, x):
        h = self.encoder(self.proj(x) + self.pos)
        return self.head(self.norm(h.mean(1))).squeeze(-1)


ARCHITECTURES = {
    "mlp": MLP,
    "cnn": CNN1D,
    "bilstm": BiLSTM,
    "dilated_glu": DilatedGLU,
    "transformer": TransformerRegressor,
}


def build(arch: str, n_ch: int, length: int, **hparams) -> nn.Module:
    if arch not in ARCHITECTURES:
        raise KeyError(f"unknown architecture {arch!r}; choose from {sorted(ARCHITECTURES)}")
    if "dilations" in hparams:
        hparams["dilations"] = tuple(hparams["dilations"])
    return ARCHITECTURES[arch](n_ch, length, **hparams)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
