"""Ranking models: LR, RF, LightGBM + PyTorch sequence models."""
from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from .config import SEEDS
from .utils import get_logger, set_seed

log = get_logger(__name__)


def make_logreg(**kw):
    p = dict(max_iter=2000, class_weight="balanced", n_jobs=-1); p.update(kw)
    return LogisticRegression(**p)


def make_rf(**kw):
    p = dict(n_estimators=500, class_weight="balanced_subsample", n_jobs=-1, random_state=0)
    p.update(kw); return RandomForestClassifier(**p)


def make_lgbm(**kw):
    from lightgbm import LGBMClassifier
    p = dict(n_estimators=500, learning_rate=0.05, num_leaves=31,
             class_weight="balanced", n_jobs=-1)
    p.update(kw); return LGBMClassifier(**p)


class LSTMClassifier(nn.Module):
    def __init__(self, n_features, hidden=64, n_layers=1, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, n_layers, batch_first=True,
                            dropout=dropout if n_layers > 1 else 0.0)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


class GRUClassifier(nn.Module):
    def __init__(self, n_features, hidden=64, n_layers=1, dropout=0.1):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, n_layers, batch_first=True,
                          dropout=dropout if n_layers > 1 else 0.0)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1]).squeeze(-1)


class _Chomp1d(nn.Module):
    def __init__(self, chomp):
        super().__init__(); self.chomp = chomp
    def forward(self, x):
        return x[:, :, :-self.chomp] if self.chomp > 0 else x


class _TemporalBlock(nn.Module):
    def __init__(self, n_in, n_out, kernel, dilation):
        super().__init__()
        pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(n_in, n_out, kernel, padding=pad, dilation=dilation)
        self.chomp = _Chomp1d(pad); self.act = nn.ReLU()
        self.down = nn.Conv1d(n_in, n_out, 1) if n_in != n_out else nn.Identity()
    def forward(self, x):
        out = self.act(self.chomp(self.conv(x)))
        return self.act(out + self.down(x))


class TCNClassifier(nn.Module):
    def __init__(self, n_features, channels=64, kernel=3, dilations=(1, 2, 4, 8)):
        super().__init__()
        layers, n_in = [], n_features
        for d in dilations:
            layers.append(_TemporalBlock(n_in, channels, kernel, d)); n_in = channels
        self.net = nn.Sequential(*layers)
        self.head = nn.Linear(channels, 1)
    def forward(self, x):
        h = self.net(x.transpose(1, 2))
        return self.head(h[:, :, -1]).squeeze(-1)


class SNNClassifier(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        raise NotImplementedError("P5 - SNN reimplementation")


def cmd_run(args):
    for seed in args.seeds:
        set_seed(seed); log.info("seed %d", seed)
    raise NotImplementedError("TODO: training loop")


def main():
    p = argparse.ArgumentParser(prog="pnd.models")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    r.set_defaults(func=cmd_run)
    args = p.parse_args(); args.func(args)


if __name__ == "__main__":
    main()