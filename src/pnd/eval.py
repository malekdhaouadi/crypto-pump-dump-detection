"""Ranking metrics and significance tests."""
from __future__ import annotations

import argparse

import numpy as np
from scipy import stats

from .utils import get_logger

log = get_logger(__name__)


def hr_at_k(scores, target_idx, k):
    k = min(k, len(scores))
    return float(target_idx in np.argsort(-scores)[:k])


def hr_at_k_many(events, k):
    return float(np.mean([hr_at_k(s, t, k) for s, t in events]))


def bootstrap_ci(values, n_boot=2000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    boots = np.array([rng.choice(arr, size=len(arr), replace=True).mean()
                      for _ in range(n_boot)])
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def mcnemar(hits_a, hits_b):
    a, b = np.asarray(hits_a, int), np.asarray(hits_b, int)
    n01 = int(((a == 0) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum())
    if n01 + n10 == 0:
        return {"stat": 0.0, "p_value": 1.0, "n01": n01, "n10": n10}
    res = stats.binomtest(n01, n01 + n10, 0.5)
    return {"stat": float(n01 - n10), "p_value": float(res.pvalue),
            "n01": n01, "n10": n10}


def cmd_figures(_):
    raise NotImplementedError("TODO")


def main():
    p = argparse.ArgumentParser(prog="pnd.eval")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("figures"); f.set_defaults(func=cmd_figures)
    args = p.parse_args(); args.func(args)


if __name__ == "__main__":
    main()