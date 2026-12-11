"""Feature engineering at tau - 1h. Leakage guard is mandatory."""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .config import DATA_RAW, DATA_PROCESSED, FEATURE_LOOKBACK_DAYS
from .utils import get_logger

log = get_logger(__name__)


def returns(close, periods=1):
    return close.pct_change(periods)


def realized_vol(close, window=24):
    return close.pct_change().rolling(window).std()


def rsi(close, window=14):
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def volume_zscore(volume, window=24):
    mu = volume.rolling(window).mean()
    sd = volume.rolling(window).std()
    return (volume - mu) / sd.replace(0, np.nan)


def coin_features(klines, tau):
    cutoff = tau - pd.Timedelta("1h")
    hist = klines.loc[klines["open_time"] < cutoff].tail(24 * FEATURE_LOOKBACK_DAYS)
    if hist.empty:
        return pd.Series(dtype="float64")
    close = hist["close"]
    return pd.Series({
        "ret_1h":  returns(close, 1).iloc[-1],
        "ret_24h": returns(close, 24).iloc[-1],
        "vol_24h": realized_vol(close, 24).iloc[-1],
        "rsi_14":  rsi(close, 14).iloc[-1],
        "volz_24h": volume_zscore(hist["volume"], 24).iloc[-1],
        "quote_vol_24h": hist["quote_volume"].tail(24).sum(),
    })


def build_ranking_dataset(pumps):
    raise NotImplementedError("TODO: build the ranking dataset (cahier II.B.1)")


def cmd_build_ranking(_):
    path = DATA_RAW / "telegram" / "pumps.parquet"
    if not path.exists():
        raise SystemExit(f"{path} missing - see data/README.md")
    df = build_ranking_dataset(pd.read_parquet(path))
    out = DATA_PROCESSED / "ranking.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    log.info("wrote %s (%d rows)", out, len(df))


def main():
    p = argparse.ArgumentParser(prog="pnd.features")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-ranking")
    b.set_defaults(func=cmd_build_ranking)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()