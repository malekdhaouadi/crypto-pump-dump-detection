"""Event study + ARMA-GARCH (two-step) + CUSUM."""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import statsmodels.api as sm
from arch import arch_model

from .utils import get_logger

log = get_logger(__name__)


def fit_market_model(coin_ret, mkt_ret, pre_window=(-48, -1)):
    df = pd.concat([coin_ret, mkt_ret], axis=1, keys=["r", "m"]).dropna()
    est = df.iloc[pre_window[0]:pre_window[1]]
    res = sm.OLS(est["r"], sm.add_constant(est["m"])).fit()
    return float(res.params["const"]), float(res.params["m"])


def abnormal_returns(coin_ret, mkt_ret, alpha, beta, event_window=(-24, 24)):
    df = pd.concat([coin_ret, mkt_ret], axis=1, keys=["r", "m"]).dropna()
    win = df.iloc[event_window[0]:event_window[1]]
    return win["r"] - (alpha + beta * win["m"])


def caar(ar_matrix):
    return ar_matrix.mean(axis=0).cumsum()


def arma_garch(returns, p=1, q=1):
    r = returns.dropna() * 100
    arma = sm.tsa.ARIMA(r, order=(p, 0, q)).fit()
    resid = pd.Series(arma.resid, index=r.index).dropna()
    garch = arch_model(resid, vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
    return {"arma_params": arma.params.to_dict(),
            "garch_params": garch.params.to_dict(),
            "conditional_vol": garch.conditional_volatility,
            "resid": resid}


def cusum(resid, threshold=5.0):
    s = resid / resid.std()
    pos = s.cumsum().cummax() - s.cumsum()
    neg = s.cumsum() - s.cumsum().cummin()
    return ((pos > threshold) | (neg > threshold)).astype(int)


def cmd_run(_):
    raise NotImplementedError("TODO: wire to the pump table and klines")


def main():
    p = argparse.ArgumentParser(prog="pnd.eventstudy")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.set_defaults(func=cmd_run)
    args = p.parse_args(); args.func(args)


if __name__ == "__main__":
    main()