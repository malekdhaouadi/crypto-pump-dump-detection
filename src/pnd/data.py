"""Binance klines download. Telegram data is a manual step."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import requests

from .config import DATA_RAW
from .utils import get_logger

BINANCE_REST = "https://api.binance.com/api/v3/klines"
KLINE_COLS = ["open_time", "open", "high", "low", "close", "volume",
              "close_time", "quote_volume", "trades",
              "taker_buy_base", "taker_buy_quote", "ignore"]
log = get_logger(__name__)


def _to_ms(date_str: str) -> int:
    return int(pd.Timestamp(date_str, tz="UTC").timestamp() * 1000)


def download_klines(symbol, interval="1h", start="2020-10-01",
                    end=None, limit=1000, pause=0.25):
    end_ms = _to_ms(end) if end else int(time.time() * 1000)
    cursor = _to_ms(start)
    rows = []
    while cursor < end_ms:
        params = {"symbol": symbol, "interval": interval,
                  "startTime": cursor, "endTime": end_ms, "limit": limit}
        r = requests.get(BINANCE_REST, params=params, timeout=30)
        if r.status_code == 429:
            time.sleep(5); continue
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows.extend(batch)
        cursor = batch[-1][0] + 1
        if len(batch) < limit:
            break
        time.sleep(pause)
    if not rows:
        return pd.DataFrame(columns=KLINE_COLS)
    df = pd.DataFrame(rows, columns=KLINE_COLS)
    df["open_time"]  = pd.to_datetime(df["open_time"],  unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
    for c in ("open", "high", "low", "close", "volume",
              "quote_volume", "taker_buy_base", "taker_buy_quote"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["trades"] = pd.to_numeric(df["trades"], errors="coerce").astype("Int64")
    df["symbol"] = symbol
    return df.drop(columns=["ignore"])


def cmd_klines(args):
    symbols = [ln.strip() for ln in Path(args.symbols_file).read_text().splitlines()
               if ln.strip() and not ln.startswith("#")]
    out_dir = DATA_RAW / "binance" / "klines"
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, sym in enumerate(symbols, 1):
        path = out_dir / f"{sym}_{args.interval}.parquet"
        if path.exists() and not args.force:
            log.info("[%d/%d] %s exists, skip", i, len(symbols), sym); continue
        log.info("[%d/%d] %s", i, len(symbols), sym)
        try:
            df = download_klines(sym, args.interval, args.start, args.end)
        except Exception as exc:
            log.error("failed %s: %s", sym, exc); continue
        if df.empty:
            log.warning("no data for %s", sym); continue
        df.to_parquet(path, index=False)
        log.info("  -> %d rows", len(df))


def main():
    p = argparse.ArgumentParser(prog="pnd.data")
    sub = p.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("klines")
    k.add_argument("--symbols-file", default="data/symbols.txt")
    k.add_argument("--interval", default="1h")
    k.add_argument("--start", default="2020-10-01")
    k.add_argument("--end", default=None)
    k.add_argument("--force", action="store_true")
    k.set_defaults(func=cmd_klines)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()