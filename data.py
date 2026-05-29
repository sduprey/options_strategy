"""Fetch BTC daily spot and Deribit DVOL implied-vol index, with on-disk caching."""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

CACHE = Path(__file__).parent / "cache"
CACHE.mkdir(exist_ok=True)

DERIBIT_DVOL_URL = "https://www.deribit.com/api/v2/public/get_volatility_index_data"
DVOL_FIRST_DAY = dt.date(2021, 3, 24)


def _to_ms(d: dt.date) -> int:
    return int(dt.datetime(d.year, d.month, d.day).timestamp() * 1000)


def fetch_btc_spot(start: dt.date, end: dt.date) -> pd.Series:
    """Daily BTC-USD close from Yahoo. Returns Series indexed by date."""
    cache_path = CACHE / f"btc_spot_{start}_{end}.parquet"
    if cache_path.exists():
        return pd.read_parquet(cache_path)["close"]

    df = yf.download("BTC-USD", start=start, end=end, progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    out = df[["Close"]].rename(columns={"Close": "close"})
    out.index = pd.to_datetime(out.index).tz_localize(None).normalize()
    out.to_parquet(cache_path)
    return out["close"]


def fetch_dvol(start: dt.date, end: dt.date) -> pd.Series:
    """Daily Deribit BTC DVOL (annualized IV, in %). Returns Series indexed by date."""
    start = max(start, DVOL_FIRST_DAY)
    cache_path = CACHE / f"dvol_{start}_{end}.parquet"
    if cache_path.exists():
        return pd.read_parquet(cache_path)["dvol"]

    rows = []
    cursor = start
    chunk = dt.timedelta(days=180)
    while cursor < end:
        chunk_end = min(cursor + chunk, end)
        r = requests.get(
            DERIBIT_DVOL_URL,
            params={
                "currency": "BTC",
                "start_timestamp": _to_ms(cursor),
                "end_timestamp": _to_ms(chunk_end),
                "resolution": "1D",
            },
            timeout=30,
        )
        r.raise_for_status()
        rows.extend(r.json()["result"]["data"])
        cursor = chunk_end

    df = pd.DataFrame(rows, columns=["ts_ms", "open", "high", "low", "close"])
    df["date"] = pd.to_datetime(df["ts_ms"], unit="ms").dt.normalize()
    df = df.drop_duplicates("date").set_index("date").sort_index()
    out = df[["close"]].rename(columns={"close": "dvol"})
    out.to_parquet(cache_path)
    return out["dvol"]


def load_dataset(start: dt.date, end: dt.date) -> pd.DataFrame:
    """Joined daily BTC spot + DVOL. Drops days where either is missing."""
    spot = fetch_btc_spot(start, end)
    dvol = fetch_dvol(start, end)
    df = pd.concat([spot.rename("spot"), dvol.rename("dvol")], axis=1).dropna()
    df["iv"] = df["dvol"] / 100.0
    return df


if __name__ == "__main__":
    df = load_dataset(dt.date(2021, 3, 24), dt.date.today())
    print(df.head())
    print(df.tail())
    print(f"\n{len(df)} rows, IV range [{df['iv'].min():.2f}, {df['iv'].max():.2f}]")
