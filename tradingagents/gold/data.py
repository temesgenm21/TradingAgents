"""Import spot quotes and construct reproducible 14:00 observations."""

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .config import TROY_OUNCE_GRAMS, GoldConfig


def read_quotes(path: str | Path, source: str, unit: str, histdata: bool = False) -> pd.DataFrame:
    """Canonical CSV: timestamp,bid,ask. HistData tick CSV has no header.

    Require aware timestamps for canonical files. HistData's documented clock
    is fixed EST (UTC-5), including summer; it is not America/New_York.
    """
    if unit not in {"usd_per_oz", "usd_per_gram"}:
        raise ValueError("Specify usd_per_oz or usd_per_gram explicitly")
    if not source.strip():
        raise ValueError("A source identifier is required")
    if histdata:
        frame = pd.read_csv(path, header=None, names=["timestamp", "bid", "ask", "volume"])
        parsed = pd.to_datetime(frame["timestamp"], format="%Y%m%d %H%M%S%f")
        frame["timestamp"] = parsed.dt.tz_localize(timezone(timedelta(hours=-5))).dt.tz_convert(
            "UTC"
        )
    else:
        frame = pd.read_csv(path)
        for column in ("timestamp", "bid", "ask"):
            if column not in frame:
                raise ValueError(f"Missing quote column: {column}")
        for stamp in frame["timestamp"]:
            if datetime.fromisoformat(str(stamp).replace("Z", "+00:00")).tzinfo is None:
                raise ValueError("Canonical quotes need explicit UTC offsets")
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, format="mixed")
    for column in ("bid", "ask"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        if not np.isfinite(frame[column]).all() or (frame[column] <= 0).any():
            raise ValueError(f"{column} contains invalid prices")
        if unit == "usd_per_oz":
            frame[column] /= TROY_OUNCE_GRAMS
    if (frame["ask"] < frame["bid"]).any():
        raise ValueError("ask cannot be below bid")
    frame["source"] = source
    return frame.sort_values("timestamp", kind="stable").reset_index(drop=True)


def build_snapshots(
    quotes: pd.DataFrame, start: date, end: date, config: GoldConfig
) -> pd.DataFrame:
    """Never select a future quote or silently fill a missing weekday."""
    if end < start:
        raise ValueError("end precedes start")
    ordered = quotes.sort_values("timestamp", kind="stable").reset_index(drop=True)
    rows = []
    for day in config.eligible_dates(start, end):
        cutoff = pd.Timestamp(config.cutoff(day)).tz_convert("UTC")
        index = ordered["timestamp"].searchsorted(cutoff, side="right") - 1
        row = {
            "date": day.isoformat(),
            "cutoff": cutoff.isoformat(),
            "price": None,
            "status": "missing",
            "quote_time": None,
            "source": None,
            "quote": config.quote,
            "unit": "usd_per_gram",
        }
        if index >= 0:
            selected = ordered.iloc[index]
            age = (cutoff - selected["timestamp"]).total_seconds()
            row.update(quote_time=selected["timestamp"].isoformat(), source=selected["source"])
            row["status"] = "ok" if age <= config.max_staleness_seconds else "stale"
            if row["status"] == "ok":
                price = (
                    (selected["bid"] + selected["ask"]) / 2
                    if config.quote == "mid"
                    else selected[config.quote]
                )
                row["price"] = float(price)
        rows.append(row)
    return pd.DataFrame(
        rows, columns=["date", "cutoff", "price", "status", "quote_time", "source", "quote", "unit"]
    )


def read_snapshots(path: str | Path, config: GoldConfig) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"date", "cutoff", "price", "status", "quote_time", "source", "quote", "unit"}
    if not required.issubset(frame):
        raise ValueError(f"Missing snapshot columns: {sorted(required - set(frame))}")
    if frame["date"].duplicated().any():
        raise ValueError("Duplicate snapshot dates")
    if set(frame["unit"]) != {"usd_per_gram"} or set(frame["quote"]) != {config.quote}:
        raise ValueError("Snapshot units or quote convention differ from the run configuration")
    if not set(frame["status"]).issubset({"ok", "missing", "stale"}):
        raise ValueError("Unknown snapshot status")
    if frame.loc[frame["status"].eq("ok"), "source"].nunique() > 1:
        raise ValueError("Use one consistent spot-price source in a dataset")
    for row in frame.itertuples():
        day = date.fromisoformat(row.date)
        cutoff = pd.Timestamp(config.cutoff(day))
        if day not in config.eligible_dates(day, day) or pd.Timestamp(row.cutoff) != cutoff:
            raise ValueError(f"Invalid eligible cutoff for {row.date}")
        if row.status == "ok":
            if not np.isfinite(row.price) or row.price <= 0 or pd.isna(row.source):
                raise ValueError(f"Invalid price or provenance on {row.date}")
            age = (cutoff - pd.Timestamp(row.quote_time)).total_seconds()
            if not 0 <= age <= config.max_staleness_seconds:
                raise ValueError(f"Future or stale quote on {row.date}")
    return frame.sort_values("date").reset_index(drop=True)
