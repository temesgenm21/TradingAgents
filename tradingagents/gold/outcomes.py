"""Labels and past-only technical features shared by every experiment."""

from datetime import date, datetime, time, timedelta

import numpy as np
import pandas as pd

from .config import GoldConfig

TECHNICAL_FEATURES = ["return_5", "return_20", "return_60", "volatility_20", "volatility_60"]


def make_episodes(snapshots: pd.DataFrame, config: GoldConfig) -> pd.DataFrame:
    if snapshots.empty:
        raise ValueError("No snapshots supplied")
    ordered = snapshots.sort_values("date").reset_index(drop=True)
    expected_dates = [
        day.isoformat()
        for day in config.eligible_dates(
            date.fromisoformat(ordered.iloc[0]["date"]),
            date.fromisoformat(ordered.iloc[-1]["date"]),
        )
    ]
    # External CSVs may omit a missing day entirely. Restore its gap before
    # computing trailing returns, so a 5-observation return cannot jump over it.
    ordered = ordered.set_index("date").reindex(expected_dates).rename_axis("date").reset_index()
    ordered["status"] = ordered["status"].fillna("missing")
    price = ordered["price"].where(ordered["status"].eq("ok"))
    log_return = np.log(price / price.shift(1))
    features = pd.DataFrame(index=ordered.index)
    for period in (5, 20, 60):
        # Missing observations are not filled to manufacture returns.
        features[f"return_{period}"] = price / price.shift(period) - 1
        features.loc[price.rolling(period + 1).count() < period + 1, f"return_{period}"] = np.nan
    for period in (20, 60):
        features[f"volatility_{period}"] = log_return.rolling(period).std(ddof=1)
    lookup = ordered.set_index("date")
    rows = []
    for index, snapshot in ordered.iterrows():
        if snapshot["status"] != "ok":
            continue
        start = date.fromisoformat(snapshot["date"])
        end = config.end_date(start)
        expected = [d.isoformat() for d in config.eligible_dates(start, end)]
        window = lookup.reindex(expected)
        complete = bool(window["status"].eq("ok").all())
        peak = float(window["price"].max()) if complete else np.nan
        # Conservative availability: after the entire calendar window, including weekends.
        available = datetime.combine(end + timedelta(days=1), time(), config.cutoff(start).tzinfo)
        row = {
            "date": start.isoformat(),
            "end_date": end.isoformat(),
            "cutoff": snapshot["cutoff"],
            "label_available_at": available.isoformat(),
            "reference_price": float(snapshot["price"]),
            "complete": complete,
            "expected_snapshots": len(expected),
            "observed_snapshots": int(window["status"].eq("ok").sum()),
            "max_gain": max(0, peak - snapshot["price"]) if complete else np.nan,
            "max_return": max(0, peak / snapshot["price"] - 1) if complete else np.nan,
        }
        row.update(features.loc[index].to_dict())
        rows.append(row)
    return pd.DataFrame(rows)


def mature_history(episodes: pd.DataFrame, cutoff: str) -> pd.DataFrame:
    """A training label must be fully observable before the prediction cutoff."""
    stamp = pd.Timestamp(cutoff)
    if stamp.tzinfo is None:
        raise ValueError("Decision cutoff requires an explicit timezone")
    available = pd.to_datetime(episodes["label_available_at"], utc=True)
    return episodes.loc[episodes["complete"] & (available < stamp)].copy()


def attach_features(episodes: pd.DataFrame, records: list[dict]) -> pd.DataFrame:
    """Attach macro/flow/social values using explicit historical availability.

    Records require name, value, observation_date, available_at. Revisions must
    keep their actual release timestamps; date-only vintage data must be lagged
    by the importer. A later revision of an old month cannot displace a newer month.
    """
    frame = episodes.copy()
    if not records:
        return frame
    values = pd.DataFrame(records)
    required = {"name", "value", "observation_date", "available_at"}
    if not required.issubset(values):
        raise ValueError(f"Feature records require {sorted(required)}")
    for stamp in values["available_at"]:
        if pd.Timestamp(stamp).tzinfo is None:
            raise ValueError("Feature availability needs a timezone")
    values["available_at"] = pd.to_datetime(values["available_at"], utc=True)
    values["observation_date"] = pd.to_datetime(values["observation_date"])
    values["value"] = pd.to_numeric(values["value"], errors="raise")
    if not np.isfinite(values["value"]).all():
        raise ValueError("Feature values must be finite")
    for name in sorted(values["name"].unique()):
        if not str(name).startswith(("macro_", "flow_", "news_", "social_")):
            raise ValueError("External feature names must start macro_, flow_, news_, or social_")
        frame[name] = np.nan
        series = values.loc[values["name"].eq(name)]
        for index, row in frame.iterrows():
            known = series.loc[
                (series["available_at"] <= pd.Timestamp(row["cutoff"]))
                & (series["observation_date"].dt.date <= date.fromisoformat(row["date"]))
            ]
            if not known.empty:
                latest = known.sort_values(["observation_date", "available_at"]).iloc[-1]
                frame.loc[index, name] = float(latest["value"])
    return frame
