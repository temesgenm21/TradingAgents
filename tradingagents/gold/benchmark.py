"""Walk-forward comparisons on identical outcomes, with calendar-block uncertainty."""

from datetime import date, timedelta

import numpy as np
import pandas as pd

from .config import gain_thresholds
from .forecast import InsufficientHistory, forecast, probability_at


def score_predictions(predictions: pd.DataFrame) -> dict:
    required = {"date", "model", "gain", "probability", "outcome"}
    if predictions.empty or not required.issubset(predictions):
        raise ValueError("No comparable predictions to score")
    if predictions.duplicated(["date", "model", "gain"]).any():
        raise ValueError("Duplicate date/model/threshold predictions")
    if (
        not predictions["outcome"].isin([0, 1]).all()
        or not predictions["probability"].between(0, 1).all()
    ):
        raise ValueError("Invalid probabilities or outcomes")
    reference_keys = None
    reference_labels = None
    metrics, reliability = [], []
    for model, group in predictions.groupby("model", sort=True):
        ordered = group.sort_values(["date", "gain"])
        keys = list(zip(ordered["date"], ordered["gain"], strict=True))
        labels = ordered["outcome"].tolist()
        if reference_keys is not None and (keys != reference_keys or labels != reference_labels):
            raise ValueError("Models must share exactly the same dates, thresholds and labels")
        reference_keys, reference_labels = keys, labels
        for gain, rows in group.groupby("gain", sort=True):
            y = rows["outcome"].to_numpy(dtype=float)
            p = rows["probability"].to_numpy(dtype=float)
            clipped = np.clip(p, 1e-6, 1 - 1e-6)
            metrics.append(
                {
                    "model": model,
                    "gain": float(gain),
                    "count": len(rows),
                    "brier": float(np.mean((p - y) ** 2)),
                    "log_loss": float(
                        -np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped))
                    ),
                    "observed_rate": float(y.mean()),
                    "mean_probability": float(p.mean()),
                }
            )
            bins = np.minimum((p * 10).astype(int), 9)
            for bucket in np.unique(bins):
                selected = bins == bucket
                reliability.append(
                    {
                        "model": model,
                        "gain": float(gain),
                        "bin": int(bucket),
                        "count": int(selected.sum()),
                        "mean_probability": float(p[selected].mean()),
                        "observed_rate": float(y[selected].mean()),
                    }
                )
    return {
        "metrics": metrics,
        "reliability": reliability,
        "log_loss_clip": 1e-6,
        "comparable_dates": len(predictions["date"].unique()),
    }


def paired_block_interval(
    predictions: pd.DataFrame,
    model: str,
    baseline: str = "empirical:technical",
    block_days: int = 60,
    repeats: int = 500,
    seed: int = 0,
) -> dict:
    """Paired Brier difference, resampling contiguous calendar blocks.

    Average thresholds within each date first. A thousand threshold rows do
    not become a thousand independent observations. This is an approximate
    uncertainty diagnostic; blocks of 60 days are conservative for 30-day labels.
    """
    if block_days < 30 or repeats < 1:
        raise ValueError("Use blocks of at least 30 calendar days and positive repeats")
    frame = predictions.copy()
    frame["loss"] = (frame["probability"] - frame["outcome"]) ** 2
    daily = frame.groupby(["date", "model"])["loss"].mean().unstack("model")
    if model not in daily or baseline not in daily or daily[[model, baseline]].isna().any().any():
        raise ValueError("Paired interval needs both models on every date")
    difference = daily[model] - daily[baseline]
    stamps = pd.to_datetime(difference.index)
    # Complete moving calendar blocks; do not wrap the end onto the start.
    blocks = [
        difference.loc[
            (stamps >= start) & (stamps < start + pd.Timedelta(days=block_days))
        ].to_numpy()
        for start in stamps
        if start + pd.Timedelta(days=block_days - 1) <= stamps.max()
    ]
    estimate = float(difference.mean())
    if len(blocks) < 2:
        return {
            "model": model,
            "baseline": baseline,
            "mean_brier_difference": estimate,
            "interval": None,
            "reason": "Test period is too short for calendar-block uncertainty",
        }
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(repeats):
        samples = []
        while sum(len(part) for part in samples) < len(difference):
            samples.append(blocks[rng.integers(len(blocks))])
        means.append(float(np.concatenate(samples)[: len(difference)].mean()))
    return {
        "model": model,
        "baseline": baseline,
        "mean_brier_difference": estimate,
        "interval": [float(x) for x in np.quantile(means, [0.025, 0.975])],
        "block_calendar_days": block_days,
        "bootstrap_repeats": repeats,
        "interpretation": "Negative favors the candidate; approximate paired 95% interval",
    }


def portfolio_summary(lots: list[dict]) -> dict:
    """One gram per selected start; no independent compounding or invented NAV.

    Cash is modeled as released the day after the deadline. It is an explicit
    benchmark assumption, not a statement about an actual bank payment date.
    """
    if not lots:
        return {"lots": 0, "total_profit_usd": 0, "peak_cash_after_advances_usd": 0}
    entries, releases = {}, {}
    for lot in lots:
        start = date.fromisoformat(lot["date"])
        release = date.fromisoformat(lot["end_date"]) + timedelta(days=1)
        cash = 0.1 * lot["reference_price"] + lot["premium"] + lot["costs_per_gram"]
        entries.setdefault(start, []).append(lot)
        releases[release] = releases.get(release, 0) + cash
    tied, peak, peak_before_advance = 0, 0, 0
    for day in sorted(set(entries) | set(releases)):
        tied -= releases.get(day, 0)
        for lot in entries.get(day, []):
            purchase = lot["reference_price"] + lot["premium"] + lot["costs_per_gram"]
            peak_before_advance = max(peak_before_advance, tied + purchase)
            tied += 0.1 * lot["reference_price"] + lot["premium"] + lot["costs_per_gram"]
            peak = max(peak, tied)
    profits = [lot["profit_per_gram"] for lot in lots]
    return {
        "lots": len(lots),
        "total_profit_usd": float(sum(profits)),
        "mean_profit_per_gram": float(np.mean(profits)),
        "loss_rate": float(np.mean(np.array(profits) < 0)),
        "peak_cash_after_advances_usd": float(peak),
        "peak_cash_before_new_advance_usd": float(peak_before_advance),
        "maximum_single_purchase_cash_usd": float(
            max(x["reference_price"] + x["premium"] + x["costs_per_gram"] for x in lots)
        ),
        "capital_assumption": "One gram per entry; advance immediate; retained cash released before new purchases on D+30; commitments exclude cumulative realized P/L; no financing cost unless supplied",
    }


def walk_forward(
    episodes: pd.DataFrame,
    models: list[str],
    start: str | None = None,
    end: str | None = None,
    stride: int = 20,
    premium: float = 2.5,
    costs_per_gram: float = 0,
    recommend_probability: float | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Model specifications are empirical:technical, logistic:macro, etc."""
    if stride < 1 or premium < 0 or costs_per_gram < 0:
        raise ValueError("Invalid benchmark stride or purchasing costs")
    if recommend_probability is not None and not 0 <= recommend_probability <= 1:
        raise ValueError("Invalid recommendation threshold")
    if not models or len(models) != len(set(models)):
        raise ValueError("Specify unique benchmark models")
    specifications = []
    for value in models:
        model, _, features = value.partition(":")
        specifications.append((value, model, features or "technical"))
    candidates = episodes.sort_values("date")
    if start:
        candidates = candidates.loc[candidates["date"] >= start]
    if end:
        candidates = candidates.loc[candidates["date"] <= end]
    dates = candidates.loc[candidates["complete"]]
    thresholds = gain_thresholds([premium + costs_per_gram])
    rows, skipped, lot_results = [], [], {spec[0]: [] for spec in specifications}
    always_buy = []
    for _, current in dates.iloc[::stride].iterrows():
        forecasts = {}
        try:
            for name, model, features in specifications:
                forecasts[name] = forecast(episodes, current.to_dict(), thresholds, model, features)
        except InsufficientHistory as error:
            skipped.append({"date": current["date"], "reason": str(error)})
            continue  # Exclude from every model, never improve a model by selectively omitting hard dates.
        lot = {
            "date": current["date"],
            "end_date": current["end_date"],
            "reference_price": float(current["reference_price"]),
            "premium": premium,
            "costs_per_gram": costs_per_gram,
            "profit_per_gram": float(current["max_gain"] - premium - costs_per_gram),
        }
        always_buy.append(lot)
        for name, result in forecasts.items():
            for point in result["probabilities"]:
                gain, probability = point["gain_usd_per_gram"], point["probability"]
                rows.append(
                    {
                        "date": current["date"],
                        "model": name,
                        "gain": gain,
                        "probability": probability,
                        "outcome": int(current["max_gain"] >= gain),
                    }
                )
            if (
                recommend_probability is not None
                and probability_at(result, premium + costs_per_gram) >= recommend_probability
            ):
                lot_results[name].append(lot)
    predictions = pd.DataFrame(rows)
    scores = score_predictions(predictions)
    baseline = next(
        (name for name, model, _ in specifications if model == "empirical"), specifications[0][0]
    )
    scores["paired_brier_intervals"] = [
        paired_block_interval(predictions, name, baseline)
        for name, _, _ in specifications
        if name != baseline
    ]
    scores["business"] = {
        "always_buy_on_evaluated_dates": portfolio_summary(always_buy),
        "never_buy": portfolio_summary([]),
        "probability_rule": recommend_probability,
        "by_model": {name: portfolio_summary(lots) for name, lots in lot_results.items()}
        if recommend_probability is not None
        else None,
    }
    scores.update(
        skipped_dates=skipped,
        stride=stride,
        premium=premium,
        costs_per_gram=costs_per_gram,
        coverage={
            "start_dates_in_requested_range": len(candidates),
            "complete_windows": int(candidates["complete"].sum()),
            "incomplete_windows": int((~candidates["complete"]).sum()),
            "attempted_at_stride": len(dates.iloc[::stride]),
        },
        uncertainty_note="Overlapping windows are dependent. Model selection and policy thresholds must be frozen before the final test period.",
    )
    return predictions, scores
