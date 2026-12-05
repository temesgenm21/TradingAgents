"""Numerical survival probabilities. Language models never supply these values."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import gain_thresholds
from .outcomes import TECHNICAL_FEATURES, mature_history


class InsufficientHistory(ValueError):
    pass


def feature_columns(history: pd.DataFrame, feature_set: str) -> list[str]:
    external = [c for c in history.columns if c.startswith(("macro_", "flow_", "news_", "social_"))]
    if feature_set == "technical":
        return TECHNICAL_FEATURES
    if feature_set == "macro":
        columns = [c for c in external if c.startswith("macro_")]
        if not columns:
            raise ValueError("macro comparison requires point-in-time macro feature records")
        return columns
    if feature_set == "combined":
        if not external:
            raise ValueError("combined comparison requires external feature records")
        return TECHNICAL_FEATURES + external
    if feature_set in {"no_news", "no_social"}:
        excluded = "news_" if feature_set == "no_news" else "social_"
        if not any(c.startswith(excluded) for c in external):
            raise ValueError(f"{feature_set} requires that feature family in the full comparison")
        return TECHNICAL_FEATURES + [c for c in external if not c.startswith(excluded)]
    raise ValueError(f"Unknown feature set: {feature_set}")


def chronological_split(history: pd.DataFrame, calibration_fraction: float = 0.25):
    """Remove training outcomes overlapping the first calibration decision."""
    ordered = history.sort_values("date")
    boundary = int(len(ordered) * (1 - calibration_fraction))
    calibration = ordered.iloc[boundary:]
    if calibration.empty:
        raise InsufficientHistory("No calibration dates")
    first_cutoff = pd.Timestamp(calibration.iloc[0]["cutoff"])
    training = ordered.iloc[:boundary]
    training = training.loc[pd.to_datetime(training["label_available_at"], utc=True) < first_cutoff]
    if len(training) < 80 or len(calibration) < 30:
        raise InsufficientHistory("Need at least 80 purged training and 30 calibration dates")
    return training, calibration


def threshold_examples(frame: pd.DataFrame, columns: list[str], thresholds: np.ndarray):
    features = frame[columns].to_numpy(dtype=float)
    count = len(thresholds)
    price = frame["reference_price"].to_numpy(dtype=float)
    relative_threshold = np.tile(thresholds, len(frame)) / np.repeat(price, count)
    matrix = np.column_stack([np.repeat(features, count, axis=0), relative_threshold])
    labels = (
        np.repeat(frame["max_gain"].to_numpy(dtype=float), count) >= np.tile(thresholds, len(frame))
    ).astype(int)
    return matrix, labels


def forecast(
    history: pd.DataFrame,
    current: dict,
    thresholds: list[float],
    model: str = "empirical",
    feature_set: str = "technical",
    min_history: int = 120,
) -> dict:
    if model not in {"empirical", "volatility", "logistic", "boosted"}:
        raise ValueError(f"Unknown numerical model: {model}")
    thresholds_array = np.asarray(sorted(set(thresholds)), dtype=float)
    if (
        not len(thresholds_array)
        or not np.isfinite(thresholds_array).all()
        or (thresholds_array < 0).any()
    ):
        raise ValueError("Thresholds must be finite and nonnegative")
    known = mature_history(history, current["cutoff"]).sort_values("date")
    if len(known) < min_history:
        raise InsufficientHistory(f"Only {len(known)} matured episodes; need {min_history}")
    reference = float(current["reference_price"])
    if not np.isfinite(reference) or reference <= 0:
        raise ValueError("Invalid current reference price")
    sample = known
    notes = []
    if model == "volatility":
        volatility = current.get("volatility_20", np.nan)
        candidates = known.dropna(subset=["volatility_20"])
        if not np.isfinite(volatility) or len(candidates) < 60:
            raise InsufficientHistory(
                "Volatility baseline requires 20-observation volatility history"
            )
        distance = (
            np.log(candidates["volatility_20"].clip(lower=1e-9)) - np.log(max(volatility, 1e-9))
        ).abs()
        sample = candidates.loc[distance.nsmallest(max(60, len(candidates) // 3)).index]
    # Normalized past maxima are scaled to today's price, avoiding a nominal-price regime mismatch.
    gains = sample["max_return"].to_numpy(dtype=float) * reference
    probabilities = np.mean(gains[:, None] >= thresholds_array[None, :], axis=0)
    calibration_dates = 0
    columns = []
    training_dates = len(sample)
    if model in {"logistic", "boosted"}:
        columns = feature_columns(known, feature_set)
        if not any(np.isfinite(current.get(c, np.nan)) for c in columns):
            raise InsufficientHistory("No usable current features")
        training, calibration = chronological_split(known)
        if not np.isfinite(training[columns].to_numpy(dtype=float)).any():
            raise InsufficientHistory("No observed training features for this comparison")
        # A fixed fit grid makes custom query thresholds independent of other queried thresholds.
        fit_grid = np.asarray(gain_thresholds())
        train_x, train_y = threshold_examples(training, columns, fit_grid)
        cal_x, cal_y = threshold_examples(calibration, columns, fit_grid)
        if len(np.unique(train_y)) < 2:
            raise InsufficientHistory("Training labels contain only one class")
        if model == "logistic":
            estimator = make_pipeline(
                SimpleImputer(add_indicator=False, keep_empty_features=True),
                StandardScaler(),
                LogisticRegression(C=0.1, max_iter=600, random_state=0),
            )
        else:
            estimator = make_pipeline(
                SimpleImputer(keep_empty_features=True),
                HistGradientBoostingClassifier(
                    max_iter=80,
                    max_leaf_nodes=8,
                    l2_regularization=5,
                    random_state=0,
                    early_stopping=False,
                    monotonic_cst=[0] * len(columns) + [-1],
                ),
            )
        estimator.fit(train_x, train_y)
        if model == "logistic" and estimator[-1].coef_[0, -1] > 0:
            raise ValueError(
                "Fitted logistic survival curve increases with the target; reject this fit"
            )
        calibrator = IsotonicRegression(increasing=True, out_of_bounds="clip")
        calibrator.fit(estimator.predict_proba(cal_x)[:, 1], cal_y)
        query = np.tile([current.get(c, np.nan) for c in columns], (len(thresholds_array), 1))
        query = np.column_stack([query, thresholds_array / reference])
        probabilities = calibrator.predict(estimator.predict_proba(query)[:, 1])
        training_dates, calibration_dates = len(training), len(calibration)
        notes.append("Pooled threshold calibration is fitted on a later, purged historical block.")
    probabilities[thresholds_array == 0] = 1
    if np.any(np.diff(probabilities) > 1e-10):
        raise ValueError("Nonmonotone survival probabilities")
    notes.append(
        "Historical windows overlap; sample count is not an independent-observation count."
    )
    if model in {"logistic", "boosted"}:
        notes.append(
            "Expected gain is the separate empirical full-distribution estimate, not the classifier's tail integral."
        )
    return {
        "model": model,
        "feature_set": feature_set,
        "features": columns,
        "cutoff": current["cutoff"],
        "reference_usd_per_gram": reference,
        "probabilities": [
            {"gain_usd_per_gram": float(g), "probability": float(p)}
            for g, p in zip(thresholds_array, probabilities, strict=True)
        ],
        "training_dates": training_dates,
        "calibration_dates": calibration_dates,
        "latest_training_label_available_at": known["label_available_at"].max(),
        "expected_gain_usd_per_gram": float(np.mean(gains)),
        "expected_gain_model": "volatility" if model == "volatility" else "empirical",
        "historical_gain_quantiles": {
            str(q): float(np.quantile(gains, q)) for q in (0.1, 0.5, 0.9)
        },
        "validation_status": "unvalidated_until_out_of_sample_evaluation",
        "notes": notes,
    }


def probability_at(result: dict, gain: float) -> float:
    for row in result["probabilities"]:
        if abs(row["gain_usd_per_gram"] - gain) < 1e-9:
            return row["probability"]
    raise ValueError(
        "Query the exact threshold when creating the forecast; do not round or interpolate"
    )
