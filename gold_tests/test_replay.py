import json

import numpy as np
import pandas as pd
import pytest

from tradingagents.gold.benchmark import (
    paired_block_interval,
    portfolio_summary,
    score_predictions,
    walk_forward,
)
from tradingagents.gold.config import GoldConfig, gain_thresholds
from tradingagents.gold.evidence import evidence_item, save_new_json, select_evidence
from tradingagents.gold.forecast import chronological_split, forecast, probability_at
from tradingagents.gold.graph import GoldAgentsGraph, parse_report
from tradingagents.gold.outcomes import attach_features, mature_history
from tradingagents.gold.sentiment import extract_sentiment


def test_training_and_calibration_purge(episodes):
    current = episodes.iloc[-1].to_dict()
    known = mature_history(episodes, current["cutoff"])
    assert (
        pd.to_datetime(known["label_available_at"], utc=True) < pd.Timestamp(current["cutoff"])
    ).all()
    training, calibration = chronological_split(known)
    assert pd.to_datetime(training["label_available_at"], utc=True).max() < pd.Timestamp(
        calibration.iloc[0]["cutoff"]
    )
    assert set(training["date"]).isdisjoint(calibration["date"])


@pytest.mark.parametrize("model", ["empirical", "volatility", "logistic", "boosted"])
def test_forecast_monotone_exact_targets_and_future_poison(episodes, model):
    current = episodes.iloc[350].to_dict()
    result = forecast(episodes, current, gain_thresholds([0, 2.57]), model)
    values = [x["probability"] for x in result["probabilities"]]
    assert np.all(np.diff(values) <= 0)
    assert values[0] == 1
    assert 0 <= probability_at(result, 2.5) <= 1
    assert 0 <= probability_at(result, 2.57) <= 1
    poisoned = episodes.copy()
    unavailable = pd.to_datetime(poisoned["label_available_at"], utc=True) >= pd.Timestamp(
        current["cutoff"]
    )
    poisoned.loc[unavailable, ["max_gain", "max_return"]] = 1000000
    second = forecast(poisoned, current, gain_thresholds([0, 2.57]), model)
    assert result["probabilities"] == second["probabilities"]


def test_macro_revision_and_intraday_availability(episodes):
    current = episodes.iloc[:2]
    records = [
        {
            "name": "macro_rate",
            "value": 1,
            "observation_date": "2018-12-01",
            "available_at": "2019-01-01T10:00:00Z",
        },
        {
            "name": "macro_rate",
            "value": 2,
            "observation_date": "2018-12-01",
            "available_at": "2019-01-01T12:00:00Z",
        },
        {
            "name": "macro_rate",
            "value": 9,
            "observation_date": "2018-11-01",
            "available_at": "2019-01-02T10:00:00Z",
        },
    ]
    attached = attach_features(current, records)
    assert attached["macro_rate"].tolist() == [1, 2]


def test_evidence_cutoff_dedup_and_future_likes():
    item = evidence_item(
        "x",
        "social",
        "Gold price could rise",
        "https://example.org/1",
        "2026-01-02T09:00:00Z",
        "2026-01-02T10:00:00Z",
        "author",
    )
    item["likes"] = 100000
    duplicate = {**item, "url": "https://example.org/2"}
    future = {**item, "available_at": "2026-01-03T10:00:00Z", "text": "Gold rally"}
    selected = select_evidence([item, duplicate, future], "2026-01-02T11:00:00Z")
    assert len(selected) == 1
    assert "likes" not in selected[0]


class FakeLLM:
    provider, model = "fake", "offline-test"

    def invoke(self, instructions, prompt):
        body = json.loads(prompt)
        ids = [body["evidence"][0]["id"]] if body["evidence"] else ["numerical"]
        return {
            "text": json.dumps(
                {
                    "summary": "Review the evidence",
                    "drivers": [
                        {
                            "claim": "Evidence has been supplied",
                            "evidence_ids": ids,
                            "direction": "mixed",
                        }
                    ],
                    "uncertainties": ["Synthetic test"],
                }
            ),
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }


@pytest.mark.parametrize("mode", ["single", "multi", "no_review", "no_news", "no_social"])
def test_agents_cannot_replace_numerical_forecast(episodes, mode):
    current = episodes.iloc[-1].to_dict()
    config = GoldConfig()
    base = GoldAgentsGraph().run(episodes, current, [], config, 2.5)
    result = GoldAgentsGraph(FakeLLM(), mode, social=True).run(episodes, current, [], config, 2.5)
    assert result["forecast"] == base["forecast"]
    assert result["recommendation"] == "REVIEW"
    assert result["headline_market_gain_2_50"] >= result["headline_above_supplier_2_50"]
    assert bool(result["review"]) == (mode not in {"single", "no_review"})


def test_unknown_citation_or_probability_override_rejected():
    text = json.dumps(
        {
            "summary": "unsupported",
            "drivers": [{"claim": "x", "evidence_ids": ["unknown"], "direction": "up"}],
            "uncertainties": [],
        }
    )
    with pytest.raises(ValueError, match="unknown"):
        parse_report(text, {"numerical"})
    with pytest.raises(ValueError, match="schema"):
        parse_report(
            '{"summary":"x","drivers":[],"uncertainties":[],"probability":0.99}', {"numerical"}
        )


def test_run_archive_cannot_overwrite(tmp_path):
    path = tmp_path / "forecast.json"
    save_new_json(path, {"probability": 0.5})
    with pytest.raises(FileExistsError):
        save_new_json(path, {"probability": 1})


def test_benchmark_common_dates_and_fair_scoring(episodes):
    predictions, scores = walk_forward(
        episodes,
        ["empirical:technical", "volatility:technical"],
        stride=80,
        recommend_probability=0.5,
    )
    assert scores["comparable_dates"] > 0
    assert scores["skipped_dates"]
    assert scores["business"]["always_buy_on_evaluated_dates"]["lots"] == scores["comparable_dates"]
    with pytest.raises(ValueError, match="exactly"):
        score_predictions(predictions.iloc[1:])
    assert paired_block_interval(predictions, "volatility:technical")["block_calendar_days"] == 60


def test_overlapping_capital_is_not_10_percent_of_invoice():
    lots = [
        {
            "date": "2026-01-02",
            "end_date": "2026-01-31",
            "reference_price": 130,
            "premium": 2.5,
            "costs_per_gram": 0,
            "profit_per_gram": -2.5,
        },
        {
            "date": "2026-01-05",
            "end_date": "2026-02-03",
            "reference_price": 130,
            "premium": 2.5,
            "costs_per_gram": 0,
            "profit_per_gram": 1,
        },
    ]
    report = portfolio_summary(lots)
    assert report["peak_cash_after_advances_usd"] == 31
    assert report["peak_cash_before_new_advance_usd"] == 148
    assert report["total_profit_usd"] == -1.5


def test_sentiment_missing_evidence_is_not_neutral():
    result = extract_sentiment([], "2026-01-02T11:00:00Z", None)
    assert result["features"] == []
    assert result["status"] == "no_social_evidence"


def test_sentiment_relevance_author_caps_and_spam():
    records = [
        evidence_item(
            "x",
            "social",
            f"Gold opinion {i}",
            f"https://example.org/{i}",
            "2026-01-02T09:00:00Z",
            "2026-01-02T10:00:00Z",
            "same-author",
        )
        for i in range(4)
    ]

    class SentimentLLM:
        def invoke(self, instructions, prompt):
            posts = json.loads(prompt)["posts"]
            assert len(posts) == 2
            return {
                "text": json.dumps(
                    {
                        "posts": [
                            {"id": item["id"], "relevant": True, "score": 0.5, "spam": False}
                            for item in posts
                        ]
                    }
                )
            }

    result = extract_sentiment(records, "2026-01-02T11:00:00Z", SentimentLLM())
    features = {row["name"]: row["value"] for row in result["features"]}
    assert features["social_sentiment_1d"] == 0.5
    assert features["social_authors_1d"] == 1
