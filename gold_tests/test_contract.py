from datetime import date

import pandas as pd
import pytest

from tradingagents.gold.business import Lot, purchase_economics
from tradingagents.gold.cli import demo_snapshots
from tradingagents.gold.config import TROY_OUNCE_GRAMS, GoldConfig, gain_thresholds
from tradingagents.gold.data import build_snapshots, read_quotes, read_snapshots
from tradingagents.gold.outcomes import make_episodes


def test_calendar_window_and_headline():
    config = GoldConfig()
    start = date(2026, 1, 2)
    assert config.end_date(start) == date(2026, 1, 31)  # Saturday still ends the window.
    assert len(config.eligible_dates(start, config.end_date(start))) == 21
    assert config.cutoff(start).utcoffset().total_seconds() == 10800
    assert len(gain_thresholds()) == 37
    assert 2.5 in gain_thresholds() and 2.57 in gain_thresholds([2.57])


def test_quote_cutoff_units_and_staleness(tmp_path):
    path = tmp_path / "ticks.csv"
    pd.DataFrame(
        [
            {
                "timestamp": "2026-01-02T10:59:59Z",
                "bid": 100 * TROY_OUNCE_GRAMS,
                "ask": 102 * TROY_OUNCE_GRAMS,
            },
            {
                "timestamp": "2026-01-02T11:00:01Z",
                "bid": 200 * TROY_OUNCE_GRAMS,
                "ask": 202 * TROY_OUNCE_GRAMS,
            },
        ]
    ).to_csv(path, index=False)
    quotes = read_quotes(path, "test", "usd_per_oz")
    snapshots = build_snapshots(quotes, date(2026, 1, 2), date(2026, 1, 5), GoldConfig())
    assert snapshots.iloc[0]["price"] == pytest.approx(101)
    assert snapshots.iloc[1]["status"] == "stale"
    assert pd.isna(snapshots.iloc[1]["price"])
    snapshots.to_csv(tmp_path / "snapshots.csv", index=False)
    assert len(read_snapshots(tmp_path / "snapshots.csv", GoldConfig())) == 2


def test_naive_quotes_rejected(tmp_path):
    path = tmp_path / "ticks.csv"
    path.write_text("timestamp,bid,ask\n2026-01-02T11:00:00,100,101\n")
    with pytest.raises(ValueError, match="explicit UTC"):
        read_quotes(path, "test", "usd_per_gram")


def test_histdata_fixed_est_in_summer(tmp_path):
    path = tmp_path / "ticks.csv"
    path.write_text("20260701 060000000,3100,3101,0\n")
    quote = read_quotes(path, "histdata", "usd_per_oz", histdata=True).iloc[0]
    assert quote["timestamp"] == pd.Timestamp("2026-07-01T11:00:00Z")


def test_missing_snapshot_is_incomplete_not_failure():
    config = GoldConfig()
    snapshots = demo_snapshots(config, 90)
    snapshots.loc[5, "status"] = "missing"
    snapshots.loc[5, "price"] = float("nan")
    episodes = make_episodes(snapshots, config)
    assert not episodes.iloc[0]["complete"]
    assert pd.isna(episodes.iloc[0]["max_gain"])
    assert episodes.iloc[10]["complete"]
    assert not episodes.iloc[-1]["complete"]


def test_peak_label_excludes_day_31():
    config = GoldConfig()
    snapshots = demo_snapshots(config, 60)
    snapshots["price"] = 130.0
    snapshots.loc[snapshots["date"].eq("2019-01-31"), "price"] = 1000  # Jan 1 window ends Jan 30.
    episodes = make_episodes(snapshots, config)
    assert episodes.iloc[0]["max_gain"] == 0
    assert episodes.iloc[1]["max_gain"] == 870


def test_omitted_weekday_breaks_features_and_labels():
    config = GoldConfig()
    snapshots = demo_snapshots(config, 90).drop(index=10)
    episodes = make_episodes(snapshots, config)
    assert not episodes.iloc[0]["complete"]
    after_gap = episodes.loc[episodes["date"].eq("2019-01-16")].iloc[0]
    assert pd.isna(after_gap["return_5"])


def test_whole_quantity_uplift_and_premium_loss():
    floor = purchase_economics(130, 2.5, costs_per_gram=0.2, grams=1000)
    assert floor["upfront_receipt_usd"] == 117000
    assert floor["net_profit_usd"] == -2700
    assert floor["cash_after_advance_usd"] == 15700
    high = purchase_economics(130, 2.5, costs_per_gram=0.2, grams=1000, peak_gain=10)
    assert high["final_receipt_usd"] == 23000
    assert high["net_profit_usd"] == 7300
    assert high["break_even_gain_usd_per_gram"] == 2.7


def test_lot_peak_never_resets_and_no_extra_days():
    config = GoldConfig()
    lot = Lot("a", date(2026, 1, 2), date(2026, 1, 3), 130, 2.5, 1000)
    high = lot.observe(date(2026, 1, 5), 140, config)
    low = high.observe(date(2026, 1, 6), 120, config)
    assert lot.peak_price == 0  # immutable input
    assert low.peak_price == 140
    assert low.end_date == date(2026, 1, 31)
    with pytest.raises(ValueError, match="outside"):
        low.observe(date(2026, 2, 2), 150, config)
    with pytest.raises(ValueError, match="eligible"):
        low.observe(date(2026, 1, 10), 150, config)
