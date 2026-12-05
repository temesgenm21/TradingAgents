"""Run with python -m tradingagents.gold.cli; the demo needs no keys or downloads."""

import argparse
import hashlib
import json
import subprocess
from datetime import UTC, date, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from .benchmark import score_predictions, walk_forward
from .config import GoldConfig
from .data import build_snapshots, read_quotes, read_snapshots
from .evidence import aware_time, load_records, save_new_json
from .graph import GoldAgentsGraph
from .llm import GoldLLM
from .outcomes import attach_features, make_episodes


def manifest(paths: list[str | None], config: GoldConfig) -> dict:
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parents[2],
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        revision = "unknown"
    return {
        "created_at": datetime.now(UTC).isoformat(),
        "git_revision": revision,
        "inputs": [
            {
                "filename": Path(path).name,
                "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            }
            for path in paths
            if path
        ],
        "config": config.to_dict(),
        "package_versions": {
            name: version(name)
            for name in ("numpy", "pandas", "scikit-learn", "langgraph", "langchain-openai")
        },
    }


def demo_snapshots(config: GoldConfig, count: int = 1100) -> pd.DataFrame:
    """Clearly synthetic data to verify plumbing, never evidence of profitability."""
    rng = np.random.default_rng(71)
    days = pd.bdate_range("2019-01-01", periods=count)
    prices = 60 * np.exp(np.cumsum(rng.normal(0.0002, 0.009, len(days))))
    rows = []
    for day, price in zip(days, prices, strict=True):
        stamp = config.cutoff(day.date()).astimezone(UTC).isoformat()
        rows.append(
            {
                "date": day.date().isoformat(),
                "cutoff": stamp,
                "quote_time": stamp,
                "price": float(price),
                "status": "ok",
                "source": "SYNTHETIC_DEMO",
                "quote": config.quote,
                "unit": "usd_per_gram",
            }
        )
    return pd.DataFrame(rows)


def config_from_args(args) -> GoldConfig:
    if args.config:
        return GoldConfig(**json.loads(Path(args.config).read_text()))
    return GoldConfig(quote=args.quote)


def llm_from_args(args):
    if not args.provider or not args.llm_model:
        raise ValueError("Select --provider openrouter|codex and an explicit --llm-model")
    return GoldLLM(args.provider, args.llm_model, args.codex_auth_file)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    demo = subparsers.add_parser(
        "demo", help="Offline synthetic forecast and walk-forward smoke benchmark"
    )
    demo.add_argument("--out", required=True, help="A new output directory")
    snapshots = subparsers.add_parser(
        "snapshots", help="Normalize canonical or HistData tick quotes"
    )
    snapshots.add_argument("--input", required=True)
    snapshots.add_argument("--source", required=True)
    snapshots.add_argument("--unit", choices=["usd_per_oz", "usd_per_gram"], required=True)
    snapshots.add_argument("--histdata", action="store_true")
    snapshots.add_argument("--start", required=True)
    snapshots.add_argument("--end", required=True)
    snapshots.add_argument("--out", required=True)
    forecast_parser = subparsers.add_parser("forecast", help="Predict for a new buying-date window")
    benchmark = subparsers.add_parser("benchmark", help="Chronological numerical model comparison")
    labels = subparsers.add_parser("labels", help="Inspect labels and incomplete windows")
    for command in (forecast_parser, benchmark, labels):
        command.add_argument("--snapshots", required=True)
        command.add_argument("--features", help="Point-in-time feature JSONL")
        command.add_argument("--out", required=True)
    for command in (snapshots, forecast_parser, benchmark, labels):
        command.add_argument("--config", help="GoldConfig JSON; overrides --quote")
        command.add_argument("--quote", choices=["bid", "ask", "mid"], default="mid")
    for command in (forecast_parser, benchmark):
        command.add_argument("--premium", type=float, required=True)
        command.add_argument("--costs-per-gram", type=float, default=0)
        command.add_argument("--recommend-probability", type=float)
    forecast_parser.add_argument("--date", required=True)
    forecast_parser.add_argument(
        "--model", choices=["empirical", "volatility", "logistic", "boosted"], default="empirical"
    )
    forecast_parser.add_argument(
        "--feature-set",
        choices=["technical", "macro", "combined", "no_news", "no_social"],
        default="technical",
    )
    forecast_parser.add_argument(
        "--mode",
        choices=["numeric", "single", "multi", "no_review", "no_news", "no_social"],
        default="numeric",
    )
    forecast_parser.add_argument("--evidence", help="Frozen evidence JSONL")
    forecast_parser.add_argument("--social", action="store_true")
    forecast_parser.add_argument(
        "--replay", action="store_true", help="Explicitly mark a retrospective reconstruction"
    )
    forecast_parser.add_argument("--grams", type=float, default=1)
    forecast_parser.add_argument("--threshold", type=float, action="append")
    benchmark.add_argument(
        "--models",
        nargs="+",
        default=[
            "empirical:technical",
            "volatility:technical",
            "logistic:technical",
            "boosted:technical",
        ],
    )
    benchmark.add_argument("--start")
    benchmark.add_argument("--end")
    benchmark.add_argument(
        "--stride", type=int, default=20, help="Use 1 for evaluation on every eligible buying date"
    )
    score = subparsers.add_parser("score", help="Score frozen prediction CSVs on matching dates")
    score.add_argument("--input", required=True)
    score.add_argument("--out", required=True)
    models = subparsers.add_parser("models", help="Fetch a live model catalog; no inference")
    sentiment = subparsers.add_parser(
        "sentiment", help="Extract candidate social features from an as-of archive"
    )
    sentiment.add_argument("--evidence", required=True)
    sentiment.add_argument("--cutoff", required=True)
    sentiment.add_argument("--replay", action="store_true")
    sentiment.add_argument("--out", required=True)
    for command in (forecast_parser, models, sentiment):
        command.add_argument("--provider", choices=["openrouter", "codex"])
        command.add_argument("--llm-model")
        command.add_argument(
            "--codex-auth-file", help="Existing OAuth auth.json; never copied into run artifacts"
        )
    collect = subparsers.add_parser(
        "collect", help="Explicit opt-in data collection; never invoked by replay"
    )
    collect.add_argument("source", choices=["rss", "gdelt", "x", "reddit", "fred"])
    collect.add_argument("--url")
    collect.add_argument("--name", default="publisher")
    collect.add_argument("--kind", choices=["macro", "flows", "news"], default="news")
    collect.add_argument("--query")
    collect.add_argument("--subreddit", default="Gold")
    collect.add_argument("--series")
    collect.add_argument("--vintage")
    collect.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    if args.command == "demo":
        output = Path(args.out)
        output.mkdir(parents=True, exist_ok=False)
        config = GoldConfig()
        frame = demo_snapshots(config)
        frame.to_csv(output / "synthetic_snapshots.csv", index=False)
        episodes = make_episodes(frame, config)
        current = episodes.iloc[-1].to_dict()
        report = GoldAgentsGraph().run(episodes, current, [], config, premium=2.5)
        report["data_status"] = "SYNTHETIC_DEMO_NOT_A_MARKET_FORECAST"
        save_new_json(output / "forecast.json", report)
        predictions, scores = walk_forward(
            episodes,
            [
                "empirical:technical",
                "volatility:technical",
                "logistic:technical",
                "boosted:technical",
            ],
            stride=100,
            recommend_probability=0.6,
        )
        scores["data_status"] = "SYNTHETIC_SMOKE_TEST_NOT_PERFORMANCE_EVIDENCE"
        predictions.to_csv(output / "predictions.csv", index=False)
        save_new_json(output / "benchmark.json", scores)
        print(f"Synthetic demo complete: {output.resolve()}")
        return
    if args.command == "models":
        if not args.provider:
            parser.error("models requires --provider")
        for name in GoldLLM(args.provider, "catalog-only", args.codex_auth_file).models():
            print(name)
        return
    if args.command == "score":
        save_new_json(args.out, score_predictions(pd.read_csv(args.input)))
        return
    if args.command == "sentiment":
        from .sentiment import extract_sentiment

        if aware_time(args.cutoff) > datetime.now(UTC):
            raise ValueError("Sentiment cutoff cannot be in the future")
        report = extract_sentiment(load_records(args.evidence), args.cutoff, llm_from_args(args))
        created = datetime.now(UTC).isoformat()
        report["created_at"] = created
        report["run_kind"] = (
            "historical_reconstruction" if args.replay else "prospective_collection"
        )
        for feature in report["features"]:
            feature["reconstructed"] = args.replay
            feature["extractor_provider"] = args.provider
            feature["extractor_model"] = args.llm_model
            feature["computed_at"] = created
            if not args.replay:
                # A classification completed now was not available at its earlier evidence cutoff.
                feature["available_at"] = created
        save_new_json(args.out, report)
        print(
            "Feature records are in the report's features array; retain provenance when combining JSONL archives."
        )
        return
    if args.command == "collect":
        from .sources import collect_fred, collect_gdelt, collect_reddit, collect_rss, collect_x

        destination = Path(args.out)
        if destination.exists():
            raise FileExistsError(destination)
        if args.source == "rss":
            if not args.url:
                parser.error("rss requires --url")
            records = collect_rss(args.url, args.name, args.kind)
        elif args.source == "gdelt":
            records = collect_gdelt(args.query) if args.query else collect_gdelt()
        elif args.source == "x":
            records = collect_x(args.query) if args.query else collect_x()
        elif args.source == "reddit":
            records = collect_reddit(args.subreddit)
        else:
            if not args.series or not args.vintage:
                parser.error("fred requires --series and --vintage")
            records = collect_fred(args.series, args.vintage)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("x") as stream:
            for record in records:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
        print(f"Archived {len(records)} records to {destination}")
        return

    config = config_from_args(args)
    destination = Path(args.out)
    if destination.exists():
        raise FileExistsError(destination)
    if args.command == "snapshots":
        quotes = read_quotes(args.input, args.source, args.unit, args.histdata)
        frame = build_snapshots(
            quotes, date.fromisoformat(args.start), date.fromisoformat(args.end), config
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(destination, index=False)
        save_new_json(str(destination) + ".manifest.json", manifest([args.input], config))
        print(frame["status"].value_counts().to_string())
        return
    frame = read_snapshots(args.snapshots, config)
    episodes = attach_features(make_episodes(frame, config), load_records(args.features))
    if args.command == "labels":
        destination.parent.mkdir(parents=True, exist_ok=True)
        episodes.to_csv(destination, index=False)
        return
    if args.command == "benchmark":
        predictions, report = walk_forward(
            episodes,
            args.models,
            args.start,
            args.end,
            args.stride,
            args.premium,
            args.costs_per_gram,
            args.recommend_probability,
        )
        report["manifest"] = manifest([args.snapshots, args.features], config)
        destination.mkdir(parents=True, exist_ok=False)
        predictions.to_csv(destination / "predictions.csv", index=False)
        save_new_json(destination / "metrics.json", report)
        print(
            f"Compared {report['comparable_dates']} identical buying dates; excluded {len(report['skipped_dates'])} dates for insufficient history"
        )
        return
    current_rows = episodes.loc[episodes["date"].eq(args.date)]
    if len(current_rows) != 1:
        raise ValueError("The requested buying date needs one valid eligible snapshot")
    current = current_rows.iloc[0].to_dict()
    now = datetime.now(UTC)
    if pd.Timestamp(current["cutoff"]) > now:
        raise ValueError("Cannot use a future decision snapshot")
    if (
        not args.replay
        and date.fromisoformat(args.date) != now.astimezone(config.cutoff(args.date).tzinfo).date()
    ):
        raise ValueError(
            "Historical dates require --replay; do not label reconstructed forecasts prospective"
        )
    llm = None if args.mode == "numeric" else llm_from_args(args)
    report = GoldAgentsGraph(llm, args.mode, args.social).run(
        episodes,
        current,
        load_records(args.evidence),
        config,
        args.premium,
        args.costs_per_gram,
        args.grams,
        args.model,
        args.feature_set,
        args.threshold,
        args.recommend_probability,
    )
    report["run_kind"] = "historical_replay" if args.replay else "prospective_snapshot_forecast"
    report["manifest"] = manifest([args.snapshots, args.features, args.evidence], config)
    save_new_json(destination, report)
    print(f"Saved {args.mode} forecast to {destination}")


if __name__ == "__main__":
    main()
