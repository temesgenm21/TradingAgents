# Gold purchasing agents

This branch adapts Tauric TradingAgents for deciding whether to acquire a new physical-gold lot. It forecasts the highest eligible world-price snapshot over a fixed calendar window and evaluates whether that gain covers the acquisition premium. A delivered lot is irrevocable; reaching a target is an outcome, not an exit order.

The implementation is based on the upstream **Python v0.7.1** multi-agent release (`c4544913a14ed3df5f1ed7b9e8483270ce20682a`). Upstream's newer main branch has a different CLI architecture. The original Apache-2.0 license and generic workflow are retained; the gold entry point is separate.

## Run locally

Python 3.11+:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-gold.txt
python -m tradingagents.gold.cli demo --out gold-runs/demo
```

The demo creates synthetic snapshots, an example forecast and a small walk-forward benchmark. **Its numbers are not gold-market forecasts or evidence of profitability.** No API keys or network calls are needed. Each output path must be new so a recorded forecast cannot be silently overwritten.

Use `python -m tradingagents.gold.cli --help` for commands. A full upstream package installation also provides `goldagents`; the minimal installation above uses `python -m` and avoids unrelated stock-market dependencies.

## Exact forecast contract

- USD per gram; divide USD/troy-ounce quotes by **31.1034768**.
- Buying date D is day 1; day 30 is **D+29**, including weekends.
- Eligible prices are Monday–Friday **14:00 Africa/Addis_Ababa = 11:00 UTC** snapshots.
- Last quote at or before the cutoff, at most 60 seconds old by default. A later quote, intraday high or daily close cannot substitute for it.
- Missing weekdays make the complete maximum label unavailable. Explicitly documented holiday exclusions are configurable; the calendar deadline never moves.
- Default quote convention is **mid**, an explicit implementation assumption pending feed selection. Bid and ask are supported. Keep one convention and source throughout an experiment.
- Gain curve $1–$8/g at $0.20 intervals **plus $2.50 explicitly**; arbitrary thresholds are queried exactly.
- The report distinguishes gains above the starting world reference B from gains above acquisition A=B+premium. Both +$2.50 probabilities are displayed until the preferred headline basis is selected.

Under the supplied business assumptions, `profit/g = max(peak - B, 0) - premium - expenses/g`. The break-even target is the actual premium plus costs. The 90% advance is based on B, so post-advance cash tied up is `0.1*B + premium + costs/g`. Uplift applies to the entire quantity. This is a modeled arrangement; the tool requires no separate bank feed or actual settlement records.

## Load actual prices

Download XAU/USD **tick** data from [HistData](https://www.histdata.com/download-free-forex-data/), or export your chosen provider into `timestamp,bid,ask` CSV with explicit timezone offsets. HistData files use fixed EST, including summer; the importer converts that clock correctly. Its M1 close is not accepted as an exact-cutoff quote.

```bash
python -m tradingagents.gold.cli snapshots \
  --input gold-data/DAT_ASCII_XAUUSD_T_202501.csv --histdata \
  --source histdata-xauusd --unit usd_per_oz \
  --start 2025-01-01 --end 2025-01-31 --out gold-data/snapshots.csv

python -m tradingagents.gold.cli labels \
  --snapshots gold-data/snapshots.csv --out gold-runs/labels.csv
```

Use several years of consistent history for research; one month cannot train these baselines. Combine downloaded tick files before importing, or concatenate non-overlapping canonical snapshot files. Do not silently bridge missing periods. A configuration example is in [examples/gold/config.json](examples/gold/config.json).

```bash
python -m tradingagents.gold.cli forecast \
  --snapshots gold-data/history.csv --date 2025-06-02 --replay \
  --premium 2.75 --costs-per-gram 0.10 --grams 1000 \
  --threshold 3.17 --out gold-runs/replay-2025-06-02.json
```

The tool defaults to `REVIEW`. Supplying a policy such as `--recommend-probability 0.70` produces `BUY_CANDIDATE` or `WAIT` from the numerical break-even probability. That number is a user-selected policy, not a validated default. No command places a trade.

## OpenRouter and Codex subscription

Both providers use the same gold graph and archived evidence. Select an explicit model from the account's current catalog; no model name is guessed.

```bash
# OPENROUTER_API_KEY must be present in the environment or the checkout's .env.
python -m tradingagents.gold.cli models --provider openrouter
python -m tradingagents.gold.cli forecast \
  --snapshots gold-data/history.csv --date 2025-06-02 --replay \
  --premium 2.75 --mode multi --social --evidence gold-data/evidence.jsonl \
  --provider openrouter --llm-model 'provider/model-id' \
  --out gold-runs/openrouter-replay.json
```

The **Codex** adapter follows the supplied `codex-direct/demo.py` pattern: read an existing ChatGPT OAuth login, send one streaming Responses request per agent to the Codex backend, use `tools: []`, `store: false`, and require `response.completed`. It does not use the upstream `chatgpt` provider, an OpenAI API key, or a shell-running Codex agent loop.

```bash
# Sign in using your existing demo.py login flow or official Codex CLI first.
# Point to the file produced by that login. Do not copy it into the repository.
export GOLD_CODEX_AUTH_FILE='/absolute/path/to/codex-direct/.auth/auth.json'
python -m tradingagents.gold.cli models --provider codex
python -m tradingagents.gold.cli forecast \
  --snapshots gold-data/history.csv --date 2025-06-02 --replay \
  --premium 2.75 --mode multi --evidence gold-data/evidence.jsonl \
  --provider codex --llm-model 'account-visible-model-id' \
  --out gold-runs/codex-replay.json
```

`--codex-auth-file` overrides the environment variable; the fallback is `~/.codex/auth.json`. File-based OAuth credentials are required by this adapter. It never prints or archives tokens. Reauthenticate through the original login flow if the token expires; no token-refresh daemon is installed. Account eligibility and usage limits still apply. The backend is an adapter matching the supplied sample, not a promise of a permanent public API.

## Data, agents and experiments

- [Data sources and current access conditions](docs/gold/DATA_SOURCES.md)
- [Agent roles, collaboration and boundaries](docs/gold/ARCHITECTURE.md)
- [Replay, baselines, metrics and acceptance criteria](docs/gold/BENCHMARKS.md)
- [Canonical evidence and feature schemas](docs/gold/SCHEMAS.md)
- [Completed checks and live-provider limitations](docs/gold/VALIDATION.md)

```bash
python -m tradingagents.gold.cli benchmark \
  --snapshots gold-data/history.csv --premium 2.75 --costs-per-gram 0.10 \
  --models empirical:technical volatility:technical logistic:technical boosted:technical \
  --start 2024-01-01 --end 2025-12-31 --stride 1 \
  --out gold-runs/numerical-benchmark
```

The first version includes numerical models, optional source collectors, archived evidence, the agent graph, social-text feature extraction, purchasing arithmetic, an immutable lot model and replay scoring. **A historical dataset, a validated production model, a live price subscription, scheduling, a dashboard and real-account LLM smoke tests are separate steps.** No historical performance or live connectivity is claimed by the offline tests.

## Verify changes

```bash
pip install pytest ruff
python -m tradingagents.gold.business
python -m pytest gold_tests -q
ruff check tradingagents/gold gold_tests
```

Tests prohibit network calls and cover cutoff/timezone conversion, missing observations, calendar boundaries, leakage, calibration purges, exact thresholds, monotonic curves, business arithmetic, independent overlapping lots, source normalization, the bounded graph and both provider adapters.
